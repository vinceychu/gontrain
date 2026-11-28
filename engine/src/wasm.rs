//! C ABI for the browser build. No wasm-bindgen.
//!
//! `gt_genmove` and `gt_analyze` (and `gt_play`) return a pointer to a
//! NUL-terminated JSON string in linear memory. Free it with `gt_free(ptr, len)`
//! where `len` includes the trailing NUL. `gt_alloc` / `gt_free` use the same
//! layout so JavaScript can hand `gt_load_net` a byte buffer.
//!
//! Search is single-threaded. Until `gt_load_net` succeeds, genmove and analyze
//! use a deterministic untrained b4c32 net created on first use (there is no
//! released weight file in the tree yet).

use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::sync::Arc;

use crate::board::PASS;
use crate::coord::to_gtp;
use crate::eval::{CpuEvaluator, Evaluator};
use crate::game::Game;
use crate::json::Json;
use crate::mcts::{self, SearchOpts, SearchResult, Searcher};
use crate::nn::{Net, NetConfig};
use crate::rng::Rng;

struct Slot {
    game: Game,
    searcher: Searcher,
}

struct Games {
    slots: Vec<Option<Slot>>,
    rng: Rng,
}

thread_local! {
    static NET: RefCell<Option<Arc<Net>>> = const { RefCell::new(None) };
    static GAMES: RefCell<Games> = RefCell::new(Games {
        slots: Vec::new(),
        rng: Rng::new(1),
    });
}

#[no_mangle]
pub extern "C" fn gt_alloc(len: usize) -> *mut u8 {
    let Some(p) = alloc_raw(len) else {
        return std::ptr::null_mut();
    };
    unsafe { std::ptr::write_bytes(p, 0, len) };
    p
}

#[no_mangle]
pub unsafe extern "C" fn gt_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let Ok(layout) = Layout::from_size_align(len, 1) else {
        return;
    };
    dealloc(ptr, layout);
}

#[no_mangle]
pub extern "C" fn gt_new(size: u32, komi: f32) -> u32 {
    let size = size as usize;
    if !(2..=crate::MAX_BOARD).contains(&size) || !komi.is_finite() {
        return 0;
    }
    GAMES.with(|g| {
        let mut g = g.borrow_mut();
        let slot = Slot {
            game: Game::new(size, komi),
            searcher: Searcher::new(),
        };
        if let Some(i) = g.slots.iter().position(|s| s.is_none()) {
            g.slots[i] = Some(slot);
            (i + 1) as u32
        } else {
            g.slots.push(Some(slot));
            g.slots.len() as u32
        }
    })
}

#[no_mangle]
pub extern "C" fn gt_play(game: u32, point: u32) -> *mut u8 {
    let text = GAMES.with(|g| {
        let mut g = g.borrow_mut();
        let Some(slot) = slot_mut(&mut g, game) else {
            return err_json("bad game");
        };
        let n = slot.game.board().n();
        let mv = decode_point(n, point);
        match slot.game.play(mv) {
            Ok(()) => {
                slot.searcher.advance(mv);
                slot.game.state_json(Some(&game.to_string())).stringify()
            }
            Err(e) => Json::obj(vec![
                ("ok", Json::Bool(false)),
                ("error", Json::str("illegal move")),
                ("reason", Json::str(e.reason())),
            ])
            .stringify(),
        }
    });
    json_ptr(text)
}

#[no_mangle]
pub extern "C" fn gt_genmove(game: u32, visits: u32) -> *mut u8 {
    json_ptr(search_json(game, visits, true))
}

#[no_mangle]
pub extern "C" fn gt_analyze(game: u32, visits: u32) -> *mut u8 {
    json_ptr(search_json(game, visits, false))
}

#[no_mangle]
pub unsafe extern "C" fn gt_load_net(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        return -1;
    }
    let bytes = std::slice::from_raw_parts(ptr, len);
    match Net::from_bytes(bytes) {
        Ok(mut net) => {
            if net.name.is_empty() {
                net.name = "loaded".into();
            }
            NET.with(|n| *n.borrow_mut() = Some(Arc::new(net)));
            0
        }
        Err(_) => -1,
    }
}

fn search_json(game: u32, visits: u32, play: bool) -> String {
    let net = ensure_net();
    let eval = CpuEvaluator::from_shared(net, 1);
    let opts = SearchOpts {
        visits: visits.max(1),
        threads: 1,
        noise: false,
        prune_eyes: false,
        batch: 8,
        ..SearchOpts::default()
    };
    GAMES.with(|g| {
        let mut g = g.borrow_mut();
        let (board, mut searcher, over) = {
            let Some(slot) = slot_mut(&mut g, game) else {
                return err_json("bad game");
            };
            (
                slot.game.board().clone(),
                std::mem::take(&mut slot.searcher),
                slot.game.board().game_over(),
            )
        };
        if play && over {
            if let Some(slot) = slot_mut(&mut g, game) {
                slot.searcher = searcher;
            }
            return err_json("game over");
        }
        let n = board.n();
        let result = match searcher.search(&board, &eval, &opts, &mut g.rng) {
            Ok(r) => r,
            Err(e) => {
                if let Some(slot) = slot_mut(&mut g, game) {
                    slot.searcher = searcher;
                }
                return err_json(&e);
            }
        };
        let mv = mcts::select_move(&result.moves, 0.0, &mut g.rng);
        let Some(slot) = slot_mut(&mut g, game) else {
            return err_json("bad game");
        };
        slot.searcher = searcher;
        if play {
            slot.searcher.advance(mv);
            if let Err(e) = slot.game.play(mv) {
                return err_json(e.reason());
            }
        }
        let state = slot.game.state_json(Some(&game.to_string()));
        finish_json(n, &result, if play { Some(mv) } else { None }, state)
    })
}

fn finish_json(n: usize, result: &SearchResult, played: Option<u16>, state: Json) -> String {
    let mut pairs = vec![
        ("ok".to_string(), Json::Bool(true)),
        ("winrate".into(), Json::num(result.winrate as f64)),
        ("scoreLead".into(), Json::num(result.score_lead as f64)),
        ("top".into(), top_json(n, result)),
        ("ownership".into(), Json::Array(result.ownership.iter().map(|v| Json::num(*v as f64)).collect())),
        ("state".into(), state),
    ];
    if let Some(mv) = played {
        pairs.insert(1, ("move".into(), Json::str(to_gtp(n, mv))));
    }
    Json::Object(pairs).stringify()
}

fn top_json(n: usize, result: &SearchResult) -> Json {
    let ranked = mcts::ranked(&result.moves);
    let any = ranked.iter().any(|m| m.visits > 0);
    let mut arr = Vec::new();
    for m in ranked {
        if arr.len() >= 8 {
            break;
        }
        if any && m.visits == 0 {
            continue;
        }
        let pv = m.pv.iter().map(|&p| Json::str(to_gtp(n, p))).collect();
        arr.push(Json::obj(vec![
            ("move", Json::str(to_gtp(n, m.mv))),
            ("visits", Json::num(m.visits as f64)),
            ("winrate", Json::num(m.winrate as f64)),
            ("scoreLead", Json::num(m.score_lead as f64)),
            ("prior", Json::num(m.prior as f64)),
            ("pv", Json::Array(pv)),
        ]));
    }
    Json::Array(arr)
}

fn slot_mut(g: &mut Games, id: u32) -> Option<&mut Slot> {
    g.slots.get_mut((id as usize).checked_sub(1)?)?.as_mut()
}

fn decode_point(n: usize, point: u32) -> u16 {
    if point as usize == n * n || point == PASS as u32 {
        PASS
    } else {
        point as u16
    }
}

fn err_json(msg: &str) -> String {
    Json::obj(vec![
        ("ok", Json::Bool(false)),
        ("error", Json::str(msg)),
    ])
    .stringify()
}

fn ensure_net() -> Arc<Net> {
    NET.with(|n| {
        let mut n = n.borrow_mut();
        if n.is_none() {
            let cfg = NetConfig {
                c: crate::PLANES,
                g: crate::GLOBALS,
                f: 32,
                b: 4,
                p: 32,
                v: 32,
                h: 64,
            };
            let mut net = Net::random(cfg, 1);
            net.name = "embedded-b4c32".into();
            *n = Some(Arc::new(net));
        }
        Arc::clone(n.as_ref().unwrap())
    })
}

fn alloc_raw(len: usize) -> Option<*mut u8> {
    if len == 0 {
        return None;
    }
    let layout = Layout::from_size_align(len, 1).ok()?;
    let p = unsafe { alloc(layout) };
    if p.is_null() {
        None
    } else {
        Some(p)
    }
}

fn json_ptr(s: String) -> *mut u8 {
    let bytes = s.into_bytes();
    let len = bytes.len() + 1;
    let Some(p) = alloc_raw(len) else {
        return std::ptr::null_mut();
    };
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        *p.add(bytes.len()) = 0;
    }
    p
}
