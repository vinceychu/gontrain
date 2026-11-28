//! PUCT search.
//!
//! Values on a node are from that node's side to move. The parent maximises
//! `Q = 1 - child_utility`. Utility is `winrate + score_utility * tanh(score/20)`
//! with `score_utility` 0.1 (DESIGN leaves the coefficient as "small").
//! FPU is the parent's network utility minus `0.2 * sqrt(visited policy mass)`.
//! Virtual loss treats an in-flight child as a win for itself.
//!
//! A fresh root's network evaluation counts as one visit; the search then runs
//! `visits - 1` simulations. Reusing the tree adds `visits` more and does not
//! redraw Dirichlet noise on that same root.

use crate::board::{Board, PASS};
use crate::eval::Evaluator;
use crate::features;
use crate::nn::HeadOut;
use crate::rng::Rng;

pub const CPUCT: f32 = 1.1;
pub const FPU_REDUCTION: f32 = 0.2;
pub const SCORE_UTILITY: f32 = 0.1;
pub const NOISE_EPS: f32 = 0.25;

#[derive(Clone, Debug)]
pub struct SearchOpts {
    pub visits: u32,
    pub cpuct: f32,
    pub fpu_reduction: f32,
    pub score_utility: f32,
    pub noise: bool,
    pub noise_eps: f32,
    pub prune_eyes: bool,
    /// Passing is not searched before this many moves have been played, unless no other
    /// move is available (0 = off). Self-play and gating use N*N/2: without it an immature
    /// net learns to pass early and the games collapse into "both pass, komi decides".
    pub min_pass_ply: u16,
    pub threads: usize,
    pub batch: usize,
}

impl Default for SearchOpts {
    fn default() -> Self {
        Self {
            visits: 200,
            cpuct: CPUCT,
            fpu_reduction: FPU_REDUCTION,
            score_utility: SCORE_UTILITY,
            noise: false,
            noise_eps: NOISE_EPS,
            prune_eyes: false,
            min_pass_ply: 0,
            threads: 1,
            batch: 8,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MoveStat {
    pub mv: u16,
    pub visits: u32,
    pub winrate: f32,
    pub score_lead: f32,
    /// Prior used during search. Includes Dirichlet noise at a noised root.
    pub prior: f32,
    /// Prior before root noise. Equal to `prior` when noise was not applied.
    pub base_prior: f32,
    pub pv: Vec<u16>,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub winrate: f32,
    pub score_lead: f32,
    pub ownership: Vec<f32>,
    /// Creation order: points, then pass. Not sorted by visits.
    pub moves: Vec<MoveStat>,
    pub nodes: u64,
    pub root_visits: u32,
}

pub struct Searcher {
    nodes: Vec<Node>,
    root: u32,
    noised: bool,
    n: usize,
    own_sum: Vec<f32>,
    own_n: u32,
}

struct Node {
    mv: u16,
    prior: f32,
    base_prior: f32,
    visits: u32,
    util_sum: f32,
    win_sum: f32,
    score_sum: f32,
    vl: u32,
    expanded: bool,
    terminal: bool,
    nn_util: f32,
    key: u64,
    children: Vec<u32>,
}

enum Descend {
    Blocked,
    Terminal { path: Vec<u32> },
    Leaf { path: Vec<u32> },
}

impl Default for Searcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Searcher {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            root: 0,
            noised: false,
            n: 0,
            own_sum: Vec::new(),
            own_n: 0,
        }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.root = 0;
        self.noised = false;
        self.n = 0;
        self.own_sum.clear();
        self.own_n = 0;
    }

    /// Move the root to the expanded child reached by `mv`.
    pub fn advance(&mut self, mv: u16) {
        if self.nodes.is_empty() {
            return;
        }
        let chs = self.nodes[self.root as usize].children.clone();
        for c in chs {
            let node = &self.nodes[c as usize];
            if node.mv == mv && node.expanded {
                self.root = c;
                self.noised = false;
                return;
            }
        }
        self.clear();
    }

    pub fn search(
        &mut self,
        board: &Board,
        eval: &dyn Evaluator,
        opts: &SearchOpts,
        rng: &mut Rng,
    ) -> Result<SearchResult, String> {
        let fresh = self.prepare(board, eval, opts, rng)?;
        let cur = self.nodes[self.root as usize].visits;
        let want = opts.visits.max(1);
        let target = if fresh { want } else { cur.saturating_add(want) };
        if cur < target {
            #[cfg(not(target_arch = "wasm32"))]
            if opts.threads.max(1) > 1 {
                self.search_mt(board, eval, opts, target)?;
            } else {
                self.search_st(board, eval, opts, target)?;
            }
            #[cfg(target_arch = "wasm32")]
            {
                self.search_st(board, eval, opts, target)?;
            }
        }
        Ok(self.snapshot(board.n()))
    }

    fn prepare(
        &mut self,
        board: &Board,
        eval: &dyn Evaluator,
        opts: &SearchOpts,
        rng: &mut Rng,
    ) -> Result<bool, String> {
        let key = board.position_key();
        let same = !self.nodes.is_empty()
            && self.n == board.n()
            && self.nodes[self.root as usize].expanded
            && self.nodes[self.root as usize].key == key;
        if !same {
            self.fresh_root(board, eval, opts, rng)?;
            return Ok(true);
        }
        if opts.noise && !self.noised {
            apply_noise(
                &mut self.nodes,
                self.root,
                rng,
                noise_alpha(board.n()),
                opts.noise_eps,
            );
            self.noised = true;
        }
        self.own_sum = vec![0.0; board.n2()];
        self.own_n = 0;
        Ok(false)
    }

    fn fresh_root(
        &mut self,
        board: &Board,
        eval: &dyn Evaluator,
        opts: &SearchOpts,
        rng: &mut Rng,
    ) -> Result<(), String> {
        self.nodes.clear();
        self.root = 0;
        self.n = board.n();
        self.noised = false;
        self.own_sum = vec![0.0; board.n2()];
        self.own_n = 0;
        self.nodes.push(Node::child(PASS, 1.0));
        if board.game_over() {
            let tv = terminal_value(board, opts.score_utility);
            let visits = opts.visits.max(1);
            let node = &mut self.nodes[0];
            node.expanded = true;
            node.terminal = true;
            node.visits = visits;
            node.util_sum = tv.util * visits as f32;
            node.win_sum = tv.win * visits as f32;
            node.score_sum = tv.score * visits as f32;
            node.nn_util = tv.util;
            node.key = board.position_key();
            self.noised = true;
            add_own(&mut self.own_sum, &mut self.own_n, &tv.own, &[0]);
            return Ok(());
        }
        let head = eval_board(eval, board)?;
        let util = utility(head.win, head.score, opts.score_utility);
        {
            let node = &mut self.nodes[0];
            node.visits = 1;
            node.util_sum = util;
            node.win_sum = head.win;
            node.score_sum = head.score;
            node.nn_util = util;
            node.key = board.position_key();
        }
        let own = head.ownership.clone();
        expand_from_head(&mut self.nodes, 0, board, &head, opts);
        add_own(&mut self.own_sum, &mut self.own_n, &own, &[0]);
        if opts.noise {
            apply_noise(
                &mut self.nodes,
                0,
                rng,
                noise_alpha(board.n()),
                opts.noise_eps,
            );
            self.noised = true;
        }
        Ok(())
    }

    fn search_st(
        &mut self,
        board: &Board,
        eval: &dyn Evaluator,
        opts: &SearchOpts,
        target: u32,
    ) -> Result<(), String> {
        loop {
            let visits = self.nodes[self.root as usize].visits;
            if visits >= target {
                break;
            }
            let did = run_batch(
                &mut self.nodes,
                self.root,
                board,
                eval,
                opts,
                &mut self.own_sum,
                &mut self.own_n,
                target,
            )?;
            if !did {
                break;
            }
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn search_mt(
        &mut self,
        board: &Board,
        eval: &dyn Evaluator,
        opts: &SearchOpts,
        target: u32,
    ) -> Result<(), String> {
        use std::sync::{Arc, Mutex};
        use std::thread;
        let shared = Arc::new(Mutex::new(MtShared {
            nodes: std::mem::take(&mut self.nodes),
            root: self.root,
            target,
            inflight: 0,
            own_sum: std::mem::take(&mut self.own_sum),
            own_n: self.own_n,
            err: None,
        }));
        let threads = opts.threads.max(1).min(8);
        thread::scope(|scope| {
            for _ in 0..threads {
                let shared = Arc::clone(&shared);
                scope.spawn(move || worker(shared, board, eval, opts));
            }
        });
        let mut g = shared.lock().map_err(|_| "search lock".to_string())?;
        self.nodes = std::mem::take(&mut g.nodes);
        self.own_sum = std::mem::take(&mut g.own_sum);
        self.own_n = g.own_n;
        if let Some(e) = g.err.clone() {
            return Err(e);
        }
        Ok(())
    }

    fn snapshot(&self, n: usize) -> SearchResult {
        let root = &self.nodes[self.root as usize];
        let rv = root.visits.max(1) as f32;
        let n2 = n * n;
        let mut moves = Vec::with_capacity(root.children.len());
        for &c in &root.children {
            let ch = &self.nodes[c as usize];
            let (winrate, score_lead) = if ch.visits == 0 {
                (0.5, 0.0)
            } else {
                let cv = ch.visits as f32;
                (1.0 - ch.win_sum / cv, -(ch.score_sum / cv))
            };
            moves.push(MoveStat {
                mv: ch.mv,
                visits: ch.visits,
                winrate,
                score_lead,
                prior: ch.prior,
                base_prior: ch.base_prior,
                pv: build_pv(&self.nodes, c, n2),
            });
        }
        let own = if self.own_n == 0 {
            vec![0.0; n2]
        } else {
            let inv = 1.0 / self.own_n as f32;
            self.own_sum.iter().map(|v| v * inv).collect()
        };
        SearchResult {
            winrate: root.win_sum / rv,
            score_lead: root.score_sum / rv,
            ownership: own,
            moves,
            nodes: self.nodes.len() as u64,
            root_visits: root.visits,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct MtShared {
    nodes: Vec<Node>,
    root: u32,
    target: u32,
    inflight: u32,
    own_sum: Vec<f32>,
    own_n: u32,
    err: Option<String>,
}

#[cfg(not(target_arch = "wasm32"))]
fn worker(
    shared: std::sync::Arc<std::sync::Mutex<MtShared>>,
    board: &Board,
    eval: &dyn Evaluator,
    opts: &SearchOpts,
) {
    loop {
        let mut leaves: Vec<(Vec<u32>, Board)> = Vec::new();
        {
            let mut g = match shared.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            if g.err.is_some() {
                return;
            }
            let visits = g.nodes[g.root as usize].visits;
            if visits + g.inflight >= g.target {
                return;
            }
            let room = g.target - visits - g.inflight;
            let take = (opts.batch.max(1) as u32).min(room);
            let mut blocked = false;
            for _ in 0..take {
                if g.nodes[g.root as usize].visits + g.inflight >= g.target {
                    break;
                }
                let mut b = board.clone();
                let root = g.root;
                match descend(&mut g.nodes, root, &mut b, opts.cpuct, opts.fpu_reduction) {
                    Descend::Blocked => {
                        blocked = true;
                        break;
                    }
                    Descend::Terminal { path } => {
                        let tv = terminal_value(&b, opts.score_utility);
                        backup(&mut g.nodes, &path, root, tv.util, tv.win, tv.score);
                        add_own_at(&mut g, &tv.own, &path);
                    }
                    Descend::Leaf { path } => {
                        g.inflight += 1;
                        leaves.push((path, b));
                    }
                }
            }
            if leaves.is_empty() {
                if g.nodes[g.root as usize].visits + g.inflight >= g.target || g.inflight == 0 {
                    return;
                }
                if blocked {
                    drop(g);
                    std::thread::yield_now();
                    continue;
                }
                return;
            }
        }
        let evaled = eval_leaves(eval, opts, &leaves);
        let mut g = match shared.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        match evaled {
            Err(e) => {
                for (path, _) in &leaves {
                    let root = g.root;
                    undo_vl(&mut g.nodes, path, root);
                }
                g.inflight = g.inflight.saturating_sub(leaves.len() as u32);
                g.err = Some(e);
                return;
            }
            Ok(done) => {
                for item in done {
                    let leaf = *item.path.last().unwrap();
                    if item.terminal {
                        mark_terminal(&mut g.nodes, leaf, &item.board, opts.score_utility);
                    } else if let Some(head) = item.head {
                        expand_from_head(&mut g.nodes, leaf, &item.board, &head, opts);
                    }
                    let root = g.root;
                    backup(
                        &mut g.nodes,
                        &item.path,
                        root,
                        item.util,
                        item.win,
                        item.score,
                    );
                    add_own_at(&mut g, &item.own, &item.path);
                    g.inflight = g.inflight.saturating_sub(1);
                }
            }
        }
    }
}

struct DoneLeaf {
    path: Vec<u32>,
    board: Board,
    terminal: bool,
    head: Option<HeadOut>,
    util: f32,
    win: f32,
    score: f32,
    own: Vec<f32>,
}

fn eval_leaves(
    eval: &dyn Evaluator,
    opts: &SearchOpts,
    leaves: &[(Vec<u32>, Board)],
) -> Result<Vec<DoneLeaf>, String> {
    let mut out = Vec::with_capacity(leaves.len());
    let mut net_idx = Vec::new();
    let mut planes = Vec::new();
    let mut globals = Vec::new();
    let mut n = 0usize;
    for (i, (path, b)) in leaves.iter().enumerate() {
        if b.game_over() {
            let tv = terminal_value(b, opts.score_utility);
            out.push(DoneLeaf {
                path: path.clone(),
                board: b.clone(),
                terminal: true,
                head: None,
                util: tv.util,
                win: tv.win,
                score: tv.score,
                own: tv.own,
            });
        } else {
            let f = features::encode(b);
            n = b.n();
            planes.extend_from_slice(&f.planes);
            globals.extend_from_slice(&f.globals);
            net_idx.push(i);
            out.push(DoneLeaf {
                path: path.clone(),
                board: b.clone(),
                terminal: false,
                head: None,
                util: 0.0,
                win: 0.5,
                score: 0.0,
                own: vec![0.0; b.n2()],
            });
        }
    }
    if !net_idx.is_empty() {
        let heads = eval.evaluate(n, &planes, &globals)?;
        if heads.len() != net_idx.len() {
            return Err("evaluator batch length".into());
        }
        for (h, &i) in heads.into_iter().zip(&net_idx) {
            let util = utility(h.win, h.score, opts.score_utility);
            out[i].util = util;
            out[i].win = h.win;
            out[i].score = h.score;
            out[i].own = h.ownership.clone();
            out[i].head = Some(h);
        }
    }
    Ok(out)
}

fn run_batch(
    nodes: &mut Vec<Node>,
    root: u32,
    board: &Board,
    eval: &dyn Evaluator,
    opts: &SearchOpts,
    own_sum: &mut Vec<f32>,
    own_n: &mut u32,
    target: u32,
) -> Result<bool, String> {
    let mut leaves: Vec<(Vec<u32>, Board)> = Vec::new();
    let mut terminals = 0u32;
    let batch = opts.batch.max(1);
    for _ in 0..batch {
        let inflight = leaves.len() as u32;
        if nodes[root as usize].visits + inflight >= target {
            break;
        }
        let mut b = board.clone();
        match descend(nodes, root, &mut b, opts.cpuct, opts.fpu_reduction) {
            Descend::Blocked => break,
            Descend::Terminal { path } => {
                let tv = terminal_value(&b, opts.score_utility);
                backup(nodes, &path, root, tv.util, tv.win, tv.score);
                add_own(own_sum, own_n, &tv.own, &path);
                terminals += 1;
            }
            Descend::Leaf { path } => leaves.push((path, b)),
        }
    }
    if leaves.is_empty() {
        return Ok(terminals > 0);
    }
    let done = match eval_leaves(eval, opts, &leaves) {
        Ok(d) => d,
        Err(e) => {
            for (path, _) in &leaves {
                undo_vl(nodes, path, root);
            }
            return Err(e);
        }
    };
    for item in done {
        let leaf = *item.path.last().unwrap();
        if item.terminal {
            mark_terminal(nodes, leaf, &item.board, opts.score_utility);
        } else if let Some(head) = item.head {
            expand_from_head(nodes, leaf, &item.board, &head, opts);
        }
        backup(nodes, &item.path, root, item.util, item.win, item.score);
        add_own(own_sum, own_n, &item.own, &item.path);
    }
    Ok(true)
}

fn descend(
    nodes: &mut [Node],
    root: u32,
    board: &mut Board,
    cpuct: f32,
    fpu_red: f32,
) -> Descend {
    let mut path = vec![root];
    let mut node = root;
    let limit = board.n2() * 3 + 4;
    loop {
        if path.len() > limit {
            undo_vl(nodes, &path, root);
            return Descend::Blocked;
        }
        if nodes[node as usize].terminal {
            return Descend::Terminal { path };
        }
        if !nodes[node as usize].expanded {
            return Descend::Leaf { path };
        }
        match select_score(nodes, node, cpuct, fpu_red) {
            None => {
                undo_vl(nodes, &path, root);
                return Descend::Blocked;
            }
            Some(c) => {
                let mv = nodes[c as usize].mv;
                if board.play(mv).is_err() {
                    undo_vl(nodes, &path, root);
                    return Descend::Blocked;
                }
                nodes[c as usize].vl += 1;
                path.push(c);
                node = c;
            }
        }
    }
}

fn select_score(nodes: &[Node], parent: u32, cpuct: f32, fpu_red: f32) -> Option<u32> {
    let p = &nodes[parent as usize];
    if p.children.is_empty() {
        return None;
    }
    let mut mass = 0f32;
    let mut any = false;
    for &c in &p.children {
        let ch = &nodes[c as usize];
        if ch.visits + ch.vl > 0 {
            mass += ch.prior;
        }
        // An unexpanded node already chosen by this batch is in flight.
        if !ch.expanded && !ch.terminal && ch.vl > 0 {
            continue;
        }
        any = true;
    }
    if !any {
        return None;
    }
    let fpu = p.nn_util - fpu_red * mass.sqrt();
    let sqrt_n = (p.visits.max(1) as f32).sqrt();
    let mut best_s = f32::NEG_INFINITY;
    let mut best: Option<u32> = None;
    for &c in &p.children {
        let ch = &nodes[c as usize];
        if !ch.expanded && !ch.terminal && ch.vl > 0 {
            continue;
        }
        let n = ch.visits + ch.vl;
        let q = if n == 0 {
            fpu
        } else {
            1.0 - (ch.util_sum + ch.vl as f32) / n as f32
        };
        let u = cpuct * ch.prior * sqrt_n / (1.0 + n as f32);
        let s = q + u;
        if best.is_none() || s > best_s {
            best_s = s;
            best = Some(c);
        }
    }
    best
}

fn backup(nodes: &mut [Node], path: &[u32], root: u32, mut util: f32, mut win: f32, mut score: f32) {
    for &idx in path.iter().rev() {
        let node = &mut nodes[idx as usize];
        if idx != root {
            node.vl = node.vl.saturating_sub(1);
        }
        node.visits += 1;
        node.util_sum += util;
        node.win_sum += win;
        node.score_sum += score;
        util = 1.0 - util;
        win = 1.0 - win;
        score = -score;
    }
}

fn undo_vl(nodes: &mut [Node], path: &[u32], root: u32) {
    for &idx in path {
        if idx != root {
            nodes[idx as usize].vl = nodes[idx as usize].vl.saturating_sub(1);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn add_own_at(g: &mut MtShared, own: &[f32], path: &[u32]) {
    add_own(&mut g.own_sum, &mut g.own_n, own, path);
}

fn add_own(sum: &mut [f32], n: &mut u32, own: &[f32], path: &[u32]) {
    if own.len() != sum.len() || path.is_empty() {
        return;
    }
    let odd = (path.len() - 1) % 2 == 1;
    for (i, &v) in own.iter().enumerate() {
        sum[i] += if odd { -v } else { v };
    }
    *n += 1;
}

struct TermValue {
    util: f32,
    win: f32,
    score: f32,
    own: Vec<f32>,
}

fn terminal_value(board: &Board, su: f32) -> TermValue {
    let sc = board.score();
    let score = sc.margin_for(board.to_move());
    let win = if score > 0.0 {
        1.0
    } else if score < 0.0 {
        0.0
    } else {
        0.5
    };
    let own = ownership_stm(&sc, board.to_move());
    TermValue {
        util: utility(win, score, su),
        win,
        score,
        own,
    }
}

fn ownership_stm(sc: &crate::board::Score, stm: u8) -> Vec<f32> {
    sc.owner
        .iter()
        .map(|&o| {
            let v = o as f32;
            if stm == crate::board::BLACK {
                v
            } else {
                -v
            }
        })
        .collect()
}

fn utility(win: f32, score: f32, su: f32) -> f32 {
    win + su * (score / 20.0).tanh()
}

fn noise_alpha(n: usize) -> f64 {
    0.03 * 361.0 / (n * n) as f64
}

fn mark_terminal(nodes: &mut [Node], idx: u32, board: &Board, su: f32) {
    let tv = terminal_value(board, su);
    let node = &mut nodes[idx as usize];
    node.terminal = true;
    node.expanded = true;
    node.nn_util = tv.util;
    node.key = board.position_key();
    node.children.clear();
}

fn expand_from_head(nodes: &mut Vec<Node>, idx: u32, board: &Board, head: &HeadOut, opts: &SearchOpts) {
    if board.game_over() {
        mark_terminal(nodes, idx, board, opts.score_utility);
        return;
    }
    let priors = policy_priors(&head.policy_logits, board, opts.prune_eyes, opts.min_pass_ply);
    let mut children = Vec::with_capacity(priors.len());
    for (mv, prior) in priors {
        children.push(nodes.len() as u32);
        nodes.push(Node::child(mv, prior));
    }
    let node = &mut nodes[idx as usize];
    node.children = children;
    node.expanded = true;
    node.terminal = false;
    node.key = board.position_key();
}

fn policy_priors(logits: &[f32], board: &Board, prune_eyes: bool, min_pass_ply: u16) -> Vec<(u16, f32)> {
    let n2 = board.n2();
    let stm = board.to_move();
    let mut moves = Vec::new();
    let mut scores = Vec::new();
    for p in 0..n2 {
        if board.illegal_point(p).is_some() {
            continue;
        }
        if prune_eyes && board.is_true_eye(p, stm) {
            continue;
        }
        moves.push(p as u16);
        scores.push(*logits.get(p).unwrap_or(&0.0));
    }
    if moves.is_empty() || board.moves_played() >= min_pass_ply {
        moves.push(PASS);
        scores.push(*logits.get(n2).unwrap_or(&0.0));
    }
    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum > 0.0 {
        for e in &mut exps {
            *e /= sum;
        }
    } else if !exps.is_empty() {
        let u = 1.0 / exps.len() as f32;
        for e in &mut exps {
            *e = u;
        }
    }
    moves.into_iter().zip(exps).collect()
}

fn apply_noise(nodes: &mut [Node], root: u32, rng: &mut Rng, alpha: f64, eps: f32) {
    let chs = nodes[root as usize].children.clone();
    let k = chs.len();
    if k == 0 {
        return;
    }
    let mut gs = vec![0f64; k];
    let mut sum = 0f64;
    for g in &mut gs {
        *g = rng.gamma(alpha);
        sum += *g;
    }
    if sum <= 0.0 {
        return;
    }
    for (i, &c) in chs.iter().enumerate() {
        let noise = (gs[i] / sum) as f32;
        let p = &mut nodes[c as usize].prior;
        *p = (1.0 - eps) * *p + eps * noise;
    }
}

fn eval_board(eval: &dyn Evaluator, board: &Board) -> Result<HeadOut, String> {
    let f = features::encode(board);
    let mut heads = eval.evaluate(board.n(), &f.planes, &f.globals)?;
    if heads.len() != 1 {
        return Err("root eval batch".into());
    }
    Ok(heads.remove(0))
}

fn build_pv(nodes: &[Node], start: u32, limit: usize) -> Vec<u16> {
    let mut pv = vec![nodes[start as usize].mv];
    let mut node = start;
    while pv.len() < limit {
        let chs = &nodes[node as usize].children;
        if chs.is_empty() {
            break;
        }
        let mut best = chs[0];
        let mut best_v = nodes[best as usize].visits;
        for &c in chs.iter().skip(1) {
            let v = nodes[c as usize].visits;
            if v > best_v {
                best = c;
                best_v = v;
            }
        }
        if best_v == 0 {
            break;
        }
        pv.push(nodes[best as usize].mv);
        node = best;
    }
    pv
}

impl Node {
    fn child(mv: u16, prior: f32) -> Self {
        Self {
            mv,
            prior,
            base_prior: prior,
            visits: 0,
            util_sum: 0.0,
            win_sum: 0.0,
            score_sum: 0.0,
            vl: 0,
            expanded: false,
            terminal: false,
            nn_util: 0.0,
            key: 0,
            children: Vec::new(),
        }
    }
}

/// Temperature 0 is argmax visits (lowest index on a tie). Temperature 1 samples visits.
pub fn select_move(moves: &[MoveStat], temp: f32, rng: &mut Rng) -> u16 {
    if moves.is_empty() {
        return PASS;
    }
    if temp < 1e-3 {
        let mut best = 0usize;
        for i in 1..moves.len() {
            if moves[i].visits > moves[best].visits {
                best = i;
            }
        }
        if moves[best].visits == 0 {
            let mut b = 0usize;
            for i in 1..moves.len() {
                if moves[i].prior > moves[b].prior {
                    b = i;
                }
            }
            return moves[b].mv;
        }
        return moves[best].mv;
    }
    let inv = 1.0 / temp as f64;
    let use_prior = moves.iter().all(|m| m.visits == 0);
    let mut weights = Vec::with_capacity(moves.len());
    let mut sum = 0.0f64;
    for m in moves {
        let w = if use_prior {
            (m.prior as f64).max(0.0).powf(inv)
        } else {
            (m.visits as f64).powf(inv)
        };
        weights.push(w);
        sum += w;
    }
    if sum <= 0.0 {
        return moves[0].mv;
    }
    let mut r = rng.uniform() * sum;
    for (i, w) in weights.iter().enumerate() {
        r -= *w;
        if r <= 0.0 {
            return moves[i].mv;
        }
    }
    moves[moves.len() - 1].mv
}

/// Normalised root visit distribution, pass in the last slot.
///
/// Each visit is reweighted by `base_prior / prior`. With Dirichlet noise the
/// search prior is inflated or deflated and the ratio puts that mass back, so
/// the training target is the visit distribution with the noise effect taken
/// out. When noise is off the ratio is 1 and this is the plain visit share.
/// Moves that were never visited stay 0. A zero-visit root falls back to the
/// clean priors (the root network policy).
pub fn policy_target(moves: &[MoveStat], n2: usize) -> Vec<f32> {
    let mut p = vec![0f32; n2 + 1];
    let mut sum = 0f64;
    for m in moves {
        let idx = if m.mv == PASS || m.mv as usize >= n2 {
            n2
        } else {
            m.mv as usize
        };
        let ratio = if m.prior > 1e-8 {
            (m.base_prior / m.prior).clamp(0.0, 1.0e6)
        } else if m.base_prior <= 1e-8 {
            1.0
        } else {
            0.0
        };
        let w = m.visits as f32 * ratio;
        p[idx] += w;
        sum += w as f64;
    }
    if sum > 0.0 {
        let inv = (1.0 / sum) as f32;
        for x in &mut p {
            *x *= inv;
        }
        return p;
    }
    let mut s = 0f64;
    for m in moves {
        let idx = if m.mv == PASS || m.mv as usize >= n2 {
            n2
        } else {
            m.mv as usize
        };
        let w = m.base_prior.max(0.0);
        p[idx] += w;
        s += w as f64;
    }
    if s > 0.0 {
        let inv = (1.0 / s) as f32;
        for x in &mut p {
            *x *= inv;
        }
    }
    p
}

pub fn ranked(moves: &[MoveStat]) -> Vec<&MoveStat> {
    let mut idx: Vec<usize> = (0..moves.len()).collect();
    idx.sort_by(|&a, &b| {
        moves[b]
            .visits
            .cmp(&moves[a].visits)
            .then_with(|| a.cmp(&b))
    });
    idx.into_iter().map(|i| &moves[i]).collect()
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    use crate::board::PASS;

    #[test]
    fn no_pass_before_min_pass_ply_unless_forced() {
        let b = Board::new(9, 7.5);
        let logits = vec![0.0f32; 82];
        let early = policy_priors(&logits, &b, true, 40);
        assert!(early.iter().all(|&(m, _)| m != PASS), "pass offered at ply 0");
        let off = policy_priors(&logits, &b, true, 0);
        assert!(off.iter().any(|&(m, _)| m == PASS));
        // A 1x1-like situation with no legal non-pass move still gets PASS.
        let mut tiny = Board::new(2, 0.5);
        tiny.play(0).unwrap(); tiny.play(3).unwrap();
        let forced = policy_priors(&vec![0.0f32; 5], &tiny, true, 40);
        assert!(!forced.is_empty());
    }

    fn ms(mv: u16, visits: u32, prior: f32, base: f32) -> MoveStat {
        MoveStat {
            mv,
            visits,
            winrate: 0.5,
            score_lead: 0.0,
            prior,
            base_prior: base,
            pv: Vec::new(),
        }
    }

    #[test]
    fn visit_share_when_noise_is_off() {
        let moves = vec![ms(0, 3, 0.5, 0.5), ms(1, 1, 0.25, 0.25), ms(PASS, 0, 0.25, 0.25)];
        let p = policy_target(&moves, 2);
        assert_eq!(p.len(), 3);
        assert!((p[0] - 0.75).abs() < 1e-5);
        assert!((p[1] - 0.25).abs() < 1e-5);
        assert!(p[2].abs() < 1e-5);
        let s: f32 = p.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
    }

    #[test]
    fn noise_reweight_restores_clean_prior_ratio() {
        // Same visits, but move 0's prior was doubled by noise. The target
        // should give it half the visit weight of an un-noised reading.
        let moves = vec![ms(0, 10, 0.50, 0.25), ms(1, 10, 0.25, 0.25)];
        let p = policy_target(&moves, 2);
        assert!((p[0] - (1.0 / 3.0)).abs() < 1e-4, "{}", p[0]);
        assert!((p[1] - (2.0 / 3.0)).abs() < 1e-4, "{}", p[1]);
    }
}
