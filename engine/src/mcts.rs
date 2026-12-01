//! PUCT search.
//!
//! Values on a node are from that node's side to move. The parent maximises
//! `Q = 1 - child_utility`. Utility is `winrate + score_utility * tanh(score/20)`
//! with `score_utility` 0.1 (DESIGN leaves the coefficient as "small").
//! FPU is the parent's network utility minus `0.2 * sqrt(visited policy mass)`.
//! Virtual loss treats an in-flight child as a win for itself.
//!
//! The tuning knobs (cpuct, FPU, score utility, leaf batch) and LCB final-move
//! selection are overridable without a rebuild through `GONTRAIN_*` environment
//! variables; every play path builds its opts on [`SearchOpts::from_env`]. With
//! none set the compiled-in defaults below give today's behaviour bit-for-bit.
//! KataGo-style refinements (log-growing cpuct, parent-average FPU base, a root-only
//! FPU reduction, random-symmetry leaf evaluation, dynamic score utility) are
//! further knobs, all off by default.
//!
//! A fresh root's network evaluation counts as one visit; the search then runs
//! `visits - 1` simulations. Reusing the tree adds `visits` more (or, with
//! `count_reused`, tops the root up to `visits`) and does not redraw Dirichlet
//! noise on that same root.
//!
//! The search is resumable: [`Searcher::begin`], then rounds of
//! [`Searcher::gather`] (descend, encode leaves into a caller batch) and
//! [`Searcher::finish`] (expand + back up with the evaluator's heads) until
//! [`Searcher::done`]. Self-play uses that to put many games in one evaluator call.
//! [`Searcher::search`] is the blocking wrapper. Children live contiguously in one
//! node arena.

use crate::board::{Board, PASS};
use crate::eval::Evaluator;
use crate::features::{self, PointMask};
use crate::nn::HeadOut;
use crate::rng::Rng;
use crate::{GLOBALS, PLANES};

/// 0.8 (was 1.1): with leaf batch 2 it scored 74% vs KataGo b6c96 at equal 400 visits
/// (1.1 + batch 8: 61%), 2026-12-01.
pub const CPUCT: f32 = 0.8;
/// Leaf batch for play searches (match seats, gtp, serve). Self-play keeps the
/// `SearchOpts` default and batches across games.
pub const PLAY_BATCH: usize = 2;

/// Leaf batch for play: `GONTRAIN_BATCH` if set and valid, else [`PLAY_BATCH`].
pub fn play_batch() -> usize {
    std::env::var("GONTRAIN_BATCH")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&b| b >= 1)
        .unwrap_or(PLAY_BATCH)
}
pub const FPU_REDUCTION: f32 = 0.2;
pub const SCORE_UTILITY: f32 = 0.1;
/// Leaf-gather batch per search step (the batching the virtual loss exists for).
pub const BATCH: usize = 8;
pub const NOISE_EPS: f32 = 0.25;
/// KataGo's forced-playout coefficient `k` in `n_forced = sqrt(k · P · total)`.
pub const FORCED_PLAYOUTS_K: f32 = 2.0;
/// KataGo's self-play root policy softmax temperature.
pub const ROOT_POLICY_TEMP: f32 = 1.03;
/// LCB move selection: z multiplier on the stdev of a child's mean utility.
pub const LCB_Z: f32 = 1.96;
/// LCB move selection: a child needs at least this fraction of the most-visited
/// child's visits to be eligible.
pub const LCB_MIN_FRAC: f32 = 0.1;
/// `cpuct` log-growth base (KataGo's `cpuctExplorationBase`), used only when
/// `cpuct_log > 0`.
pub const CPUCT_BASE: f32 = 500.0;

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
    /// Root forced playouts: a root child with prior `P` gets at least
    /// `sqrt(k · P · total_child_visits)` visits. 0 disables (play default).
    pub forced_k: f32,
    /// Root policy softmax temperature (applied to the priors as `P^(1/T)`). 1 = off.
    pub root_policy_temp: f32,
    /// On a reused tree, stop at `visits` total root visits (KataGo's budget) instead
    /// of adding `visits` more. Off = add `visits` more (play default).
    pub count_reused: bool,
    /// LCB final-move selection (KataGo-style, play only): at temperature 0 pick the
    /// root child with the highest `mean - lcb_z * stdev_of_mean` instead of the visit
    /// argmax. Never used for temperature-sampled moves or self-play move choice.
    pub lcb: bool,
    /// z multiplier of the LCB.
    pub lcb_z: f32,
    /// A child is LCB-eligible only with at least this fraction of the most-visited
    /// child's visits.
    pub lcb_min_frac: f32,
    /// KataGo-style refinements, all off by default (DESIGN.md "Search tuning knobs").
    /// `cpuct` grows as `cpuct + cpuct_log * ln((parent_visits + cpuct_base) / cpuct_base)`.
    /// 0 = constant `cpuct`.
    pub cpuct_log: f32,
    pub cpuct_base: f32,
    /// FPU base = the parent's mean backed-up utility instead of its network utility.
    pub fpu_parent_avg: bool,
    /// FPU reduction at the root only; `None` = `fpu_reduction`.
    pub fpu_root: Option<f32>,
    /// Evaluate each leaf under a random one of the 8 board symmetries.
    pub symmetry: bool,
    /// Dynamic score utility: adds `dyn_score * tanh((score - root_score) / 10)`.
    /// 0 = off.
    pub dyn_score: f32,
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
            batch: BATCH,
            forced_k: 0.0,
            root_policy_temp: 1.0,
            count_reused: false,
            lcb: false,
            lcb_z: LCB_Z,
            lcb_min_frac: LCB_MIN_FRAC,
            cpuct_log: 0.0,
            cpuct_base: CPUCT_BASE,
            fpu_parent_avg: false,
            fpu_root: None,
            symmetry: false,
            dyn_score: 0.0,
        }
    }
}

impl SearchOpts {
    /// The defaults with the `GONTRAIN_*` environment overrides applied — the one
    /// place every play path (match seats, gtp, serve, self-play, bench) gets its
    /// tunables from, so they can be A/B-tested without a rebuild. The environment
    /// is parsed once per process; every invalid value warns once on stderr and
    /// keeps the default. With none set this equals [`SearchOpts::default`] in the
    /// overridden fields.
    pub fn from_env() -> Self {
        static TUNING: std::sync::OnceLock<SearchTuning> = std::sync::OnceLock::new();
        let t = TUNING.get_or_init(|| {
            let (t, warns) = SearchTuning::parse(|k| std::env::var(k).ok());
            for w in warns {
                eprintln!("gontrain: ignoring {w}");
            }
            t
        });
        Self {
            cpuct: t.cpuct,
            fpu_reduction: t.fpu_reduction,
            score_utility: t.score_utility,
            batch: t.batch,
            lcb: t.lcb,
            lcb_z: t.lcb_z,
            lcb_min_frac: t.lcb_min_frac,
            cpuct_log: t.cpuct_log,
            cpuct_base: t.cpuct_base,
            fpu_parent_avg: t.fpu_parent_avg,
            fpu_root: t.fpu_root,
            symmetry: t.symmetry,
            dyn_score: t.dyn_score,
            ..Self::default()
        }
    }

    /// Effective exploration constant at a parent with `parent_visits` visits.
    /// Exactly `cpuct` when `cpuct_log` is 0.
    #[inline]
    pub fn cpuct_at(&self, parent_visits: u32) -> f32 {
        cpuct_at(self.cpuct, self.cpuct_log, self.cpuct_base, parent_visits)
    }

    /// One stderr line with the effective tunables, printed once at startup of
    /// `match`, `gtp` and `selfplay`, e.g. `search: cpuct=0.8 fpu=0.2 su=0.1 batch=8 lcb=off
    /// cpuct_log=off fpu_base=nn fpu_root=same sym=off dyn_score=off`.
    pub fn tuning_line(&self) -> String {
        let lcb = if self.lcb {
            format!("on(z={} minfrac={})", self.lcb_z, self.lcb_min_frac)
        } else {
            "off".into()
        };
        let cpuct_log = if self.cpuct_log > 0.0 {
            format!("{}(base={})", self.cpuct_log, self.cpuct_base)
        } else {
            "off".into()
        };
        let fpu_root = match self.fpu_root {
            Some(x) => format!("{x}"),
            None => "same".into(),
        };
        let dyn_score = if self.dyn_score > 0.0 { format!("{}", self.dyn_score) } else { "off".into() };
        format!(
            "search: cpuct={} fpu={} su={} batch={} lcb={} cpuct_log={} fpu_base={} fpu_root={} sym={} dyn_score={}",
            self.cpuct,
            self.fpu_reduction,
            self.score_utility,
            self.batch,
            lcb,
            cpuct_log,
            if self.fpu_parent_avg { "parent" } else { "nn" },
            fpu_root,
            if self.symmetry { "on" } else { "off" },
            dyn_score
        )
    }
}

/// The `GONTRAIN_*` search knobs (DESIGN.md, "Search tuning knobs"). Parsed once
/// per process by [`SearchOpts::from_env`]; the defaults are today's constants.
#[derive(Clone, Debug, PartialEq)]
pub struct SearchTuning {
    pub cpuct: f32,
    pub fpu_reduction: f32,
    pub score_utility: f32,
    pub batch: usize,
    pub lcb: bool,
    pub lcb_z: f32,
    pub lcb_min_frac: f32,
    pub cpuct_log: f32,
    pub cpuct_base: f32,
    pub fpu_parent_avg: bool,
    pub fpu_root: Option<f32>,
    pub symmetry: bool,
    pub dyn_score: f32,
}

impl Default for SearchTuning {
    fn default() -> Self {
        Self {
            cpuct: CPUCT,
            fpu_reduction: FPU_REDUCTION,
            score_utility: SCORE_UTILITY,
            batch: BATCH,
            lcb: false,
            lcb_z: LCB_Z,
            lcb_min_frac: LCB_MIN_FRAC,
            cpuct_log: 0.0,
            cpuct_base: CPUCT_BASE,
            fpu_parent_avg: false,
            fpu_root: None,
            symmetry: false,
            dyn_score: 0.0,
        }
    }
}

impl SearchTuning {
    /// Defaults with the environment applied; `get` maps a variable name to its
    /// value (usually [`std::env::var`]). Each value that is set but invalid
    /// produces one warning; the default stays.
    pub fn parse(get: impl Fn(&str) -> Option<String>) -> (Self, Vec<String>) {
        let mut t = Self::default();
        let mut warns = Vec::new();
        env_f32(&get, &mut warns, "GONTRAIN_CPUCT", &mut t.cpuct, |x| x > 0.0, "a number > 0");
        env_f32(&get, &mut warns, "GONTRAIN_FPU", &mut t.fpu_reduction, |x| x >= 0.0, "a number >= 0");
        env_f32(
            &get,
            &mut warns,
            "GONTRAIN_SCORE_UTILITY",
            &mut t.score_utility,
            |x| x >= 0.0,
            "a number >= 0",
        );
        if let Some(v) = get("GONTRAIN_BATCH") {
            match v.trim().parse::<usize>().ok().filter(|x| *x >= 1) {
                Some(x) => t.batch = x,
                None => warns.push(format!(
                    "GONTRAIN_BATCH='{v}': expected an integer >= 1, keeping {}",
                    t.batch
                )),
            }
        }
        if let Some(v) = get("GONTRAIN_LCB") {
            match v.trim().to_ascii_lowercase().as_str() {
                "on" | "1" => t.lcb = true,
                "off" | "0" => t.lcb = false,
                _ => warns.push(format!(
                    "GONTRAIN_LCB='{v}': expected on|off, keeping {}",
                    if t.lcb { "on" } else { "off" }
                )),
            }
        }
        env_f32(&get, &mut warns, "GONTRAIN_LCB_Z", &mut t.lcb_z, |_| true, "a number");
        env_f32(&get, &mut warns, "GONTRAIN_LCB_MIN_FRAC", &mut t.lcb_min_frac, |_| true, "a number");
        env_f32(&get, &mut warns, "GONTRAIN_CPUCT_LOG", &mut t.cpuct_log, |x| x >= 0.0, "a number >= 0");
        env_f32(&get, &mut warns, "GONTRAIN_CPUCT_BASE", &mut t.cpuct_base, |x| x > 0.0, "a number > 0");
        env_bool(&get, &mut warns, "GONTRAIN_FPU_PARENT_AVG", &mut t.fpu_parent_avg);
        if let Some(v) = get("GONTRAIN_FPU_ROOT") {
            match v.trim().parse::<f32>().ok().filter(|x| x.is_finite() && *x >= 0.0) {
                Some(x) => t.fpu_root = Some(x),
                None => warns.push(format!(
                    "GONTRAIN_FPU_ROOT='{v}': expected a number >= 0, keeping {}",
                    match t.fpu_root {
                        Some(x) => format!("{x}"),
                        None => "the FPU reduction".into(),
                    }
                )),
            }
        }
        env_bool(&get, &mut warns, "GONTRAIN_SYMMETRY", &mut t.symmetry);
        env_f32(&get, &mut warns, "GONTRAIN_DYN_SCORE", &mut t.dyn_score, |x| x >= 0.0, "a number >= 0");
        (t, warns)
    }
}

/// One `GONTRAIN_*` float: unset keeps the default, an invalid value pushes one
/// warning. `slot` still holds the default when the value is rejected.
fn env_f32(
    get: &dyn Fn(&str) -> Option<String>,
    warns: &mut Vec<String>,
    name: &str,
    slot: &mut f32,
    valid: fn(f32) -> bool,
    expect: &str,
) {
    let Some(v) = get(name) else {
        return;
    };
    match v.trim().parse::<f32>().ok().filter(|x| x.is_finite() && valid(*x)) {
        Some(x) => *slot = x,
        None => warns.push(format!("{name}='{v}': expected {expect}, keeping {slot}")),
    }
}

/// One `GONTRAIN_*` switch: `on|off|1|0` (case-insensitive); anything else warns
/// once and keeps the default.
fn env_bool(get: &dyn Fn(&str) -> Option<String>, warns: &mut Vec<String>, name: &str, slot: &mut bool) {
    let Some(v) = get(name) else {
        return;
    };
    match v.trim().to_ascii_lowercase().as_str() {
        "on" | "1" => *slot = true,
        "off" | "0" => *slot = false,
        _ => warns.push(format!(
            "{name}='{v}': expected on|off, keeping {}",
            if *slot { "on" } else { "off" }
        )),
    }
}

#[inline]
fn cpuct_at(cpuct: f32, cpuct_log: f32, base: f32, parent_visits: u32) -> f32 {
    if cpuct_log > 0.0 {
        cpuct + cpuct_log * ((parent_visits as f32 + base) / base).ln()
    } else {
        cpuct
    }
}

/// The PUCT selection parameters of one search, from [`SearchOpts`].
#[derive(Clone, Copy)]
struct Sel {
    cpuct: f32,
    cpuct_log: f32,
    cpuct_base: f32,
    fpu_red: f32,
    fpu_root: f32,
    fpu_parent_avg: bool,
    forced_k: f32,
}

impl Sel {
    fn new(o: &SearchOpts) -> Self {
        Self {
            cpuct: o.cpuct,
            cpuct_log: o.cpuct_log,
            cpuct_base: o.cpuct_base,
            fpu_red: o.fpu_reduction,
            fpu_root: o.fpu_root.unwrap_or(o.fpu_reduction),
            fpu_parent_avg: o.fpu_parent_avg,
            forced_k: o.forced_k,
        }
    }
}

/// Leaf utility: the static `winrate + su * tanh(score / 20)`, plus (with
/// `dyn_score > 0`) `dyn_score * tanh((score - root_score) / 10)` where
/// `root_score` is turned into the leaf's view (sign flips every ply). Both terms
/// are odd in (score, root_score), so `1 - u` in the backup is still the parent's
/// utility.
#[derive(Clone, Copy)]
struct Util {
    su: f32,
    dyn_score: f32,
    /// The root's mean score (root side-to-move view), fixed for one search.
    root_score: f32,
}

impl Util {
    /// `depth` = plies below the root (path length - 1).
    #[inline]
    fn at(&self, win: f32, score: f32, depth: usize) -> f32 {
        let mut u = utility(win, score, self.su);
        if self.dyn_score > 0.0 {
            let r = if depth % 2 == 1 { -self.root_score } else { self.root_score };
            u += self.dyn_score * ((score - r) / 10.0).tanh();
        }
        u
    }

    /// [`terminal_value`] with the dynamic score term.
    fn terminal(&self, board: &Board, depth: usize) -> TermValue {
        let mut tv = terminal_value(board, self.su);
        if self.dyn_score > 0.0 {
            tv.util = self.at(tv.win, tv.score, depth);
        }
        tv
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
    /// Child-side sum of utilities; `util_sum / visits` is the mean the search's
    /// q maximises (`1 - that` in the root player's view). 0 when `visits == 0`.
    pub util_sum: f32,
    /// Child-side sum of squared utilities, for the LCB variance. 0 when `visits == 0`.
    pub util_sq_sum: f32,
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
    tempered: bool,
    n: usize,
    own_sum: Vec<f32>,
    own_n: u32,
    /// Root visit count at which the current search stops.
    target: u32,
    /// The last gather found nothing to do (every line blocked).
    stalled: bool,
    /// Leaves handed out by [`Self::gather`] and not yet [`Self::finish`]ed.
    pending: Vec<PendingLeaf>,
    paths: Vec<u32>,
    scratch: Option<Board>,
    /// Picks each leaf's symmetry (`symmetry` on); reseeded from the caller's RNG at
    /// every [`Self::begin`], so a fixed seed stays reproducible.
    sym_rng: Rng,
    sym_buf: Vec<f32>,
    /// Root mean score for the dynamic score utility, fixed during one search.
    root_score: f32,
    /// Fresh root: `root_score` is set from the root's network eval when it arrives.
    root_score_pending: bool,
}

/// Children of a node are contiguous in the arena: `first .. first + nch`.
#[derive(Clone)]
struct Node {
    mv: u16,
    nch: u16,
    first: u32,
    prior: f32,
    base_prior: f32,
    visits: u32,
    vl: u32,
    util_sum: f32,
    /// Sum of squared utilities (same view as `util_sum`); `util_sq_sum / visits -
    /// (util_sum / visits)^2` is the utility variance the LCB selection needs.
    util_sq_sum: f32,
    win_sum: f32,
    score_sum: f32,
    nn_util: f32,
    key: u64,
    expanded: bool,
    terminal: bool,
}

impl Node {
    fn child(mv: u16, prior: f32) -> Self {
        Self {
            mv,
            nch: 0,
            first: 0,
            prior,
            base_prior: prior,
            visits: 0,
            vl: 0,
            util_sum: 0.0,
            util_sq_sum: 0.0,
            win_sum: 0.0,
            score_sum: 0.0,
            nn_util: 0.0,
            key: 0,
            expanded: false,
            terminal: false,
        }
    }

    #[inline]
    fn kids(&self) -> std::ops::Range<u32> {
        self.first..self.first + self.nch as u32
    }
}

struct PendingLeaf {
    path_start: u32,
    path_len: u32,
    key: u64,
    /// Legal, non-pruned points to expand (pass is always added).
    moves: PointMask,
    /// Symmetry the leaf's planes were encoded under (0 = identity).
    sym: u8,
}

enum Descend {
    Blocked,
    Terminal,
    Leaf,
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
            tempered: false,
            n: 0,
            own_sum: Vec::new(),
            own_n: 0,
            target: 0,
            stalled: false,
            pending: Vec::new(),
            paths: Vec::new(),
            scratch: None,
            sym_rng: Rng::new(0),
            sym_buf: Vec::new(),
            root_score: 0.0,
            root_score_pending: false,
        }
    }

    fn util(&self, opts: &SearchOpts) -> Util {
        Util { su: opts.score_utility, dyn_score: opts.dyn_score, root_score: self.root_score }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.root = 0;
        self.noised = false;
        self.tempered = false;
        self.n = 0;
        self.own_sum.clear();
        self.own_n = 0;
        self.target = 0;
        self.stalled = false;
        self.pending.clear();
        self.paths.clear();
        self.root_score = 0.0;
        self.root_score_pending = false;
    }

    /// Nodes in the arena (including ones left over from earlier roots).
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Move the root to the expanded child reached by `mv`.
    pub fn advance(&mut self, mv: u16) {
        if self.nodes.is_empty() {
            return;
        }
        for c in self.nodes[self.root as usize].kids() {
            let node = &self.nodes[c as usize];
            if node.mv == mv && node.expanded {
                self.root = c;
                self.noised = false;
                self.tempered = false;
                return;
            }
        }
        self.clear();
    }

    /// Blocking search: [`Self::begin`], then gather / evaluate / finish until done.
    pub fn search(
        &mut self,
        board: &Board,
        eval: &dyn Evaluator,
        opts: &SearchOpts,
        rng: &mut Rng,
    ) -> Result<SearchResult, String> {
        self.begin(board, opts, rng);
        let mut planes = Vec::new();
        let mut globals = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        if opts.threads.max(1) > 1 {
            // The root must be expanded before the workers can share the tree.
            while !self.done() && !self.nodes[self.root as usize].expanded {
                self.step(board, eval, opts, rng, &mut planes, &mut globals)?;
            }
            if !self.done() {
                let target = self.target;
                self.search_mt(board, eval, opts, target)?;
            }
            return Ok(self.result(board.n()));
        }
        while !self.done() {
            self.step(board, eval, opts, rng, &mut planes, &mut globals)?;
        }
        Ok(self.result(board.n()))
    }

    fn step(
        &mut self,
        board: &Board,
        eval: &dyn Evaluator,
        opts: &SearchOpts,
        rng: &mut Rng,
        planes: &mut Vec<f32>,
        globals: &mut Vec<f32>,
    ) -> Result<(), String> {
        planes.clear();
        globals.clear();
        let k = self.gather(board, opts, planes, globals);
        if k == 0 {
            return Ok(());
        }
        match eval.evaluate(board.n(), planes, globals) {
            Ok(heads) if heads.len() == k => {
                self.finish(&heads, opts, rng);
                Ok(())
            }
            Ok(_) => {
                self.abandon();
                Err("evaluator batch length".into())
            }
            Err(e) => {
                self.abandon();
                Err(e)
            }
        }
    }

    /// Start (or continue on a reused tree) a search of `opts.visits` more visits.
    /// A fresh root's own evaluation counts as its first visit.
    pub fn begin(&mut self, board: &Board, opts: &SearchOpts, rng: &mut Rng) {
        self.abandon();
        self.stalled = false;
        let key = board.position_key();
        let want = opts.visits.max(1);
        let same = !self.nodes.is_empty()
            && self.n == board.n()
            && self.nodes[self.root as usize].expanded
            && self.nodes[self.root as usize].key == key;
        self.own_sum.clear();
        self.own_sum.resize(board.n2(), 0.0);
        self.own_n = 0;
        if opts.symmetry {
            self.sym_rng = Rng::new(rng.next_u64());
        }
        self.root_score_pending = false;
        if same {
            let r = &self.nodes[self.root as usize];
            self.root_score = r.score_sum / r.visits.max(1) as f32;
            let cur = self.nodes[self.root as usize].visits;
            self.target = if opts.count_reused { cur.max(want) } else { cur.saturating_add(want) };
            self.prep_root(board.n(), opts, rng);
            return;
        }
        self.nodes.clear();
        self.root = 0;
        self.n = board.n();
        self.noised = false;
        self.tempered = false;
        self.target = want;
        self.root_score = 0.0;
        self.root_score_pending = true;
        let mut root = Node::child(PASS, 1.0);
        root.key = key;
        self.nodes.push(root);
        if board.game_over() {
            self.root_score_pending = false;
            let tv = terminal_value(board, opts.score_utility);
            let node = &mut self.nodes[0];
            node.expanded = true;
            node.terminal = true;
            node.visits = want;
            node.util_sum = tv.util * want as f32;
            node.util_sq_sum = tv.util * tv.util * want as f32;
            node.win_sum = tv.win * want as f32;
            node.score_sum = tv.score * want as f32;
            node.nn_util = tv.util;
            self.noised = true;
            self.tempered = true;
            add_own(&mut self.own_sum, &mut self.own_n, &tv.own, 1);
        }
    }

    /// True when the current search has reached its visit target (or cannot progress).
    pub fn done(&self) -> bool {
        self.nodes.is_empty() || self.stalled || self.nodes[self.root as usize].visits >= self.target
    }

    /// Root temperature, then Dirichlet noise; each once per root.
    fn prep_root(&mut self, n: usize, opts: &SearchOpts, rng: &mut Rng) {
        let root = &self.nodes[self.root as usize];
        if !root.expanded || root.terminal {
            return;
        }
        if !self.tempered {
            let t = opts.root_policy_temp;
            if t > 0.0 && (t - 1.0).abs() > 1e-6 {
                temper_priors(&mut self.nodes, self.root, t);
                self.noised = false;
            }
            self.tempered = true;
        }
        if opts.noise && !self.noised {
            apply_noise(&mut self.nodes, self.root, rng, noise_alpha(n), opts.noise_eps);
            self.noised = true;
        }
    }

    /// Descend up to `opts.batch` times. Terminal lines are backed up at once; each new
    /// leaf is encoded and appended to `planes` / `globals` (sample-major). Returns how
    /// many leaves were appended; pass exactly that many heads to [`Self::finish`].
    pub fn gather(
        &mut self,
        board: &Board,
        opts: &SearchOpts,
        planes: &mut Vec<f32>,
        globals: &mut Vec<f32>,
    ) -> usize {
        if self.done() {
            return 0;
        }
        let n2 = board.n2();
        let per = PLANES * n2;
        let mut scratch = self.scratch.take().unwrap_or_else(|| board.clone());
        let root = self.root;
        let root_open = self.nodes[root as usize].expanded;
        let mut leaves = 0usize;
        let mut terminals = 0u32;
        let batch = if root_open { opts.batch.max(1) } else { 1 };
        let sel = Sel::new(opts);
        let util = self.util(opts);
        let n = board.n();
        for _ in 0..batch {
            if self.nodes[root as usize].visits + leaves as u32 >= self.target {
                break;
            }
            scratch.copy_from(board);
            let start = self.paths.len();
            match descend(&mut self.nodes, root, &mut scratch, &sel, &mut self.paths) {
                Descend::Blocked => {
                    self.paths.truncate(start);
                    break;
                }
                Descend::Terminal => {
                    let path = &self.paths[start..];
                    let tv = util.terminal(&scratch, path.len() - 1);
                    backup(&mut self.nodes, path, root, tv.util, tv.win, tv.score);
                    add_own(&mut self.own_sum, &mut self.own_n, &tv.own, path.len());
                    self.paths.truncate(start);
                    terminals += 1;
                }
                Descend::Leaf => {
                    let leaf = *self.paths.last().unwrap();
                    if scratch.game_over() {
                        mark_terminal(&mut self.nodes, leaf, &scratch, opts.score_utility);
                        let path = &self.paths[start..];
                        let tv = util.terminal(&scratch, path.len() - 1);
                        backup(&mut self.nodes, path, root, tv.util, tv.win, tv.score);
                        add_own(&mut self.own_sum, &mut self.own_n, &tv.own, path.len());
                        self.paths.truncate(start);
                        terminals += 1;
                        continue;
                    }
                    let base = planes.len();
                    planes.resize(base + per, 0.0);
                    let gbase = globals.len();
                    globals.resize(gbase + GLOBALS, 0.0);
                    let legal = features::encode_into(&scratch, &mut planes[base..], &mut globals[gbase..]);
                    let sym = if opts.symmetry {
                        let s = self.sym_rng.gen_index(features::SYMMETRIES) as u8;
                        features::sym_planes(n, s, &mut planes[base..], &mut self.sym_buf);
                        s
                    } else {
                        0
                    };
                    let moves = leaf_moves(&scratch, legal, opts);
                    self.pending.push(PendingLeaf {
                        path_start: start as u32,
                        path_len: (self.paths.len() - start) as u32,
                        key: scratch.position_key(),
                        moves,
                        sym,
                    });
                    leaves += 1;
                }
            }
        }
        self.scratch = Some(scratch);
        if leaves == 0 && terminals == 0 {
            self.stalled = true;
        }
        leaves
    }

    /// Expand and back up the leaves of the last [`Self::gather`], one head each, in order.
    pub fn finish(&mut self, heads: &[HeadOut], opts: &SearchOpts, rng: &mut Rng) {
        let pending = std::mem::take(&mut self.pending);
        let root = self.root;
        for (leaf, head) in pending.iter().zip(heads) {
            let path = &self.paths[leaf.path_start as usize..(leaf.path_start + leaf.path_len) as usize];
            let idx = *path.last().unwrap();
            if self.root_score_pending && path.len() == 1 {
                self.root_score = head.score;
                self.root_score_pending = false;
            }
            let util = Util { su: opts.score_utility, dyn_score: opts.dyn_score, root_score: self.root_score }
                .at(head.win, head.score, path.len() - 1);
            let unsym;
            let (logits, own): (&[f32], &[f32]) = if leaf.sym != 0 {
                unsym = (
                    features::sym_inverse(self.n, leaf.sym, &head.policy_logits),
                    features::sym_inverse(self.n, leaf.sym, &head.ownership),
                );
                (&unsym.0, &unsym.1)
            } else {
                (&head.policy_logits, &head.ownership)
            };
            expand(&mut self.nodes, idx, leaf.key, &leaf.moves, logits, util);
            backup(&mut self.nodes, path, root, util, head.win, head.score);
            add_own(&mut self.own_sum, &mut self.own_n, own, path.len());
        }
        if pending.len() > heads.len() {
            for leaf in &pending[heads.len()..] {
                let path = &self.paths[leaf.path_start as usize..(leaf.path_start + leaf.path_len) as usize];
                undo_vl(&mut self.nodes, path, root);
            }
        }
        self.paths.clear();
        let mut pending = pending;
        pending.clear();
        self.pending = pending;
        if !self.tempered || (opts.noise && !self.noised) {
            self.prep_root(self.n, opts, rng);
        }
    }

    /// Drop the leaves of an unfinished gather (evaluator error): undo their virtual loss.
    pub fn abandon(&mut self) {
        let root = self.root;
        for leaf in &self.pending {
            let path = &self.paths[leaf.path_start as usize..(leaf.path_start + leaf.path_len) as usize];
            undo_vl(&mut self.nodes, path, root);
        }
        self.pending.clear();
        self.paths.clear();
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
        let util = self.util(opts);
        let seeds: Vec<Option<u64>> =
            (0..threads).map(|_| if opts.symmetry { Some(self.sym_rng.next_u64()) } else { None }).collect();
        thread::scope(|scope| {
            for seed in seeds {
                let shared = Arc::clone(&shared);
                scope.spawn(move || worker(shared, board, eval, opts, util, seed.map(Rng::new)));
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

    /// Snapshot of the root after a search.
    pub fn result(&self, n: usize) -> SearchResult {
        let root = &self.nodes[self.root as usize];
        let rv = root.visits.max(1) as f32;
        let n2 = n * n;
        let mut moves = Vec::with_capacity(root.nch as usize);
        for c in root.kids() {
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
                util_sum: ch.util_sum,
                util_sq_sum: ch.util_sq_sum,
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

    /// KataGo policy target pruning. Per root child (same order as
    /// [`SearchResult::moves`]), its visits minus the forced playouts PUCT would not
    /// have chosen: a non-best child loses up to `sqrt(k · P · total)` visits, but never
    /// so many that its PUCT value would rise above the most-visited child's. Children
    /// left with ≤ 1 visit are dropped. The best child keeps all its visits.
    pub fn pruned_visits(&self, opts: &SearchOpts) -> Vec<u32> {
        let Some(root) = self.nodes.get(self.root as usize) else {
            return Vec::new();
        };
        let kids: Vec<&Node> = root.kids().map(|c| &self.nodes[c as usize]).collect();
        let mut out: Vec<u32> = kids.iter().map(|c| c.visits).collect();
        if kids.is_empty() || opts.forced_k <= 0.0 {
            return out;
        }
        let total: u32 = kids.iter().map(|c| c.visits).sum();
        let mut best = 0usize;
        for i in 1..kids.len() {
            if kids[i].visits > kids[best].visits {
                best = i;
            }
        }
        if kids[best].visits == 0 {
            return out;
        }
        let sqrt_n = (root.visits.max(1) as f32).sqrt();
        let q = |c: &Node| 1.0 - c.util_sum / c.visits.max(1) as f32;
        let b = kids[best];
        let cpuct = opts.cpuct_at(root.visits);
        let best_s = q(b) + cpuct * b.prior * sqrt_n / (1.0 + b.visits as f32);
        for (i, c) in kids.iter().enumerate() {
            if i == best || c.visits == 0 {
                continue;
            }
            let forced = (opts.forced_k * c.prior * total as f32).sqrt();
            let gap = best_s - q(c);
            // Fewest visits that keep this child's PUCT value at or below the best's.
            let floor = if gap > 0.0 {
                (cpuct * c.prior * sqrt_n / gap - 1.0).ceil().max(0.0)
            } else {
                c.visits as f32
            };
            let keep = (c.visits as f32 - forced).max(floor).min(c.visits as f32).max(0.0);
            let keep = keep as u32;
            out[i] = if keep <= 1 { 0 } else { keep };
        }
        out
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
    util: Util,
    mut sym_rng: Option<Rng>,
) {
    let sel = Sel::new(opts);
    let mut paths: Vec<u32> = Vec::new();
    loop {
        // (path range, leaf board)
        let mut leaves: Vec<(usize, usize, Board)> = Vec::new();
        paths.clear();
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
                let start = paths.len();
                match descend(&mut g.nodes, root, &mut b, &sel, &mut paths) {
                    Descend::Blocked => {
                        paths.truncate(start);
                        blocked = true;
                        break;
                    }
                    Descend::Terminal => {
                        let tv = util.terminal(&b, paths.len() - start - 1);
                        let g = &mut *g;
                        backup(&mut g.nodes, &paths[start..], root, tv.util, tv.win, tv.score);
                        add_own(&mut g.own_sum, &mut g.own_n, &tv.own, paths.len() - start);
                        paths.truncate(start);
                    }
                    Descend::Leaf => {
                        g.inflight += 1;
                        leaves.push((start, paths.len(), b));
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
        let evaled = eval_leaves(eval, opts, util, &leaves, sym_rng.as_mut());
        let mut g = match shared.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let g = &mut *g;
        let root = g.root;
        match evaled {
            Err(e) => {
                for (s, t, _) in &leaves {
                    undo_vl(&mut g.nodes, &paths[*s..*t], root);
                }
                g.inflight = g.inflight.saturating_sub(leaves.len() as u32);
                g.err = Some(e);
                return;
            }
            Ok(done) => {
                for (item, (s, t, b)) in done.into_iter().zip(&leaves) {
                    let path = &paths[*s..*t];
                    let leaf = *path.last().unwrap();
                    match item {
                        LeafOut::Terminal(tv) => {
                            mark_terminal(&mut g.nodes, leaf, b, opts.score_utility);
                            backup(&mut g.nodes, path, root, tv.util, tv.win, tv.score);
                            add_own(&mut g.own_sum, &mut g.own_n, &tv.own, path.len());
                        }
                        LeafOut::Net(head, moves) => {
                            let util = util.at(head.win, head.score, path.len() - 1);
                            expand(&mut g.nodes, leaf, b.position_key(), &moves, &head.policy_logits, util);
                            backup(&mut g.nodes, path, root, util, head.win, head.score);
                            add_own(&mut g.own_sum, &mut g.own_n, &head.ownership, path.len());
                        }
                    }
                    g.inflight = g.inflight.saturating_sub(1);
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum LeafOut {
    Terminal(TermValue),
    Net(HeadOut, PointMask),
}

#[cfg(not(target_arch = "wasm32"))]
fn eval_leaves(
    eval: &dyn Evaluator,
    opts: &SearchOpts,
    util: Util,
    leaves: &[(usize, usize, Board)],
    mut sym_rng: Option<&mut Rng>,
) -> Result<Vec<LeafOut>, String> {
    let mut syms = Vec::new();
    let mut buf = Vec::new();
    let mut out: Vec<Option<LeafOut>> = Vec::with_capacity(leaves.len());
    let mut masks = Vec::new();
    let mut net_idx = Vec::new();
    let mut planes = Vec::new();
    let mut globals = Vec::new();
    let mut n = 0usize;
    for (i, (s, t, b)) in leaves.iter().enumerate() {
        if b.game_over() {
            out.push(Some(LeafOut::Terminal(util.terminal(b, t - s - 1))));
        } else {
            n = b.n();
            let base = planes.len();
            planes.resize(base + PLANES * b.n2(), 0.0);
            let gbase = globals.len();
            globals.resize(gbase + GLOBALS, 0.0);
            let legal = features::encode_into(b, &mut planes[base..], &mut globals[gbase..]);
            let sym = match sym_rng.as_deref_mut() {
                Some(r) => {
                    let s = r.gen_index(features::SYMMETRIES) as u8;
                    features::sym_planes(n, s, &mut planes[base..], &mut buf);
                    s
                }
                None => 0,
            };
            syms.push(sym);
            masks.push(leaf_moves(b, legal, opts));
            net_idx.push(i);
            out.push(None);
        }
    }
    if !net_idx.is_empty() {
        let heads = eval.evaluate(n, &planes, &globals)?;
        if heads.len() != net_idx.len() {
            return Err("evaluator batch length".into());
        }
        for (((mut h, &i), m), &sym) in heads.into_iter().zip(&net_idx).zip(masks).zip(&syms) {
            if sym != 0 {
                h.policy_logits = features::sym_inverse(n, sym, &h.policy_logits);
                h.ownership = features::sym_inverse(n, sym, &h.ownership);
            }
            out[i] = Some(LeafOut::Net(h, m));
        }
    }
    Ok(out.into_iter().map(|o| o.unwrap()).collect())
}

/// Walk from `root` by PUCT, playing moves on `board` and pushing node indices onto
/// `path` (root first). On `Blocked` the virtual loss of this walk is already undone.
fn descend(
    nodes: &mut [Node],
    root: u32,
    board: &mut Board,
    sel: &Sel,
    path: &mut Vec<u32>,
) -> Descend {
    let start = path.len();
    path.push(root);
    let mut node = root;
    let limit = board.n2() * 3 + 4;
    loop {
        if path.len() - start > limit {
            undo_vl(nodes, &path[start..], root);
            return Descend::Blocked;
        }
        if nodes[node as usize].terminal {
            return Descend::Terminal;
        }
        if !nodes[node as usize].expanded {
            return Descend::Leaf;
        }
        match select_score(nodes, node, sel, node == root) {
            None => {
                undo_vl(nodes, &path[start..], root);
                return Descend::Blocked;
            }
            Some(c) => {
                let mv = nodes[c as usize].mv;
                if board.play(mv).is_err() {
                    undo_vl(nodes, &path[start..], root);
                    return Descend::Blocked;
                }
                nodes[c as usize].vl += 1;
                path.push(c);
                node = c;
            }
        }
    }
}

fn select_score(nodes: &[Node], parent: u32, sel: &Sel, is_root: bool) -> Option<u32> {
    let p = &nodes[parent as usize];
    if p.nch == 0 {
        return None;
    }
    let kids = &nodes[p.first as usize..p.first as usize + p.nch as usize];
    let mut mass = 0f32;
    let mut total = 0u32;
    let mut any = false;
    for ch in kids {
        if ch.visits + ch.vl > 0 {
            mass += ch.prior;
        }
        total += ch.visits + ch.vl;
        // An unexpanded node already chosen by this batch is in flight.
        if !ch.expanded && !ch.terminal && ch.vl > 0 {
            continue;
        }
        any = true;
    }
    if !any {
        return None;
    }
    let (fpu_red, forced_k) = if is_root { (sel.fpu_root, sel.forced_k) } else { (sel.fpu_red, 0.0) };
    // FPU base: the parent's network utility, or (fpu_parent_avg) its mean backed-up
    // utility once it has more than its own evaluation.
    let fpu_base = if sel.fpu_parent_avg && p.visits > 1 { p.util_sum / p.visits as f32 } else { p.nn_util };
    let fpu = fpu_base - fpu_red * mass.sqrt();
    let cpuct = cpuct_at(sel.cpuct, sel.cpuct_log, sel.cpuct_base, p.visits);
    let sqrt_n = (p.visits.max(1) as f32).sqrt();
    let force_scale = forced_k * total as f32;
    let mut best_s = f32::NEG_INFINITY;
    let mut best: Option<u32> = None;
    for (i, ch) in kids.iter().enumerate() {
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
        let mut s = q + u;
        if force_scale > 0.0 && ch.prior > 0.0 && (n as f32) < (force_scale * ch.prior).sqrt() {
            s += 1e6;
        }
        if best.is_none() || s > best_s {
            best_s = s;
            best = Some(p.first + i as u32);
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
        node.util_sq_sum += util * util;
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

/// Add a leaf's ownership (leaf side-to-move view) into the root's sum. `path_len`
/// counts the root, so an even number of plies below the root keeps the sign.
fn add_own(sum: &mut [f32], n: &mut u32, own: &[f32], path_len: usize) {
    if own.len() != sum.len() || path_len == 0 {
        return;
    }
    if (path_len - 1) % 2 == 1 {
        for (s, &v) in sum.iter_mut().zip(own) {
            *s -= v;
        }
    } else {
        for (s, &v) in sum.iter_mut().zip(own) {
            *s += v;
        }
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
    node.nch = 0;
}

/// Bit 383 of a move mask (never a board point: 19x19 = 361) marks "do not add pass".
const NO_PASS_WORD: usize = 5;
const NO_PASS_BIT: u64 = 1u64 << 63;

/// Legal moves to expand at `board`, after eye pruning and the early-pass rule.
fn leaf_moves(board: &Board, legal: PointMask, opts: &SearchOpts) -> PointMask {
    let mut m = if opts.prune_eyes { drop_eyes(board, legal) } else { legal };
    let any = m.iter().any(|&w| w != 0);
    if any && board.moves_played() < opts.min_pass_ply {
        m[NO_PASS_WORD] |= NO_PASS_BIT;
    }
    m
}

fn drop_eyes(board: &Board, mut mask: PointMask) -> PointMask {
    let stm = board.to_move();
    for (w, word) in mask.iter_mut().enumerate() {
        let mut bits = *word;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if board.is_true_eye(w * 64 + b, stm) {
                *word &= !(1u64 << b);
            }
        }
    }
    mask
}

/// Expand `idx` with children for every point in `moves` plus pass, priors from a
/// softmax over `logits`. `util` is the node's own network utility (used for FPU).
fn expand(nodes: &mut Vec<Node>, idx: u32, key: u64, moves: &PointMask, logits: &[f32], util: f32) {
    let n2 = logits.len().saturating_sub(1);
    let first = nodes.len() as u32;
    let mut max = f32::NEG_INFINITY;
    let no_pass = moves[NO_PASS_WORD] & NO_PASS_BIT != 0;
    for (w, &word) in moves.iter().enumerate() {
        let mut bits = if w == NO_PASS_WORD { word & !NO_PASS_BIT } else { word };
        while bits != 0 {
            let p = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let l = *logits.get(p).unwrap_or(&0.0);
            max = max.max(l);
            nodes.push(Node::child(p as u16, l));
        }
    }
    if !no_pass {
        let lp = *logits.get(n2).unwrap_or(&0.0);
        max = max.max(lp);
        nodes.push(Node::child(PASS, lp));
    }
    let kids = &mut nodes[first as usize..];
    let mut sum = 0f32;
    for k in kids.iter_mut() {
        let e = (k.prior - max).exp();
        k.prior = e;
        sum += e;
    }
    let count = kids.len();
    for k in kids.iter_mut() {
        let p = if sum > 0.0 && sum.is_finite() { k.prior / sum } else { 1.0 / count as f32 };
        k.prior = p;
        k.base_prior = p;
    }
    let node = &mut nodes[idx as usize];
    node.first = first;
    node.nch = count as u16;
    node.expanded = true;
    node.terminal = false;
    node.key = key;
    node.nn_util = util;
}

/// Root policy temperature on the clean priors: `P ← P^(1/T) / Σ`, which equals
/// `softmax(logits / T)` over the same legal moves.
fn temper_priors(nodes: &mut [Node], root: u32, t: f32) {
    let range = nodes[root as usize].kids();
    let inv = 1.0 / t;
    let mut sum = 0f32;
    for c in range.clone() {
        let p = nodes[c as usize].base_prior.max(0.0).powf(inv);
        nodes[c as usize].base_prior = p;
        sum += p;
    }
    if sum <= 0.0 {
        return;
    }
    for c in range {
        let k = &mut nodes[c as usize];
        k.base_prior /= sum;
        k.prior = k.base_prior;
    }
}

fn apply_noise(nodes: &mut [Node], root: u32, rng: &mut Rng, alpha: f64, eps: f32) {
    let range = nodes[root as usize].kids();
    let k = range.len();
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
    for (i, c) in range.enumerate() {
        let noise = (gs[i] / sum) as f32;
        let p = &mut nodes[c as usize].prior;
        *p = (1.0 - eps) * *p + eps * noise;
    }
}

fn build_pv(nodes: &[Node], start: u32, limit: usize) -> Vec<u16> {
    let mut pv = vec![nodes[start as usize].mv];
    let mut node = start;
    while pv.len() < limit {
        let range = nodes[node as usize].kids();
        if range.is_empty() {
            break;
        }
        let mut best = range.start;
        let mut best_v = nodes[best as usize].visits;
        for c in range.skip(1) {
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

/// KataGo-style LCB move selection over the root children: among children with at
/// least `max(2, lcb_min_frac * max_child_visits)` visits, the one with the highest
/// `lcb = mean - z * stdev_of_mean`, where `mean = 1 - util_sum / visits` (the
/// root player's view, the same q the search maximises) and
/// `stdev_of_mean = sqrt(max(variance, 1e-4) / visits)`. Children under the visit
/// floor are not eligible (a lucky shallow child cannot win on its mean alone).
/// `None` when `lcb` is off, or no child reaches the floor — the caller then falls
/// back to the plain visit argmax.
pub fn lcb_move(moves: &[MoveStat], opts: &SearchOpts) -> Option<u16> {
    if !opts.lcb {
        return None;
    }
    let max_v = moves.iter().map(|m| m.visits).max()?;
    let floor = 2.0f32.max(opts.lcb_min_frac * max_v as f32);
    let mut best: Option<(f32, u16)> = None;
    for m in moves {
        if (m.visits as f32) < floor {
            continue;
        }
        let v = m.visits as f32;
        let child_mean = m.util_sum / v;
        let var = m.util_sq_sum / v - child_mean * child_mean;
        let lcb = (1.0 - child_mean) - opts.lcb_z * (var.max(1e-4) / v).sqrt();
        let better = match best {
            Some((b, _)) => lcb > b,
            None => true,
        };
        if better {
            best = Some((lcb, m.mv));
        }
    }
    best.map(|(_, mv)| mv)
}

/// The final move for play (match seats, `gtp`, `serve` genmove): [`select_move`]
/// at the given temperature, except that a temperature-0 pick with `lcb` on uses
/// [`lcb_move`] instead of the visit argmax. Self-play keeps calling
/// [`select_move`] directly: LCB must not touch the temperature-sampled opening
/// moves, and it never changes the recorded policy targets.
pub fn select_final_move(moves: &[MoveStat], temp: f32, opts: &SearchOpts, rng: &mut Rng) -> u16 {
    if temp < 1e-3 && opts.lcb {
        if let Some(mv) = lcb_move(moves, opts) {
            return mv;
        }
    }
    select_move(moves, temp, rng)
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

/// Normalised distribution from per-move visit counts (aligned with `moves`), pass
/// last. Used with [`Searcher::pruned_visits`]. Falls back to [`policy_target`] when
/// every count is 0.
pub fn policy_target_from_visits(moves: &[MoveStat], visits: &[u32], n2: usize) -> Vec<f32> {
    let mut p = vec![0f32; n2 + 1];
    let mut sum = 0f64;
    for (m, &v) in moves.iter().zip(visits) {
        let idx = if m.mv == PASS || m.mv as usize >= n2 { n2 } else { m.mv as usize };
        p[idx] += v as f32;
        sum += v as f64;
    }
    if sum <= 0.0 {
        return policy_target(moves, n2);
    }
    let inv = (1.0 / sum) as f32;
    for x in &mut p {
        *x *= inv;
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

    fn ms(mv: u16, visits: u32, prior: f32, base: f32) -> MoveStat {
        MoveStat {
            mv,
            visits,
            winrate: 0.5,
            score_lead: 0.0,
            prior,
            base_prior: base,
            util_sum: 0.0,
            util_sq_sum: 0.0,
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

#[cfg(test)]
mod search_tests {
    use super::*;
    use crate::eval::UniformEvaluator;

    #[test]
    fn no_pass_before_min_pass_ply() {
        let b = Board::new(9, 7.5);
        let mut rng = Rng::new(3);
        let mut s = Searcher::new();
        let o = SearchOpts { visits: 64, min_pass_ply: 40, prune_eyes: true, ..SearchOpts::default() };
        let r = s.search(&b, &UniformEvaluator, &o, &mut rng).unwrap();
        assert!(r.moves.iter().all(|m| m.mv != PASS), "pass offered at ply 0");
        let mut s2 = Searcher::new();
        let r2 = s2.search(&b, &UniformEvaluator, &SearchOpts { visits: 64, ..SearchOpts::default() }, &mut rng).unwrap();
        assert!(r2.moves.iter().any(|m| m.mv == PASS), "pass missing when the rule is off");
    }

    /// Fixed logits: `peak` on one point, 0 elsewhere; win 0.5.
    struct Peaked {
        point: usize,
        peak: f32,
    }

    impl Evaluator for Peaked {
        fn evaluate(&self, n: usize, _planes: &[f32], globals: &[f32]) -> Result<Vec<HeadOut>, String> {
            let n2 = n * n;
            Ok((0..globals.len() / GLOBALS)
                .map(|_| {
                    let mut l = vec![0.0; n2 + 1];
                    if self.point < n2 {
                        l[self.point] = self.peak;
                    }
                    HeadOut { policy_logits: l, win: 0.5, score: 0.0, ownership: vec![0.0; n2] }
                })
                .collect())
        }
        fn name(&self) -> &str {
            "peaked"
        }
    }

    fn opts(visits: u32, forced_k: f32) -> SearchOpts {
        SearchOpts { visits, forced_k, ..SearchOpts::default() }
    }

    #[test]
    fn forced_playouts_reach_every_child() {
        let b = Board::new(5, 7.5);
        let ev = Peaked { point: 12, peak: 4.0 };
        let mut rng = Rng::new(1);
        let mut s = Searcher::new();
        let r = s.search(&b, &ev, &opts(300, 0.0), &mut rng).unwrap();
        let starved = r.moves.iter().filter(|m| m.visits == 0).count();
        assert!(starved > 0, "peaked policy without forcing leaves some children unvisited");

        let mut s = Searcher::new();
        let r = s.search(&b, &ev, &opts(300, FORCED_PLAYOUTS_K), &mut rng).unwrap();
        let total: u32 = r.moves.iter().map(|m| m.visits).sum();
        assert_eq!(total + 1, r.root_visits);
        for m in &r.moves {
            let need = (FORCED_PLAYOUTS_K * m.prior * total as f32).sqrt().floor() as u32;
            assert!(m.visits + 1 >= need, "move {} visits {} < forced {need}", m.mv, m.visits);
            assert!(m.visits > 0);
        }
    }

    #[test]
    fn pruning_removes_forced_visits_only_from_non_best() {
        let b = Board::new(5, 7.5);
        let ev = Peaked { point: 12, peak: 4.0 };
        let mut rng = Rng::new(2);
        let mut s = Searcher::new();
        let o = opts(300, FORCED_PLAYOUTS_K);
        let r = s.search(&b, &ev, &o, &mut rng).unwrap();
        let pruned = s.pruned_visits(&o);
        assert_eq!(pruned.len(), r.moves.len());
        let best = (0..r.moves.len()).max_by_key(|&i| (r.moves[i].visits, std::cmp::Reverse(i))).unwrap();
        assert_eq!(pruned[best], r.moves[best].visits, "best keeps all visits");
        assert_eq!(r.moves[best].mv, 12);
        let raw: u32 = r.moves.iter().map(|m| m.visits).sum();
        let kept: u32 = pruned.iter().sum();
        assert!(kept < raw, "{kept} < {raw}");
        for (m, &p) in r.moves.iter().zip(&pruned) {
            assert!(p <= m.visits);
            assert_ne!(p, 1, "1-visit children are dropped");
        }
        let t = policy_target_from_visits(&r.moves, &pruned, 25);
        assert!((t.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(t[12] > 0.5, "target concentrates on the best move: {}", t[12]);
        // Off: unchanged visits.
        assert_eq!(s.pruned_visits(&opts(300, 0.0)), r.moves.iter().map(|m| m.visits).collect::<Vec<_>>());
    }

    #[test]
    fn root_temperature_matches_softmax_over_t() {
        let b = Board::new(3, 7.5);
        let ev = Peaked { point: 4, peak: 2.0 };
        let mut rng = Rng::new(3);
        let mut s = Searcher::new();
        let o = SearchOpts { visits: 1, root_policy_temp: 1.03, ..SearchOpts::default() };
        let r = s.search(&b, &ev, &o, &mut rng).unwrap();
        let t = 1.03f32;
        // 8 points and pass at logit 0, one point at logit 2: softmax(l / T).
        let z = 9.0 + (2.0f32 / t).exp();
        let expect_peak = (2.0f32 / t).exp() / z;
        let peak = r.moves.iter().find(|m| m.mv == 4).unwrap();
        assert!((peak.base_prior - expect_peak).abs() < 1e-5, "{} vs {expect_peak}", peak.base_prior);
        assert!((peak.prior - peak.base_prior).abs() < 1e-7, "no noise");
        let sum: f32 = r.moves.iter().map(|m| m.base_prior).sum();
        assert!((sum - 1.0).abs() < 1e-5);
        // T = 1 keeps the plain softmax.
        let mut s = Searcher::new();
        let r = s.search(&b, &ev, &SearchOpts { visits: 1, ..SearchOpts::default() }, &mut rng).unwrap();
        let peak1 = r.moves.iter().find(|m| m.mv == 4).unwrap().base_prior;
        assert!((peak1 - 2.0f32.exp() / (9.0 + 2.0f32.exp())).abs() < 1e-5);
        assert!(peak1 > peak.base_prior, "temperature > 1 flattens the root policy");
    }

    #[test]
    fn non_root_nodes_get_their_own_fpu_base() {
        let b = Board::new(5, 7.5);
        struct Win(f32);
        impl Evaluator for Win {
            fn evaluate(&self, n: usize, _p: &[f32], g: &[f32]) -> Result<Vec<HeadOut>, String> {
                let n2 = n * n;
                Ok((0..g.len() / GLOBALS)
                    .map(|_| HeadOut { policy_logits: vec![0.0; n2 + 1], win: self.0, score: 0.0, ownership: vec![0.0; n2] })
                    .collect())
            }
            fn name(&self) -> &str {
                "win"
            }
        }
        let mut s = Searcher::new();
        let mut rng = Rng::new(4);
        s.search(&b, &Win(0.7), &opts(40, 0.0), &mut rng).unwrap();
        let expanded: Vec<&Node> = s.nodes.iter().filter(|n| n.expanded && !n.terminal).collect();
        assert!(expanded.len() > 2);
        for n in expanded {
            assert!((n.nn_util - 0.7).abs() < 1e-6, "nn_util {}", n.nn_util);
        }
    }

    #[test]
    fn gather_finish_and_abandon() {
        let b = Board::new(5, 7.5);
        let mut s = Searcher::new();
        let mut rng = Rng::new(5);
        let o = opts(50, 0.0);
        s.begin(&b, &o, &mut rng);
        let (mut planes, mut globals) = (Vec::new(), Vec::new());
        assert_eq!(s.gather(&b, &o, &mut planes, &mut globals), 1, "fresh root is evaluated alone");
        assert_eq!(planes.len(), PLANES * 25);
        let heads = UniformEvaluator.evaluate(5, &planes, &globals).unwrap();
        s.finish(&heads, &o, &mut rng);
        planes.clear();
        globals.clear();
        let k = s.gather(&b, &o, &mut planes, &mut globals);
        assert_eq!(k, o.batch);
        assert_eq!(globals.len(), k * GLOBALS);
        assert!(s.nodes.iter().any(|n| n.vl > 0));
        s.abandon();
        assert!(s.nodes.iter().all(|n| n.vl == 0), "virtual loss undone");
        while !s.done() {
            planes.clear();
            globals.clear();
            let k = s.gather(&b, &o, &mut planes, &mut globals);
            let heads = UniformEvaluator.evaluate(5, &planes, &globals).unwrap();
            assert_eq!(heads.len(), k);
            s.finish(&heads, &o, &mut rng);
        }
        let r = s.result(5);
        assert_eq!(r.root_visits, 50);
        assert!(s.nodes.iter().all(|n| n.vl == 0));
    }

    #[test]
    fn count_reused_tops_up_to_the_budget() {
        let mut b = Board::new(5, 7.5);
        let mut s = Searcher::new();
        let mut rng = Rng::new(7);
        let r = s.search(&b, &UniformEvaluator, &opts(200, 0.0), &mut rng).unwrap();
        let mv = select_move(&r.moves, 0.0, &mut rng);
        b.play(mv).unwrap();
        s.advance(mv);
        let cur = s.nodes[s.root as usize].visits;
        assert!(cur > 1);
        let o = SearchOpts { visits: cur + 5, count_reused: true, ..opts(0, 0.0) };
        let r2 = s.search(&b, &UniformEvaluator, &o, &mut rng).unwrap();
        assert_eq!(r2.root_visits, cur + 5);
        let o = SearchOpts { visits: 1, count_reused: true, ..opts(0, 0.0) };
        let r3 = s.search(&b, &UniformEvaluator, &o, &mut rng).unwrap();
        assert_eq!(r3.root_visits, cur + 5, "already over budget: no new visits");
    }

    #[test]
    fn tree_reuse_keeps_children_contiguous() {
        let mut b = Board::new(5, 7.5);
        let mut s = Searcher::new();
        let mut rng = Rng::new(6);
        let o = opts(64, 0.0);
        let r = s.search(&b, &UniformEvaluator, &o, &mut rng).unwrap();
        let mv = select_move(&r.moves, 0.0, &mut rng);
        b.play(mv).unwrap();
        s.advance(mv);
        let before = s.nodes[s.root as usize].visits;
        assert!(before > 0, "advanced into a searched subtree");
        let r2 = s.search(&b, &UniformEvaluator, &o, &mut rng).unwrap();
        assert_eq!(r2.root_visits, before + 64);
        for m in &r2.moves {
            assert!(b.is_legal(m.mv));
        }
    }
}

#[cfg(test)]
mod tuning_tests {
    use super::*;

    fn map<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k: &str| {
            pairs
                .iter()
                .find(|(name, _)| *name == k)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn env_overrides_apply() {
        let (t, warns) = SearchTuning::parse(map(&[
            ("GONTRAIN_CPUCT", "0.55"),
            ("GONTRAIN_FPU", "0"),
            ("GONTRAIN_SCORE_UTILITY", "0.3"),
            ("GONTRAIN_BATCH", "1"),
            ("GONTRAIN_LCB", "on"),
            ("GONTRAIN_LCB_Z", "2.5"),
            ("GONTRAIN_LCB_MIN_FRAC", "0.25"),
        ]));
        assert_eq!(
            t,
            SearchTuning {
                cpuct: 0.55,
                fpu_reduction: 0.0,
                score_utility: 0.3,
                batch: 1,
                lcb: true,
                lcb_z: 2.5,
                lcb_min_frac: 0.25,
                ..SearchTuning::default()
            }
        );
        assert!(warns.is_empty(), "{warns:?}");
        // `on|off|1|0`, case-insensitive; whitespace is tolerated.
        let (t, warns) = SearchTuning::parse(map(&[("GONTRAIN_LCB", " OFF "), ("GONTRAIN_BATCH", " 16 ")]));
        assert!(!t.lcb);
        assert_eq!(t.batch, 16);
        assert!(warns.is_empty(), "{warns:?}");
    }

    #[test]
    fn invalid_values_warn_and_keep_the_defaults() {
        let (t, warns) = SearchTuning::parse(map(&[
            ("GONTRAIN_CPUCT", "0"),          // not > 0
            ("GONTRAIN_FPU", "-0.1"),          // not >= 0
            ("GONTRAIN_SCORE_UTILITY", "x"),   // not a number
            ("GONTRAIN_BATCH", "0"),           // not >= 1
            ("GONTRAIN_LCB", "maybe"),         // not on|off
            ("GONTRAIN_LCB_Z", ""),             // empty is invalid
            ("GONTRAIN_LCB_MIN_FRAC", "inf"),  // not finite
        ]));
        assert_eq!(t, SearchTuning::default());
        assert_eq!(warns.len(), 7, "{warns:?}");
        for (w, name) in warns.iter().zip([
            "GONTRAIN_CPUCT",
            "GONTRAIN_FPU",
            "GONTRAIN_SCORE_UTILITY",
            "GONTRAIN_BATCH",
            "GONTRAIN_LCB",
            "GONTRAIN_LCB_Z",
            "GONTRAIN_LCB_MIN_FRAC",
        ]) {
            assert!(w.contains(name), "{w}");
        }
    }

    #[test]
    fn unset_environment_leaves_the_defaults() {
        let (t, warns) = SearchTuning::parse(|_| None);
        assert!(warns.is_empty(), "{warns:?}");
        // The default tuning is exactly today's search: applying it to the opts
        // (what SearchOpts::from_env does with an empty environment) changes
        // nothing.
        let d = SearchOpts::default();
        assert_eq!(t.cpuct, d.cpuct);
        assert_eq!(t.fpu_reduction, d.fpu_reduction);
        assert_eq!(t.score_utility, d.score_utility);
        assert_eq!(t.batch, d.batch);
        assert!(!t.lcb);
        assert_eq!(t.lcb_z, d.lcb_z);
        assert_eq!(t.lcb_min_frac, d.lcb_min_frac);
    }
}

#[cfg(test)]
mod lcb_tests {
    use super::*;
    use crate::eval::UniformEvaluator;

    /// A child whose every backup carried the same utility `mean_util`
    /// (child view): zero variance, so the LCB is `1 - mean_util` minus only
    /// the small `sqrt(1e-4 / visits)` penalty.
    fn stat(mv: u16, visits: u32, mean_util: f32) -> MoveStat {
        let v = visits as f32;
        MoveStat {
            mv,
            visits,
            winrate: 1.0 - mean_util,
            score_lead: 0.0,
            prior: 0.1,
            base_prior: 0.1,
            util_sum: mean_util * v,
            util_sq_sum: mean_util * mean_util * v,
            pv: Vec::new(),
        }
    }

    fn on() -> SearchOpts {
        SearchOpts { lcb: true, ..SearchOpts::default() }
    }

    #[test]
    fn lcb_prefers_a_higher_mean_over_more_visits() {
        // The most-visited child is clearly worse (mean 0.50 vs 0.65); with LCB
        // on, the slightly-less-visited child with the better mean wins.
        let moves = vec![stat(12, 90, 0.35), stat(5, 100, 0.50)];
        assert_eq!(lcb_move(&moves, &on()), Some(12));
        assert_eq!(select_final_move(&moves, 0.0, &on(), &mut Rng::new(1)), 12);
        // LCB off: exactly today's pick, the visit argmax.
        let off = SearchOpts::default();
        assert_eq!(select_final_move(&moves, 0.0, &off, &mut Rng::new(1)), 5);
        assert_eq!(select_move(&moves, 0.0, &mut Rng::new(1)), 5);
        // Sampled plies (temperature > 0) never use LCB.
        assert_eq!(
            select_final_move(&moves, 1.0, &on(), &mut Rng::new(1)),
            select_move(&moves, 1.0, &mut Rng::new(1))
        );
    }

    #[test]
    fn lcb_ignores_children_under_the_visit_floor() {
        // A child with a great mean but only 3 visits stays under the floor
        // (max(2, 0.1 * 100) = 10) and cannot win.
        let moves = vec![stat(12, 90, 0.35), stat(5, 100, 0.50), stat(0, 3, 0.05)];
        assert_eq!(lcb_move(&moves, &on()), Some(12));
        // No child reaches the floor of 2 visits: fall back to the visit argmax.
        let tiny = vec![stat(0, 1, 0.05), stat(1, 0, 0.50)];
        assert_eq!(lcb_move(&tiny, &on()), None);
        assert_eq!(select_final_move(&tiny, 0.0, &on(), &mut Rng::new(1)), 0);
        // A higher min_frac tightens the floor: at 0.95 the 90-visit child is out.
        let strict = SearchOpts { lcb: true, lcb_min_frac: 0.95, ..SearchOpts::default() };
        assert_eq!(lcb_move(&moves, &strict), Some(5));
    }

    #[test]
    fn lcb_on_a_real_search_picks_a_legal_root_child() {
        // Wiring check: util_sq_sum accumulated by backup gives every child of a
        // uniform search a constant-utility mean, so the highest LCB is the
        // most-visited child — the same pick as today's argmax.
        let b = Board::new(5, 7.5);
        let mut s = Searcher::new();
        let mut rng = Rng::new(2);
        let o = SearchOpts { visits: 100, lcb: true, ..SearchOpts::default() };
        let r = s.search(&b, &UniformEvaluator, &o, &mut rng).unwrap();
        let mv = lcb_move(&r.moves, &o).expect("visited children exist");
        let m = r.moves.iter().find(|m| m.mv == mv).unwrap();
        assert_eq!(m.visits, r.moves.iter().map(|m| m.visits).max().unwrap());
        assert!(b.is_legal(mv));
        // LCB off on the same search: the pick equals today's select_move.
        let mut rng2 = Rng::new(2);
        let argmax = select_move(&r.moves, 0.0, &mut rng2);
        let off = SearchOpts { visits: 100, ..SearchOpts::default() };
        assert_eq!(select_final_move(&r.moves, 0.0, &off, &mut rng2), argmax);
    }
}

#[cfg(test)]
mod kata_tests {
    use super::*;

    fn map<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k: &str| pairs.iter().find(|(name, _)| *name == k).map(|(_, v)| v.to_string())
    }

    #[test]
    fn new_knobs_parse_and_default_off() {
        let (t, warns) = SearchTuning::parse(|_| None);
        assert!(warns.is_empty());
        assert_eq!((t.cpuct_log, t.cpuct_base, t.fpu_parent_avg, t.fpu_root, t.symmetry, t.dyn_score),
            (0.0, CPUCT_BASE, false, None, false, 0.0));
        let d = SearchOpts::default();
        assert_eq!((d.cpuct_log, d.cpuct_base, d.fpu_parent_avg, d.fpu_root, d.symmetry, d.dyn_score),
            (0.0, CPUCT_BASE, false, None, false, 0.0));
        let (t, warns) = SearchTuning::parse(map(&[
            ("GONTRAIN_CPUCT_LOG", "0.45"),
            ("GONTRAIN_CPUCT_BASE", "1000"),
            ("GONTRAIN_FPU_PARENT_AVG", "ON"),
            ("GONTRAIN_FPU_ROOT", "0.1"),
            ("GONTRAIN_SYMMETRY", "1"),
            ("GONTRAIN_DYN_SCORE", "0.15"),
        ]));
        assert!(warns.is_empty(), "{warns:?}");
        assert_eq!((t.cpuct_log, t.cpuct_base, t.fpu_parent_avg, t.fpu_root, t.symmetry, t.dyn_score),
            (0.45, 1000.0, true, Some(0.1), true, 0.15));
        let (t, warns) = SearchTuning::parse(map(&[
            ("GONTRAIN_CPUCT_LOG", "-1"),
            ("GONTRAIN_CPUCT_BASE", "0"),
            ("GONTRAIN_FPU_PARENT_AVG", "yes"),
            ("GONTRAIN_FPU_ROOT", "-0.2"),
            ("GONTRAIN_SYMMETRY", "x"),
            ("GONTRAIN_DYN_SCORE", "nan"),
        ]));
        assert_eq!(t, SearchTuning::default());
        assert_eq!(warns.len(), 6, "{warns:?}");
        let line = SearchOpts::default().tuning_line();
        assert!(line.ends_with("cpuct_log=off fpu_base=nn fpu_root=same sym=off dyn_score=off"), "{line}");
    }

    #[test]
    fn cpuct_grows_with_log_of_parent_visits() {
        let o = SearchOpts::default();
        assert_eq!(o.cpuct_at(0), o.cpuct);
        assert_eq!(o.cpuct_at(100_000), o.cpuct, "off: constant");
        let o = SearchOpts { cpuct_log: 0.5, cpuct_base: 500.0, ..SearchOpts::default() };
        assert_eq!(o.cpuct_at(0), o.cpuct);
        let want = o.cpuct + 0.5 * (1500.0f32 / 500.0).ln();
        assert!((o.cpuct_at(1000) - want).abs() < 1e-6);
    }

    /// parent (nn_util 0.9, mean backed-up utility 0.3), child 1 visited with q = 0.5,
    /// child 2 unvisited. Equal priors; a tiny cpuct makes q decide.
    fn fpu_tree() -> Vec<Node> {
        let mut p = Node::child(PASS, 1.0);
        p.expanded = true;
        p.first = 1;
        p.nch = 2;
        p.nn_util = 0.9;
        p.visits = 11;
        p.util_sum = 0.3 * 11.0;
        let mut c0 = Node::child(0, 0.5);
        c0.visits = 10;
        c0.util_sum = 0.5 * 10.0;
        c0.expanded = true;
        let c1 = Node::child(1, 0.5);
        vec![p, c0, c1]
    }

    #[test]
    fn fpu_parent_average_and_root_reduction() {
        let nodes = fpu_tree();
        let base = SearchOpts { cpuct: 0.01, fpu_reduction: 0.0, ..SearchOpts::default() };
        // Off: FPU = nn_util 0.9 beats q 0.5, so the unvisited child.
        assert_eq!(select_score(&nodes, 0, &Sel::new(&base), false), Some(2));
        assert_eq!(select_score(&nodes, 0, &Sel::new(&base), true), Some(2));
        // Parent average 0.3 < 0.5: the visited child.
        let avg = SearchOpts { fpu_parent_avg: true, ..base.clone() };
        assert_eq!(select_score(&nodes, 0, &Sel::new(&avg), false), Some(1));
        // A parent with only its own evaluation falls back to nn_util.
        let mut one = fpu_tree();
        one[0].visits = 1;
        one[0].util_sum = 0.3;
        assert_eq!(select_score(&one, 0, &Sel::new(&avg), false), Some(2));
        // Root-only reduction: 0.9 - 0.8 * sqrt(0.5) < 0.5 at the root, unchanged below.
        let root = SearchOpts { fpu_root: Some(0.8), ..base.clone() };
        assert_eq!(select_score(&nodes, 0, &Sel::new(&root), true), Some(1));
        assert_eq!(select_score(&nodes, 0, &Sel::new(&root), false), Some(2));
    }

    #[test]
    fn dynamic_score_utility_is_consistent_across_plies() {
        let u = Util { su: 0.1, dyn_score: 0.2, root_score: 3.0 };
        for &(w, s) in &[(0.7f32, 5.0f32), (0.2, -8.0), (0.5, 3.0)] {
            for d in 0..4 {
                let here = u.at(w, s, d);
                let parent = u.at(1.0 - w, -s, d + 1);
                assert!((1.0 - here - parent).abs() < 1e-6, "w {w} s {s} d {d}");
            }
        }
        // At the root's own score the dynamic term vanishes (root view, and the
        // opponent's view one ply down).
        assert!((u.at(0.6, 3.0, 0) - utility(0.6, 3.0, 0.1)).abs() < 1e-7);
        assert!((u.at(0.6, -3.0, 1) - utility(0.6, -3.0, 0.1)).abs() < 1e-7);
        let off = Util { dyn_score: 0.0, ..u };
        assert_eq!(off.at(0.6, 9.0, 1), utility(0.6, 9.0, 0.1));
    }

    /// Constant heads with a fixed score.
    struct Scored(f32);
    impl Evaluator for Scored {
        fn evaluate(&self, n: usize, _p: &[f32], g: &[f32]) -> Result<Vec<HeadOut>, String> {
            let n2 = n * n;
            Ok((0..g.len() / GLOBALS)
                .map(|_| HeadOut { policy_logits: vec![0.0; n2 + 1], win: 0.5, score: self.0, ownership: vec![0.0; n2] })
                .collect())
        }
        fn name(&self) -> &str {
            "scored"
        }
    }

    #[test]
    fn root_score_comes_from_the_root_eval_then_the_reused_tree() {
        let mut b = Board::new(5, 7.5);
        let mut s = Searcher::new();
        let mut rng = Rng::new(3);
        let o = SearchOpts { visits: 60, dyn_score: 0.3, ..SearchOpts::default() };
        let r = s.search(&b, &Scored(2.5), &o, &mut rng).unwrap();
        assert_eq!(s.root_score, 2.5, "fresh root: its network score");
        let mv = select_move(&r.moves, 0.0, &mut rng);
        b.play(mv).unwrap();
        s.advance(mv);
        s.begin(&b, &o, &mut rng);
        let root = &s.nodes[s.root as usize];
        assert_eq!(s.root_score, root.score_sum / root.visits as f32, "reused tree: its mean");
        // Fixed during the search even though backups change the mean.
        let fixed = s.root_score;
        let r2 = s.search(&b, &Scored(2.5), &o, &mut rng).unwrap();
        assert!(r2.root_visits > 60);
        assert_eq!(s.root_score, fixed);
    }

    /// Equivariant fake net: each point's logit depends only on its own planes and
    /// the stone counts of its 4 neighbours; win/score/ownership are invariant or
    /// per point. Evaluating under any symmetry and mapping back changes nothing.
    struct Equi;
    impl Evaluator for Equi {
        fn evaluate(&self, n: usize, planes: &[f32], g: &[f32]) -> Result<Vec<HeadOut>, String> {
            let n2 = n * n;
            let per = PLANES * n2;
            Ok((0..g.len() / GLOBALS)
                .map(|i| {
                    let x = &planes[i * per..(i + 1) * per];
                    let mut l = vec![-1.0; n2 + 1];
                    let mut own = vec![0.0; n2];
                    let mut diff = 0i32;
                    for p in 0..n2 {
                        let mut v = 0.0;
                        for pl in 1..PLANES {
                            v += x[pl * n2 + p] * (pl as f32 * 0.37);
                        }
                        let (r, c) = (p / n, p % n);
                        let mut nb = 0i32;
                        let nbrs = [(r.wrapping_sub(1), c), (r + 1, c), (r, c.wrapping_sub(1)), (r, c + 1)];
                        for (rr, cc) in nbrs {
                            if rr < n && cc < n {
                                nb += x[n2 + rr * n + cc] as i32 * 2 + x[2 * n2 + rr * n + cc] as i32;
                            }
                        }
                        l[p] = v + 0.25 * nb as f32;
                        own[p] = x[n2 + p] - x[2 * n2 + p];
                        diff += own[p] as i32;
                    }
                    HeadOut { policy_logits: l, win: 0.5 + 0.03 * diff as f32, score: diff as f32, ownership: own }
                })
                .collect())
        }
        fn name(&self) -> &str {
            "equi"
        }
    }

    fn lopsided() -> Board {
        let mut b = Board::new(7, 7.5);
        for p in [9u16, 33, 16, 36, 25, 12] {
            b.play(p).unwrap();
        }
        b
    }

    #[test]
    fn symmetry_is_invisible_to_an_equivariant_net() {
        let b = lopsided();
        // Single-threaded: the multi-threaded search's interleaving is not reproducible.
        {
            let off = SearchOpts { visits: 200, ..SearchOpts::default() };
            let on = SearchOpts { symmetry: true, ..off.clone() };
            let r0 = Searcher::new().search(&b, &Equi, &off, &mut Rng::new(9)).unwrap();
            let r1 = Searcher::new().search(&b, &Equi, &on, &mut Rng::new(9)).unwrap();
            assert_eq!(r0.moves.len(), r1.moves.len());
            for (a, c) in r0.moves.iter().zip(&r1.moves) {
                assert_eq!((a.mv, a.visits), (c.mv, c.visits));
                assert_eq!(a.prior.to_bits(), c.prior.to_bits());
                assert_eq!(a.util_sum.to_bits(), c.util_sum.to_bits());
            }
            assert_eq!(r0.winrate, r1.winrate);
            assert_eq!(r0.ownership, r1.ownership);
            assert_eq!(r0.nodes, r1.nodes);
        }
    }

    /// Logit peak on point 0 regardless of the input: not equivariant.
    struct Corner;
    impl Evaluator for Corner {
        fn evaluate(&self, n: usize, _p: &[f32], g: &[f32]) -> Result<Vec<HeadOut>, String> {
            let n2 = n * n;
            Ok((0..g.len() / GLOBALS)
                .map(|_| {
                    let mut l = vec![0.0; n2 + 1];
                    l[0] = 5.0;
                    let mut own = vec![0.0; n2];
                    own[0] = 1.0;
                    HeadOut { policy_logits: l, win: 0.5, score: 0.0, ownership: own }
                })
                .collect())
        }
        fn name(&self) -> &str {
            "corner"
        }
    }

    #[test]
    fn symmetry_is_applied_and_reproducible() {
        let b = Board::new(7, 7.5);
        let on = SearchOpts { visits: 150, symmetry: true, ..SearchOpts::default() };
        let mut s = Searcher::new();
        let r = s.search(&b, &Corner, &on, &mut Rng::new(4)).unwrap();
        // Which corner gets the peak prior varies from node to node.
        let corners = [0u16, 6, 42, 48];
        let mut peaks = std::collections::BTreeSet::new();
        for n in s.nodes.iter().filter(|n| n.expanded && !n.terminal && n.nch > 0) {
            let best = n.kids().max_by(|&a, &c| s.nodes[a as usize].prior.total_cmp(&s.nodes[c as usize].prior)).unwrap();
            // (When the mapped corner is occupied every logit ties; skip those.)
            if s.nodes[best as usize].prior > 0.5 {
                peaks.insert(s.nodes[best as usize].mv);
            }
        }
        assert!(peaks.len() > 1, "peaks {peaks:?}");
        assert!(peaks.iter().all(|m| corners.contains(m)), "peaks {peaks:?}");
        // Ownership is mapped back too: only corners own anything.
        for (p, &o) in r.ownership.iter().enumerate() {
            assert!(o == 0.0 || corners.contains(&(p as u16)), "point {p} owns {o}");
        }
        // Same seed, same search.
        let r2 = Searcher::new().search(&b, &Corner, &on, &mut Rng::new(4)).unwrap();
        assert_eq!(
            r.moves.iter().map(|m| (m.mv, m.visits)).collect::<Vec<_>>(),
            r2.moves.iter().map(|m| (m.mv, m.visits)).collect::<Vec<_>>()
        );
        // Off: the peak is always point 0.
        let off = SearchOpts { symmetry: false, ..on.clone() };
        let mut s = Searcher::new();
        s.search(&b, &Corner, &off, &mut Rng::new(4)).unwrap();
        for n in s.nodes.iter().filter(|n| n.expanded && !n.terminal && n.nch > 0) {
            if let Some(c0) = n.kids().find(|&c| s.nodes[c as usize].mv == 0) {
                let p0 = s.nodes[c0 as usize].prior;
                assert!(n.kids().all(|c| s.nodes[c as usize].prior <= p0));
            }
        }
    }
}
