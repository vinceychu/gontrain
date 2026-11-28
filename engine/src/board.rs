//! Go board, N ≤ 19.
//!
//! Groups are circular linked lists with incremental liberty counts (recount on
//! merge and after captures). Suicide is illegal. Simple ko is the single-stone
//! immediate recapture; positional superko forbids any repeat of a previous
//! stone configuration (Zobrist, stones only). Copy-make is used by callers
//! that need undo; [`Board`] itself only plays forward.

use crate::MAX_BOARD;

pub const EMPTY: u8 = 0;
pub const BLACK: u8 = 1;
pub const WHITE: u8 = 2;

/// Internal pass sentinel. Not a point index (max point is 360).
pub const PASS: u16 = 0xFFFE;
const NONE: u16 = 0xFFFF;
const MAXP: usize = MAX_BOARD * MAX_BOARD;

const fn mix(mut rng: u64) -> u64 {
    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
    rng
}

const fn build_zobrist() -> [[u64; 2]; MAXP] {
    let mut t = [[0u64; 2]; MAXP];
    let mut rng = 0xC0FFEE_u64;
    let mut i = 0;
    while i < MAXP {
        rng = mix(rng);
        t[i][0] = rng;
        rng = mix(rng);
        t[i][1] = rng;
        i += 1;
    }
    t
}

static ZOBRIST: [[u64; 2]; MAXP] = build_zobrist();

#[inline]
fn zob(point: usize, color: u8) -> u64 {
    ZOBRIST[point][(color - 1) as usize]
}

#[inline]
pub fn opposite(color: u8) -> u8 {
    3 - color
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Illegal {
    Occupied,
    Ko,
    Superko,
    Suicide,
    OutOfBounds,
    GameOver,
}

impl Illegal {
    pub fn reason(self) -> &'static str {
        match self {
            Illegal::Occupied => "occupied",
            Illegal::Ko => "ko",
            Illegal::Superko => "superko",
            Illegal::Suicide => "suicide",
            Illegal::OutOfBounds => "offboard",
            Illegal::GameOver => "gameover",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Board {
    n: u8,
    to_move: u8,
    komi: f32,
    passes: u8,
    moves: u16,
    ko: u16,
    hash: u64,
    stones: [u8; MAXP],
    head: [u16; MAXP],
    next: [u16; MAXP],
    gsize: [u16; MAXP],
    glibs: [u16; MAXP],
    history: Vec<u64>,
    /// Most recent move first. [`PASS`], a point, or [`NONE`].
    recent: [u16; 8],
}

impl Board {
    pub fn new(n: usize, komi: f32) -> Self {
        assert!((2..=MAX_BOARD).contains(&n), "board size");
        let mut b = Self {
            n: n as u8,
            to_move: BLACK,
            komi,
            passes: 0,
            moves: 0,
            ko: NONE,
            hash: 0,
            stones: [EMPTY; MAXP],
            head: [NONE; MAXP],
            next: [NONE; MAXP],
            gsize: [0; MAXP],
            glibs: [0; MAXP],
            history: Vec::with_capacity(3 * n * n + 1),
            recent: [NONE; 8],
        };
        b.history.push(0);
        b
    }

    pub fn n(&self) -> usize {
        self.n as usize
    }

    /// `*self = other.clone()` without a fresh history allocation (copy-make in the search).
    pub fn copy_from(&mut self, other: &Board) {
        self.n = other.n;
        self.to_move = other.to_move;
        self.komi = other.komi;
        self.passes = other.passes;
        self.moves = other.moves;
        self.ko = other.ko;
        self.hash = other.hash;
        self.stones = other.stones;
        self.head = other.head;
        self.next = other.next;
        self.gsize = other.gsize;
        self.glibs = other.glibs;
        self.history.clear();
        self.history.extend_from_slice(&other.history);
        self.recent = other.recent;
    }

    pub fn n2(&self) -> usize {
        let n = self.n();
        n * n
    }

    pub fn to_move(&self) -> u8 {
        self.to_move
    }

    pub fn set_to_move(&mut self, color: u8) {
        self.to_move = color;
    }

    pub fn komi(&self) -> f32 {
        self.komi
    }

    pub fn set_komi(&mut self, komi: f32) {
        self.komi = komi;
    }

    pub fn moves_played(&self) -> u16 {
        self.moves
    }

    pub fn consecutive_passes(&self) -> u8 {
        self.passes
    }

    pub fn hash(&self) -> u64 {
        self.hash
    }

    /// Identity of the rules state, including side to move and superko history.
    /// Stone [`Self::hash`] alone collides on a pass.
    pub fn position_key(&self) -> u64 {
        let mut h = self
            .hash
            ^ ((self.to_move as u64) << 56)
            ^ ((self.moves as u64) << 40)
            ^ ((self.ko as u64) << 24)
            ^ ((self.passes as u64) << 16)
            ^ (self.history.len() as u64).wrapping_mul(0x1000_0000_01B3);
        for (i, x) in self.history.iter().enumerate() {
            h ^= x
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left((i as u32) & 63);
        }
        h
    }

    pub fn stone(&self, p: usize) -> u8 {
        self.stones[p]
    }

    pub fn stones(&self) -> &[u8] {
        &self.stones[..self.n2()]
    }

    pub fn ko_point(&self) -> Option<usize> {
        if self.ko == NONE {
            None
        } else {
            Some(self.ko as usize)
        }
    }

    /// Move k plies ago (k = 1 is the last move). `None` if it does not exist.
    pub fn move_ago(&self, k: usize) -> Option<u16> {
        if k == 0 || k > 8 {
            return None;
        }
        let m = self.recent[k - 1];
        if m == NONE {
            None
        } else {
            Some(m)
        }
    }

    pub fn game_over(&self) -> bool {
        self.passes >= 2 || self.moves as usize >= 3 * self.n2()
    }

    pub fn liberty_count(&self, p: usize) -> u16 {
        if self.stones[p] == EMPTY {
            0
        } else {
            self.glibs[self.head[p] as usize]
        }
    }

    pub fn group_size(&self, p: usize) -> u16 {
        if self.stones[p] == EMPTY {
            0
        } else {
            self.gsize[self.head[p] as usize]
        }
    }

    fn nbs(&self, p: usize, out: &mut [usize; 4]) -> usize {
        let n = self.n();
        let r = p / n;
        let c = p % n;
        let mut k = 0;
        if r > 0 {
            out[k] = p - n;
            k += 1;
        }
        if r + 1 < n {
            out[k] = p + n;
            k += 1;
        }
        if c > 0 {
            out[k] = p - 1;
            k += 1;
        }
        if c + 1 < n {
            out[k] = p + 1;
            k += 1;
        }
        k
    }

    fn diags(&self, p: usize, out: &mut [usize; 4]) -> usize {
        let n = self.n();
        let r = p / n;
        let c = p % n;
        let mut k = 0;
        for (dr, dc) in [(-1isize, -1isize), (-1, 1), (1, -1), (1, 1)] {
            let rr = r as isize + dr;
            let cc = c as isize + dc;
            if rr >= 0 && cc >= 0 && (rr as usize) < n && (cc as usize) < n {
                out[k] = rr as usize * n + cc as usize;
                k += 1;
            }
        }
        k
    }

    /// Single-point true eye of `color`: orthogonal neighbours are all that
    /// colour, and diagonals are controlled tightly enough that filling the
    /// point can never be a capture. Self-play prunes these.
    pub fn is_true_eye(&self, p: usize, color: u8) -> bool {
        if p >= self.n2() || self.stones[p] != EMPTY {
            return false;
        }
        let mut nb = [0usize; 4];
        let kn = self.nbs(p, &mut nb);
        if kn == 0 {
            return false;
        }
        for i in 0..kn {
            if self.stones[nb[i]] != color {
                return false;
            }
        }
        let opp = opposite(color);
        let mut dg = [0usize; 4];
        let kd = self.diags(p, &mut dg);
        let mut enemy = 0;
        for i in 0..kd {
            if self.stones[dg[i]] == opp {
                enemy += 1;
            }
        }
        if kd < 4 {
            // Edge or corner: every on-board diagonal must be our stone.
            for i in 0..kd {
                if self.stones[dg[i]] != color {
                    return false;
                }
            }
            true
        } else {
            enemy < 2
        }
    }

    fn is_suicide_at(&self, p: usize) -> bool {
        let col = self.to_move;
        let mut has_lib = false;
        let mut friends = [0usize; 4];
        let mut nf = 0;
        let mut nb = [0usize; 4];
        let kn = self.nbs(p, &mut nb);
        for i in 0..kn {
            let q = nb[i];
            match self.stones[q] {
                EMPTY => has_lib = true,
                c if c == col => {
                    let h = self.head[q] as usize;
                    if !friends[..nf].contains(&h) {
                        friends[nf] = h;
                        nf += 1;
                    }
                }
                _ => {
                    let h = self.head[q] as usize;
                    if self.glibs[h] == 1 {
                        has_lib = true;
                    }
                }
            }
        }
        if has_lib {
            return false;
        }
        for i in 0..nf {
            if self.glibs[friends[i]] > 1 {
                return false;
            }
        }
        true
    }

    /// Stone hash after playing at `p`, without mutating. Matches [`Self::apply`].
    fn hash_after(&self, p: usize) -> u64 {
        let col = self.to_move;
        let mut h = self.hash ^ zob(p, col);
        let mut seen = [NONE; 4];
        let mut ns = 0;
        let mut nb = [0usize; 4];
        let kn = self.nbs(p, &mut nb);
        for i in 0..kn {
            if self.stones[nb[i]] != opposite(col) {
                continue;
            }
            let hd = self.head[nb[i]];
            if seen[..ns].contains(&hd) {
                continue;
            }
            seen[ns] = hd;
            ns += 1;
            if self.glibs[hd as usize] != 1 {
                continue;
            }
            let mut s = hd as usize;
            loop {
                h ^= zob(s, self.stones[s]);
                s = self.next[s] as usize;
                if s == hd as usize {
                    break;
                }
            }
        }
        h
    }

    fn history_contains(&self, h: u64) -> bool {
        self.history.contains(&h)
    }

    /// Why `p` is illegal for the side to move, or `None` if it is legal.
    pub fn illegal_point(&self, p: usize) -> Option<Illegal> {
        if p >= self.n2() {
            return Some(Illegal::OutOfBounds);
        }
        if self.stones[p] != EMPTY {
            return Some(Illegal::Occupied);
        }
        if self.ko == p as u16 {
            return Some(Illegal::Ko);
        }
        if self.is_suicide_at(p) {
            return Some(Illegal::Suicide);
        }
        if self.history_contains(self.hash_after(p)) {
            return Some(Illegal::Superko);
        }
        None
    }

    pub fn is_legal(&self, mv: u16) -> bool {
        self.illegal(mv).is_none()
    }

    pub fn illegal(&self, mv: u16) -> Option<Illegal> {
        if self.game_over() {
            return Some(Illegal::GameOver);
        }
        if mv == PASS {
            return None;
        }
        if mv == NONE || mv as usize >= self.n2() {
            return Some(Illegal::OutOfBounds);
        }
        self.illegal_point(mv as usize)
    }

    pub fn play(&mut self, mv: u16) -> Result<(), Illegal> {
        if let Some(e) = self.illegal(mv) {
            return Err(e);
        }
        if mv == PASS {
            self.do_pass();
        } else {
            self.apply(mv as usize);
        }
        Ok(())
    }

    fn push_recent(&mut self, mv: u16) {
        for i in (1..8).rev() {
            self.recent[i] = self.recent[i - 1];
        }
        self.recent[0] = mv;
    }

    fn do_pass(&mut self) {
        self.to_move = opposite(self.to_move);
        self.ko = NONE;
        self.passes = self.passes.saturating_add(1);
        self.moves = self.moves.saturating_add(1);
        self.push_recent(PASS);
    }

    fn recount(&mut self, mut hd: usize) {
        if hd >= MAXP || self.stones[hd] == EMPTY {
            return;
        }
        hd = self.head[hd] as usize;
        let mut bits = [0u64; 6];
        let mut libs = 0u16;
        let start = hd;
        let mut s = hd;
        loop {
            let mut nb = [0usize; 4];
            let kn = self.nbs(s, &mut nb);
            for i in 0..kn {
                let q = nb[i];
                if self.stones[q] == EMPTY {
                    let w = q >> 6;
                    let m = 1u64 << (q & 63);
                    if bits[w] & m == 0 {
                        bits[w] |= m;
                        libs += 1;
                    }
                }
            }
            s = self.next[s] as usize;
            if s == start {
                break;
            }
        }
        self.glibs[hd] = libs;
    }

    fn apply(&mut self, p: usize) {
        let col = self.to_move;
        let opp = opposite(col);
        self.stones[p] = col;
        self.head[p] = p as u16;
        self.next[p] = p as u16;
        self.gsize[p] = 1;
        self.glibs[p] = 0;
        self.hash ^= zob(p, col);

        let mut enemies = [0usize; 4];
        let mut ne = 0;
        let mut friends = [0usize; 4];
        let mut nf = 0;
        let mut nb = [0usize; 4];
        let kn = self.nbs(p, &mut nb);
        for i in 0..kn {
            let q = nb[i];
            if self.stones[q] == opp {
                let h = self.head[q] as usize;
                if !enemies[..ne].contains(&h) {
                    enemies[ne] = h;
                    ne += 1;
                }
            } else if self.stones[q] == col && q != p {
                let h = self.head[q] as usize;
                if !friends[..nf].contains(&h) {
                    friends[nf] = h;
                    nf += 1;
                }
            }
        }

        let mut captured = [0u16; MAXP];
        let mut nc = 0;
        for i in 0..ne {
            let hd = enemies[i];
            if self.stones[hd] == EMPTY {
                continue;
            }
            if self.glibs[hd] == 1 {
                let mut s = hd;
                loop {
                    let nxt = self.next[s] as usize;
                    self.hash ^= zob(s, self.stones[s]);
                    self.stones[s] = EMPTY;
                    self.head[s] = NONE;
                    self.next[s] = NONE;
                    captured[nc] = s as u16;
                    nc += 1;
                    s = nxt;
                    if s == hd {
                        break;
                    }
                }
                self.gsize[hd] = 0;
                self.glibs[hd] = 0;
            } else {
                self.glibs[hd] -= 1;
            }
        }

        // Merge friendly groups into the new stone's circular list.
        for i in 0..nf {
            let h = friends[i];
            if self.stones[h] == EMPTY {
                continue;
            }
            let n1 = self.next[p];
            self.next[p] = self.next[h];
            self.next[h] = n1;
        }
        let mut size = 0u16;
        let mut s = p;
        loop {
            self.head[s] = p as u16;
            size += 1;
            s = self.next[s] as usize;
            if s == p {
                break;
            }
        }
        self.gsize[p] = size;

        self.recount(p);
        // Every group touching a captured stone needs a recount. A big dead group on 19x19 can
        // touch more than 16 groups, so this must not be a small fixed array (review finding).
        let mut affected = [NONE; MAXP];
        let mut na = 0;
        for i in 0..nc {
            let mut nbu = [0usize; 4];
            let ku = self.nbs(captured[i] as usize, &mut nbu);
            for j in 0..ku {
                if self.stones[nbu[j]] != EMPTY {
                    let h = self.head[nbu[j]];
                    if na < affected.len() && !affected[..na].contains(&h) {
                        affected[na] = h;
                        na += 1;
                    }
                }
            }
        }
        for i in 0..na {
            self.recount(affected[i] as usize);
        }

        let our = self.head[p] as usize;
        // Simple ko only when a single stone captures exactly one stone and is
        // left with one liberty. A larger group in the same shape is a snapback:
        // the recapture takes many stones and is a new position.
        if nc == 1 && self.gsize[our] == 1 && self.glibs[our] == 1 {
            self.ko = captured[0];
        } else {
            self.ko = NONE;
        }
        self.history.push(self.hash);
        self.to_move = opp;
        self.passes = 0;
        self.moves = self.moves.saturating_add(1);
        self.push_recent(p as u16);
    }

    /// Build a position from rows of `.` / `X` / `O` (top row first).
    /// History contains only the resulting stone hash.
    pub fn from_grid(rows: &[&str], to_move: u8, komi: f32) -> Self {
        let n = rows.len();
        assert!(rows.iter().all(|r| r.len() == n), "square grid");
        let mut b = Self::new(n, komi);
        b.to_move = to_move;
        b.history.clear();
        for (r, row) in rows.iter().enumerate() {
            for (c, ch) in row.chars().enumerate() {
                let col = match ch {
                    '.' => EMPTY,
                    'X' | 'x' | 'B' | '#' => BLACK,
                    'O' | 'o' | 'W' => WHITE,
                    _ => panic!("bad cell {ch}"),
                };
                b.stones[r * n + c] = col;
            }
        }
        b.rebuild_groups();
        b.history.push(b.hash);
        b
    }

    fn rebuild_groups(&mut self) {
        let n2 = self.n2();
        self.head = [NONE; MAXP];
        self.next = [NONE; MAXP];
        self.gsize = [0; MAXP];
        self.glibs = [0; MAXP];
        self.hash = 0;
        let mut seen = [false; MAXP];
        for p in 0..n2 {
            if self.stones[p] == EMPTY || seen[p] {
                continue;
            }
            let col = self.stones[p];
            // A point can be pushed once per neighbour before it is marked seen: 4*MAXP bound.
            let mut stack = vec![0usize; 4 * MAXP + 1];
            stack[0] = p;
            let mut sp = 1;
            let mut stones = [0usize; MAXP];
            let mut ns = 0;
            while sp > 0 {
                sp -= 1;
                let x = stack[sp];
                if seen[x] || self.stones[x] != col {
                    continue;
                }
                seen[x] = true;
                stones[ns] = x;
                ns += 1;
                let mut nb = [0usize; 4];
                let kn = self.nbs(x, &mut nb);
                for i in 0..kn {
                    if !seen[nb[i]] && self.stones[nb[i]] == col {
                        stack[sp] = nb[i];
                        sp += 1;
                    }
                }
            }
            let head = stones[0];
            for i in 0..ns {
                self.head[stones[i]] = head as u16;
                self.next[stones[i]] = stones[(i + 1) % ns] as u16;
                self.hash ^= zob(stones[i], col);
            }
            self.gsize[head] = ns as u16;
            self.recount(head);
        }
    }

    /// Place standard fixed-handicap black stones and give White the move.
    /// Returns the point indices, in placement order.
    pub fn place_fixed_handicap(&mut self, count: usize) -> Result<Vec<u16>, String> {
        if !(2..=9).contains(&count) {
            return Err("handicap must be 2..=9".into());
        }
        if self.moves != 0 || self.stones[..self.n2()].iter().any(|&s| s != EMPTY) {
            return Err("board not empty".into());
        }
        let pts = handicap_points(self.n(), count);
        let mut seen = vec![false; self.n2()];
        for &p in &pts {
            let i = p as usize;
            if i >= self.n2() || seen[i] {
                return Err("handicap does not fit this board size".into());
            }
            seen[i] = true;
        }
        for &p in &pts {
            self.stones[p as usize] = BLACK;
        }
        self.rebuild_groups();
        self.history.clear();
        self.history.push(self.hash);
        self.to_move = WHITE;
        self.ko = NONE;
        self.passes = 0;
        self.recent = [NONE; 8];
        Ok(pts)
    }

    pub fn place_free_handicap(&mut self, pts: &[u16]) -> Result<(), String> {
        if pts.is_empty() {
            return Err("no stones".into());
        }
        if self.moves != 0 || self.stones[..self.n2()].iter().any(|&s| s != EMPTY) {
            return Err("board not empty".into());
        }
        let mut seen = vec![false; self.n2()];
        for &p in pts {
            let i = p as usize;
            if i >= self.n2() {
                return Err("offboard".into());
            }
            if seen[i] {
                return Err("duplicate".into());
            }
            seen[i] = true;
        }
        for &p in pts {
            self.stones[p as usize] = BLACK;
        }
        self.rebuild_groups();
        self.history.clear();
        self.history.push(self.hash);
        self.to_move = WHITE;
        Ok(())
    }

    pub fn score(&self) -> Score {
        let n2 = self.n2();
        let mut owner = vec![0i8; n2];
        let mut seen = vec![false; n2];
        let mut black_area = 0i32;
        let mut white_area = 0i32;
        for p in 0..n2 {
            match self.stones[p] {
                BLACK => {
                    owner[p] = 1;
                    black_area += 1;
                }
                WHITE => {
                    owner[p] = -1;
                    white_area += 1;
                }
                _ => {}
            }
        }
        let mut stack = Vec::with_capacity(n2);
        let mut region = Vec::with_capacity(n2);
        for p in 0..n2 {
            if self.stones[p] != EMPTY || seen[p] {
                continue;
            }
            stack.clear();
            region.clear();
            stack.push(p);
            seen[p] = true;
            let mut touch_b = false;
            let mut touch_w = false;
            while let Some(x) = stack.pop() {
                region.push(x);
                let mut nb = [0usize; 4];
                let kn = self.nbs(x, &mut nb);
                for i in 0..kn {
                    let q = nb[i];
                    match self.stones[q] {
                        EMPTY => {
                            if !seen[q] {
                                seen[q] = true;
                                stack.push(q);
                            }
                        }
                        BLACK => touch_b = true,
                        WHITE => touch_w = true,
                        _ => {}
                    }
                }
            }
            let own = if touch_b && !touch_w {
                black_area += region.len() as i32;
                1
            } else if touch_w && !touch_b {
                white_area += region.len() as i32;
                -1
            } else {
                0
            };
            for x in &region {
                owner[*x] = own;
            }
        }
        let margin = black_area as f32 - white_area as f32 - self.komi;
        Score {
            black_area,
            white_area,
            margin_black: margin,
            owner,
        }
    }

    /// Recompute groups from stones and compare with the incremental state.
    pub fn check_consistent(&self) -> Result<(), String> {
        let n2 = self.n2();
        let mut seen = vec![false; n2];
        let mut expect_hash = 0u64;
        for p in 0..n2 {
            if self.stones[p] == EMPTY || seen[p] {
                continue;
            }
            let col = self.stones[p];
            let mut stack = vec![p];
            let mut stones = Vec::new();
            seen[p] = true;
            while let Some(x) = stack.pop() {
                stones.push(x);
                expect_hash ^= zob(x, col);
                let mut nb = [0usize; 4];
                let kn = self.nbs(x, &mut nb);
                for i in 0..kn {
                    let q = nb[i];
                    if !seen[q] && self.stones[q] == col {
                        seen[q] = true;
                        stack.push(q);
                    }
                }
            }
            let mut libs = std::collections::BTreeSet::new();
            for &s in &stones {
                let mut nb = [0usize; 4];
                let kn = self.nbs(s, &mut nb);
                for i in 0..kn {
                    if self.stones[nb[i]] == EMPTY {
                        libs.insert(nb[i]);
                    }
                }
            }
            let hd = self.head[stones[0]] as usize;
            if self.stones[hd] == EMPTY {
                return Err(format!("empty head at {p}"));
            }
            if self.gsize[hd] as usize != stones.len() {
                return Err(format!(
                    "size at {hd}: stored {} walked {}",
                    self.gsize[hd],
                    stones.len()
                ));
            }
            if self.glibs[hd] as usize != libs.len() {
                return Err(format!(
                    "libs at {hd}: stored {} real {}",
                    self.glibs[hd],
                    libs.len()
                ));
            }
            if self.glibs[hd] == 0 {
                return Err(format!("zero-liberty group at {hd}"));
            }
            for &s in &stones {
                if self.head[s] as usize != hd {
                    return Err(format!("head mismatch at {s}"));
                }
            }
        }
        if expect_hash != self.hash {
            return Err(format!("hash {:x} != {:x}", self.hash, expect_hash));
        }
        Ok(())
    }

    pub fn show(&self) -> String {
        let n = self.n();
        let mut s = String::new();
        for r in 0..n {
            for c in 0..n {
                s.push(match self.stones[r * n + c] {
                    BLACK => 'X',
                    WHITE => 'O',
                    _ => '.',
                });
            }
            if r + 1 != n {
                s.push('\n');
            }
        }
        s
    }
}

#[derive(Clone, Debug)]
pub struct Score {
    pub black_area: i32,
    pub white_area: i32,
    /// Black area − white area − komi. Positive favours Black.
    pub margin_black: f32,
    /// +1 black, −1 white, 0 dame / seki empty / off.
    pub owner: Vec<i8>,
}

impl Score {
    pub fn margin_for(&self, color: u8) -> f32 {
        if color == BLACK {
            self.margin_black
        } else {
            -self.margin_black
        }
    }

    pub fn winner_char(&self) -> char {
        if self.margin_black > 0.0 {
            'B'
        } else if self.margin_black < 0.0 {
            'W'
        } else {
            '0'
        }
    }

    /// GTP `final_score` text: `B+1.5`, `W+7.5`, or `0`.
    pub fn gtp_text(&self) -> String {
        if self.margin_black > 0.0 {
            format!("B+{}", fmt_score(self.margin_black))
        } else if self.margin_black < 0.0 {
            format!("W+{}", fmt_score(-self.margin_black))
        } else {
            "0".to_string()
        }
    }
}

fn fmt_score(x: f32) -> String {
    let r = (x * 2.0).round() / 2.0;
    if (r - r.round()).abs() < 1e-4 {
        format!("{}", r.round() as i32)
    } else {
        format!("{r:.1}")
    }
}

/// Fixed handicap points, GTP-traditional order (D4, Q16, … on 19×19).
pub fn handicap_points(n: usize, count: usize) -> Vec<u16> {
    let o = if n <= 9 { 2 } else { 3 };
    let mid = n / 2;
    let d4 = (n - 1 - o) * n + o;
    let q16 = o * n + (n - 1 - o);
    let d16 = o * n + o;
    let q4 = (n - 1 - o) * n + (n - 1 - o);
    let center = mid * n + mid;
    let left = mid * n + o;
    let right = mid * n + (n - 1 - o);
    let bottom = (n - 1 - o) * n + mid;
    let top = o * n + mid;
    let all = [d4, q16, d16, q4, center, left, right, bottom, top];
    // Counts 6 and 7 skip or include the centre the traditional way:
    // 2..5 and 9 take a prefix; 6 is four corners + two sides; 7 adds centre;
    // 8 is four corners + four sides.
    let idx: &[usize] = match count {
        2 => &[0, 1],
        3 => &[0, 1, 2],
        4 => &[0, 1, 2, 3],
        5 => &[0, 1, 2, 3, 4],
        6 => &[0, 1, 2, 3, 5, 6],
        7 => &[0, 1, 2, 3, 5, 6, 4],
        8 => &[0, 1, 2, 3, 5, 6, 7, 8],
        _ => &[0, 1, 2, 3, 5, 6, 7, 8, 4],
    };
    idx.iter().take(count).map(|&i| all[i] as u16).collect()
}

/// Random legal playout from the current position. Returns the black margin.
pub fn playout_from(board: &mut Board, rng: &mut crate::rng::Rng) -> f32 {
    let n2 = board.n2();
    let mut guard = 0;
    while !board.game_over() {
        guard += 1;
        if guard > n2 * 4 + 8 {
            break;
        }
        if let Some(mv) = pick_random_legal(board, rng) {
            let _ = board.play(mv);
        } else {
            let _ = board.play(PASS);
        }
    }
    board.score().margin_black
}

fn pick_random_legal(board: &Board, rng: &mut crate::rng::Rng) -> Option<u16> {
    let n2 = board.n2();
    for _ in 0..24 {
        let p = rng.gen_index(n2);
        if board.illegal_point(p).is_none() {
            return Some(p as u16);
        }
    }
    // Reservoir of legal stone moves; pass only when nothing else is legal,
    // so benchmark games fill the board and then end on two passes.
    let mut chosen = NONE;
    let mut seen = 0usize;
    for p in 0..n2 {
        if board.illegal_point(p).is_none() {
            seen += 1;
            if rng.gen_index(seen) == 0 {
                chosen = p as u16;
            }
        }
    }
    if chosen == NONE {
        None
    } else {
        Some(chosen)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_ok(b: &Board) {
        b.check_consistent().unwrap_or_else(|e| {
            panic!("{e}\n{}", b.show());
        });
    }

    #[test]
    fn multi_stone_capture() {
        let mut b = Board::from_grid(
            &[".XXX.", "XOOO.", ".XXX.", ".....", "....."],
            BLACK,
            7.5,
        );
        assert_ok(&b);
        assert_eq!(b.liberty_count(1 * 5 + 1), 1);
        b.play(1 * 5 + 4).unwrap();
        assert_ok(&b);
        assert_eq!(b.stone(1 * 5 + 1), EMPTY);
        assert_eq!(b.stone(1 * 5 + 2), EMPTY);
        assert_eq!(b.stone(1 * 5 + 3), EMPTY);
        assert_eq!(b.stone(1 * 5 + 4), BLACK);
        assert!(b.stones().iter().filter(|&&s| s == WHITE).count() == 0);
    }

    #[test]
    fn multi_group_capture_self_atari() {
        let mut b = Board::from_grid(&["XOX", "X.X", "XOX"], BLACK, 7.5);
        assert_ok(&b);
        // Centre has no empty neighbour; without the two captures it is suicide.
        assert!(b.is_suicide_at(4) == false);
        b.play(4).unwrap();
        assert_ok(&b);
        assert_eq!(b.show(), "X.X\nXXX\nX.X");
    }

    #[test]
    fn suicide_rejected() {
        let mut b = Board::from_grid(&[".O.", "O.O", ".O."], BLACK, 7.5);
        assert_eq!(b.play(4), Err(Illegal::Suicide));
        assert_eq!(b.stone(4), EMPTY);
        assert_ok(&b);
    }

    #[test]
    fn occupied_rejected() {
        let mut b = Board::from_grid(&["X..", "...", "..."], BLACK, 7.5);
        assert_eq!(b.play(0), Err(Illegal::Occupied));
    }

    #[test]
    fn snapback_recaptures_the_group() {
        // The black group has exactly one liberty. Black captures the white
        // stone and remains in atari; white's recapture takes every black
        // stone. That is not simple ko (the group is larger than one stone)
        // and not a repeated position.
        let mut b = Board::from_grid(&["XXXX", "XO.X", "XXXX", "XXXX"], BLACK, 7.5);
        assert_ok(&b);
        b.play(6).unwrap();
        assert_ok(&b);
        assert!(b.ko_point().is_none(), "snapback must not set simple ko");
        assert_eq!(b.liberty_count(0), 1);
        b.play(5).unwrap();
        assert_ok(&b);
        assert_eq!(b.show(), "....\n.O..\n....\n....");
    }

    #[test]
    fn simple_ko_blocks_immediate_recapture() {
        let mut b = Board::from_grid(&[".XO.", "XO.O", ".XO.", "...."], BLACK, 7.5);
        assert_ok(&b);
        b.play(1 * 4 + 2).unwrap();
        assert_ok(&b);
        assert_eq!(b.ko_point(), Some(1 * 4 + 1));
        assert_eq!(b.play(1 * 4 + 1), Err(Illegal::Ko));
        // Tenuki, then the point is playable and is not a repeated position.
        b.play(3 * 4 + 3).unwrap();
        assert_ok(&b);
        assert!(b.ko_point().is_none());
        // Black plays elsewhere, white recaptures.
        b.play(3 * 4 + 0).unwrap();
        b.play(1 * 4 + 1).unwrap();
        assert_ok(&b);
        assert_eq!(b.stone(1 * 4 + 1), WHITE);
        assert_eq!(b.stone(1 * 4 + 2), EMPTY);
    }

    #[test]
    fn superko_three_position_cycle() {
        // Black, white, black returns to the start. The third move is not a
        // simple ko (no ko point is set) and is rejected only by positional superko.
        let mut b = Board::from_grid(
            &["XO.X.", "X.OOX", ".....", "..O..", ".X..X"],
            BLACK,
            7.5,
        );
        assert_ok(&b);
        let start = b.show();
        b.play(2).unwrap(); // (0,2)
        assert_ok(&b);
        assert!(b.ko_point().is_none());
        b.play(4).unwrap(); // (0,4)
        assert_ok(&b);
        assert!(b.ko_point().is_none());
        assert_ne!(b.show(), start);
        assert_eq!(b.illegal_point(3), Some(Illegal::Superko));
        assert_eq!(b.play(3), Err(Illegal::Superko));
        // The position is unchanged by the rejected move.
        assert_ne!(b.show(), start);
        assert_ok(&b);
    }

    #[test]
    fn tromp_taylor_territory_seki_dame() {
        // Solid black 2×2, komi 7.5 → white leads by 3.5. No dame.
        let b = Board::from_grid(&["XX", "XX"], BLACK, 7.5);
        let s = b.score();
        assert_eq!(s.black_area, 4);
        assert_eq!(s.white_area, 0);
        assert!((s.margin_black - (4.0 - 7.5)).abs() < 1e-5);
        assert_eq!(s.gtp_text(), "W+3.5");

        // Black eye: 8 stones + 1 territory.
        let b = Board::from_grid(&["XXX", "X.X", "XXX"], WHITE, 7.5);
        let s = b.score();
        assert_eq!(s.black_area, 9);
        assert_eq!(s.white_area, 0);
        assert_eq!(s.owner[4], 1);
        assert!((s.margin_black - 1.5).abs() < 1e-5);
        assert_eq!(s.gtp_text(), "B+1.5");

        // Seki: both groups share the single centre liberty. It is dame, not territory.
        let b = Board::from_grid(&["XXX", "X.O", "OOO"], BLACK, 7.5);
        let s = b.score();
        assert_eq!(s.black_area, 4);
        assert_eq!(s.white_area, 4);
        assert_eq!(s.owner[4], 0, "seki eye is dame");
        assert!((s.margin_black - (-7.5)).abs() < 1e-5);
        assert_eq!(s.owner[0], 1);
        assert_eq!(s.owner[8], -1);

        // Two-point dame between the colours, plus a separate black region and white region.
        // Bottom-left empty corner touches only black; top-right empty corner only white;
        // the central empty point touches both and is dame.
        let b = Board::from_grid(
            &["XX.OO", "XX.OO", ".....", "OO.XX", "OO.XX"],
            BLACK,
            0.0,
        );
        let s = b.score();
        // Stones: black 8, white 8. Regions must be classified by flood fill.
        // This position is symmetric, so areas match and margin is 0 with komi 0.
        assert_eq!(s.black_area, s.white_area);
        assert!(s.margin_black.abs() < 1e-5);
        // The very centre (2,2) touches both colours via the cross and is dame.
        assert_eq!(s.owner[2 * 5 + 2], 0);

        // A clean dame point that touches both, with no territory anywhere else.
        let b = Board::from_grid(&["XOX", "X.X", "OOO"], BLACK, 7.5);
        let s = b.score();
        assert_eq!(s.owner[1 * 3 + 1], 0);
        assert_eq!(s.black_area, 4); // four black stones, no territory
        assert_eq!(s.white_area, 4);
    }

    #[test]
    fn two_passes_and_move_cap_end_the_game() {
        let mut b = Board::new(5, 7.5);
        b.play(PASS).unwrap();
        assert!(!b.game_over());
        b.play(PASS).unwrap();
        assert!(b.game_over());
        assert_eq!(b.play(0), Err(Illegal::GameOver));

        // The move cap fires even when passes are not consecutive.
        let mut b = Board::new(2, 7.5);
        b.moves = (3 * b.n2() - 1) as u16;
        b.play(PASS).unwrap();
        assert!(b.game_over());
        assert_eq!(b.play(PASS), Err(Illegal::GameOver));
    }

    #[test]
    fn random_playouts_stay_consistent() {
        let mut rng = crate::rng::Rng::new(42);
        for &n in &[5usize, 9, 13, 19] {
            for _game in 0..20 {
                let mut b = Board::new(n, 7.5);
                let mut steps = 0;
                while !b.game_over() && steps < 3 * n * n {
                    let mv = pick_random_legal(&b, &mut rng).unwrap_or(PASS);
                    b.play(mv).unwrap();
                    assert_ok(&b);
                    steps += 1;
                }
                let _ = b.score();
            }
        }
    }

    #[test]
    fn handicap_white_to_move() {
        let mut b = Board::new(19, 7.5);
        let pts = b.place_fixed_handicap(9).unwrap();
        assert_eq!(pts.len(), 9);
        assert_eq!(b.to_move(), WHITE);
        assert_eq!(b.stone(pts[0] as usize), BLACK);
        // D4 and Q16 are the first two.
        assert_eq!(crate::coord::to_gtp(19, pts[0]), "D4");
        assert_eq!(crate::coord::to_gtp(19, pts[1]), "Q16");
        assert_ok(&b);

        let mut b = Board::new(9, 7.5);
        let pts = b.place_fixed_handicap(5).unwrap();
        let names: Vec<_> = pts.iter().map(|&p| crate::coord::to_gtp(9, p)).collect();
        assert_eq!(names, vec!["C3", "G7", "C7", "G3", "E5"]);
    }

    #[test]
    fn eye_detected_in_the_corner_box() {
        let b = Board::from_grid(&["XXX", "X.X", "XXX"], BLACK, 7.5);
        assert!(b.is_true_eye(4, BLACK));
        assert!(!b.is_true_eye(4, WHITE));
        // False eye: diagonal is enemy, but centre of 3×3 with all ortho black
        // and no enemy diagonal is a true eye. A corner false eye:
        let b = Board::from_grid(&["X.", "O."], BLACK, 7.5);
        // (0,1) ortho neighbours: (0,0)=X only (edge). Diagonal (1,0)=O enemy.
        assert!(!b.is_true_eye(1, BLACK));
    }
}
