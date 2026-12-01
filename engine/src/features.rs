//! Side-to-move feature planes (C = 12) and globals (G = 5), plus GTD1 bit packing.
//!
//! Plane layout is plane-major, then point `row * N + col`. Bits are packed
//! LSB-first in that same order.

use crate::board::{opposite, Board, EMPTY, PASS, WHITE};
use crate::{GLOBALS, PLANES};

#[derive(Clone, Debug)]
pub struct Features {
    pub n: usize,
    /// Length `PLANES * n * n`, values 0 or 1.
    pub planes: Vec<f32>,
    pub globals: [f32; GLOBALS],
}

pub fn encode(board: &Board) -> Features {
    let n = board.n();
    let mut planes = vec![0f32; PLANES * board.n2()];
    let mut globals = [0f32; GLOBALS];
    encode_into(board, &mut planes, &mut globals);
    Features { n, planes, globals }
}

/// Bitset over points (≤ 361 = 6 × 64 bits).
pub type PointMask = [u64; 6];

#[inline]
pub fn mask_has(m: &PointMask, p: usize) -> bool {
    m[p >> 6] & (1u64 << (p & 63)) != 0
}

/// [`encode`] into caller buffers (`planes.len() == PLANES * N²`, overwritten in full,
/// `globals.len() == GLOBALS`). Returns the legal empty points for the side to move
/// (the complement of plane 6 among empty points), so a search can expand the node
/// without a second legality scan.
pub fn encode_into(board: &Board, planes: &mut [f32], globals: &mut [f32]) -> PointMask {
    let n = board.n();
    let n2 = board.n2();
    debug_assert_eq!(planes.len(), PLANES * n2);
    planes.fill(0.0);
    let mut legal: PointMask = [0; 6];
    let own = board.to_move();
    let opp = opposite(own);
    planes[..n2].fill(1.0); // plane 0: on board
    for p in 0..n2 {
        let s = board.stone(p);
        if s == EMPTY {
            if board.illegal_point(p).is_some() {
                planes[6 * n2 + p] = 1.0;
            } else {
                legal[p >> 6] |= 1u64 << (p & 63);
            }
            continue;
        }
        if s == own {
            planes[n2 + p] = 1.0;
        } else if s == opp {
            planes[2 * n2 + p] = 1.0;
        }
        match board.liberty_count(p) {
            1 => planes[3 * n2 + p] = 1.0,
            2 => planes[4 * n2 + p] = 1.0,
            3 => planes[5 * n2 + p] = 1.0,
            _ => {}
        }
    }
    for k in 0..5 {
        if let Some(mv) = board.move_ago(k + 1) {
            if mv != PASS && (mv as usize) < n2 {
                planes[(7 + k) * n2 + mv as usize] = 1.0;
            }
        }
    }
    let komi_stm = if own == WHITE { board.komi() } else { -board.komi() };
    let g1 = match board.move_ago(1) {
        Some(mv) if mv == PASS => 1.0,
        _ => 0.0,
    };
    let g2 = match board.move_ago(2) {
        Some(mv) if mv == PASS => 1.0,
        _ => 0.0,
    };
    globals.copy_from_slice(&[komi_stm / 15.0, g1, g2, (n as f32 - 13.0) / 6.0, 1.0]);
    legal
}

/// Number of board symmetries (the dihedral group of the square).
pub const SYMMETRIES: usize = 8;

/// Where point `p` lands under symmetry `s` (0..8) on an `n`×`n` board: bit 0 flips
/// rows, bit 1 flips columns, bit 2 transposes (applied in that order). `s = 0` is
/// the identity.
#[inline]
pub fn sym_point(n: usize, s: u8, p: usize) -> usize {
    let (mut r, mut c) = (p / n, p % n);
    if s & 1 != 0 {
        r = n - 1 - r;
    }
    if s & 2 != 0 {
        c = n - 1 - c;
    }
    if s & 4 != 0 {
        std::mem::swap(&mut r, &mut c);
    }
    r * n + c
}

/// Apply symmetry `s` to a per-point vector: `out[sym_point(p)] = v[p]` for the first
/// N² entries; anything after them (the pass slot of a policy) is copied unchanged.
/// A vector shorter than N² is returned as is.
pub fn sym_forward(n: usize, s: u8, v: &[f32]) -> Vec<f32> {
    let n2 = n * n;
    let mut out = v.to_vec();
    if s == 0 || v.len() < n2 {
        return out;
    }
    for p in 0..n2 {
        out[sym_point(n, s, p)] = v[p];
    }
    out
}

/// Inverse of [`sym_forward`]: `out[p] = v[sym_point(p)]`. Maps a head computed on
/// symmetry-`s` planes (policy logits, ownership) back to the original board.
pub fn sym_inverse(n: usize, s: u8, v: &[f32]) -> Vec<f32> {
    let n2 = n * n;
    let mut out = v.to_vec();
    if s == 0 || v.len() < n2 {
        return out;
    }
    for p in 0..n2 {
        out[p] = v[sym_point(n, s, p)];
    }
    out
}

/// [`sym_forward`] on every plane of an encoded position (`PLANES * N²`, plane-major),
/// in place; `buf` is scratch.
pub fn sym_planes(n: usize, s: u8, planes: &mut [f32], buf: &mut Vec<f32>) {
    let n2 = n * n;
    if s == 0 || n2 == 0 {
        return;
    }
    for plane in planes.chunks_exact_mut(n2) {
        buf.clear();
        buf.extend_from_slice(plane);
        for p in 0..n2 {
            plane[sym_point(n, s, p)] = buf[p];
        }
    }
}

/// Bit-pack planes, plane-major, LSB first. Length `ceil(C*N*N/8)`.
pub fn pack_planes(planes: &[f32]) -> Vec<u8> {
    let mut bytes = vec![0u8; planes.len().div_ceil(8)];
    for (i, &v) in planes.iter().enumerate() {
        if v > 0.5 {
            bytes[i / 8] |= 1 << (i % 8);
        }
    }
    bytes
}

pub fn unpack_planes(bytes: &[u8], n: usize) -> Vec<f32> {
    let bits = PLANES * n * n;
    assert!(bytes.len() == bits.div_ceil(8));
    let mut planes = vec![0f32; bits];
    for i in 0..bits {
        if bytes[i / 8] & (1 << (i % 8)) != 0 {
            planes[i] = 1.0;
        }
    }
    planes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Board, BLACK, WHITE};
    use crate::coord::parse_gtp;

    fn ones(f: &Features, plane: usize) -> Vec<usize> {
        let n2 = f.n * f.n;
        (0..n2).filter(|&p| f.planes[plane * n2 + p] > 0.5).collect()
    }

    fn assert_close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }

    #[test]
    fn encode_into_mask_is_complement_of_plane6() {
        let mut b = Board::from_grid(&[".XO.", "XO.O", ".XO.", "...."], BLACK, 7.5);
        b.play(6).unwrap();
        let mut planes = vec![9f32; 12 * 16];
        let mut globals = [9f32; 5];
        let mask = encode_into(&b, &mut planes, &mut globals);
        let f = encode(&b);
        assert_eq!(planes, f.planes, "buffer fully overwritten");
        assert_eq!(globals, f.globals);
        for p in 0..16 {
            let legal = b.stone(p) == EMPTY && b.illegal_point(p).is_none();
            assert_eq!(mask_has(&mask, p), legal, "point {p}");
        }
    }

    #[test]
    fn every_symmetry_inverts_and_is_a_distinct_permutation() {
        for n in [2usize, 5, 9, 19] {
            let n2 = n * n;
            // A policy vector with distinct values and a pass slot.
            let v: Vec<f32> = (0..=n2).map(|i| i as f32 * 0.37 - 3.0).collect();
            let mut images = Vec::new();
            for s in 0..SYMMETRIES as u8 {
                let f = sym_forward(n, s, &v);
                assert_eq!(sym_inverse(n, s, &f), v, "n {n} s {s}: inverse after forward");
                assert_eq!(sym_forward(n, s, &sym_inverse(n, s, &v)), v, "n {n} s {s}");
                assert_eq!(f[n2], v[n2], "pass slot unchanged");
                let mut seen = vec![false; n2];
                for p in 0..n2 {
                    seen[sym_point(n, s, p)] = true;
                }
                assert!(seen.iter().all(|&x| x), "n {n} s {s} is a permutation");
                images.push(f);
            }
            assert_eq!(images[0], v, "symmetry 0 is the identity");
            if n > 1 {
                for i in 0..images.len() {
                    for j in i + 1..images.len() {
                        assert_ne!(images[i], images[j], "n {n}: symmetries {i} and {j} coincide");
                    }
                }
            }
        }
    }

    #[test]
    fn symmetric_planes_match_the_symmetric_position() {
        // Encoding a position and transforming the planes equals encoding the
        // transformed position (stones, liberties, history, illegal points).
        let n = 5;
        let moves = [(0usize, 1usize), (1, 1), (0, 2), (3, 4), (4, 3)];
        for s in 0..SYMMETRIES as u8 {
            let mut a = Board::new(n, 7.5);
            let mut b = Board::new(n, 7.5);
            for &(r, c) in &moves {
                let p = r * n + c;
                a.play(p as u16).unwrap();
                b.play(sym_point(n, s, p) as u16).unwrap();
            }
            let mut fa = encode(&a);
            let fb = encode(&b);
            let mut buf = Vec::new();
            sym_planes(n, s, &mut fa.planes, &mut buf);
            assert_eq!(fa.planes, fb.planes, "s {s}");
            assert_eq!(fa.globals, fb.globals);
        }
    }

    #[test]
    fn golden_empty_5() {
        let b = Board::new(5, 7.5);
        let f = encode(&b);
        assert_eq!(f.planes.len(), 12 * 25);
        assert_eq!(ones(&f, 0).len(), 25);
        for pl in 1..12 {
            assert!(ones(&f, pl).is_empty(), "plane {pl}");
        }
        assert_close(f.globals[0], -7.5 / 15.0);
        assert_eq!(f.globals[1], 0.0);
        assert_eq!(f.globals[2], 0.0);
        assert_close(f.globals[3], (5.0 - 13.0) / 6.0);
        assert_eq!(f.globals[4], 1.0);
        let packed = pack_planes(&f.planes);
        assert_eq!(packed.len(), (12 * 25usize).div_ceil(8));
        assert_eq!(unpack_planes(&packed, 5), f.planes);
    }

    #[test]
    fn golden_history_and_liberties() {
        // 5×5: B C3, W C4, B pass, W D3. Black to move.
        let mut b = Board::new(5, 7.5);
        b.play(parse_gtp(5, "C3").unwrap()).unwrap();
        b.play(parse_gtp(5, "C4").unwrap()).unwrap();
        b.play(crate::board::PASS).unwrap();
        b.play(parse_gtp(5, "D3").unwrap()).unwrap();
        assert_eq!(b.to_move(), BLACK);
        let c3 = parse_gtp(5, "C3").unwrap() as usize;
        let c4 = parse_gtp(5, "C4").unwrap() as usize;
        let d3 = parse_gtp(5, "D3").unwrap() as usize;
        assert_eq!(c3, 12);
        assert_eq!(c4, 7);
        assert_eq!(d3, 13);

        let f = encode(&b);
        assert_eq!(ones(&f, 1), vec![c3], "own");
        assert_eq!(ones(&f, 2), vec![c4, d3], "opp");
        assert!(ones(&f, 3).is_empty(), "1 liberty");
        assert_eq!(ones(&f, 4), vec![c3], "2 liberties");
        assert_eq!(ones(&f, 5), vec![c4, d3], "3 liberties");
        assert!(ones(&f, 6).is_empty(), "no illegal points yet");
        assert_eq!(ones(&f, 7), vec![d3], "last move");
        assert!(ones(&f, 8).is_empty(), "pass has no point");
        assert_eq!(ones(&f, 9), vec![c4]);
        assert_eq!(ones(&f, 10), vec![c3]);
        assert!(ones(&f, 11).is_empty());
        assert_close(f.globals[0], -0.5);
        assert_eq!(f.globals[1], 0.0, "last move was not pass");
        assert_eq!(f.globals[2], 1.0, "the move before was pass");
        assert_close(f.globals[3], (5.0 - 13.0) / 6.0);
        assert_eq!(f.globals[4], 1.0);
    }

    #[test]
    fn golden_ko_illegal_and_suicide() {
        // After Black captures, White is to move and the ko point is illegal.
        // (0,0) is also suicide for White.
        let mut b = Board::from_grid(&[".XO.", "XO.O", ".XO.", "...."], BLACK, 7.5);
        b.play(6).unwrap();
        assert_eq!(b.to_move(), WHITE);
        assert_eq!(b.ko_point(), Some(5));
        let f = encode(&b);
        let n2 = 16;
        // Own white stones.
        assert_eq!(ones(&f, 1), vec![2, 7, 10]);
        // Opponent black stones.
        assert_eq!(ones(&f, 2), vec![1, 4, 6, 9]);
        // Exactly 1 liberty: black ko-stone (1,2)=6 and white (0,2)=2.
        assert_eq!(ones(&f, 3), vec![2, 6]);
        // Exactly 2: black (0,1)=1, white (1,3)=7, white (2,2)=10.
        assert_eq!(ones(&f, 4), vec![1, 7, 10]);
        // Exactly 3: black (1,0)=4 and black (2,1)=9.
        assert_eq!(ones(&f, 5), vec![4, 9]);
        // Illegal empties: (0,0) suicide and (1,1)=5 ko.
        assert_eq!(ones(&f, 6), vec![0, 5]);
        // Last move is the capturing stone at index 6.
        assert_eq!(ones(&f, 7), vec![6]);
        for pl in 8..12 {
            assert!(ones(&f, pl).is_empty());
        }
        assert_close(f.globals[0], 7.5 / 15.0);
        assert_eq!(f.globals[1], 0.0);
        assert_eq!(f.globals[2], 0.0);
        assert_close(f.globals[3], (4.0 - 13.0) / 6.0);
        assert_eq!(f.globals[4], 1.0);
        // Every plane entry is 0 or 1, and plane 0 is solid.
        assert!(f.planes[..n2].iter().all(|&v| v == 1.0));
        assert!(f.planes.iter().all(|&v| v == 0.0 || v == 1.0));
    }
}
