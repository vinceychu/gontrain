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
