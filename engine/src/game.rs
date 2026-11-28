//! A game is a board plus the moves that reached it.
//!
//! [`Board`] only plays forward. Undo restores a cloned earlier board, which is
//! the copy-make the rules module leaves to callers. Handicap stones are part
//! of the start position and are not undone.

use crate::board::{Board, Illegal, BLACK, WHITE};
use crate::coord::{self, to_gtp};
use crate::json::Json;

#[derive(Clone, Debug)]
pub struct Game {
    board: Board,
    past: Vec<Board>,
    moves: Vec<u16>,
    handicap: Vec<u16>,
}

impl Game {
    pub fn new(n: usize, komi: f32) -> Self {
        Self {
            board: Board::new(n, komi),
            past: Vec::new(),
            moves: Vec::new(),
            handicap: Vec::new(),
        }
    }

    pub fn from_board(board: Board) -> Self {
        Self {
            board,
            past: Vec::new(),
            moves: Vec::new(),
            handicap: Vec::new(),
        }
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    pub fn moves(&self) -> &[u16] {
        &self.moves
    }

    pub fn handicap(&self) -> &[u16] {
        &self.handicap
    }

    pub fn clear(&mut self) {
        let n = self.board.n();
        let komi = self.board.komi();
        *self = Self::new(n, komi);
    }

    pub fn set_size(&mut self, n: usize) {
        let komi = self.board.komi();
        *self = Self::new(n, komi);
    }

    pub fn set_komi(&mut self, komi: f32) {
        self.board.set_komi(komi);
        for b in &mut self.past {
            b.set_komi(komi);
        }
    }

    pub fn play(&mut self, mv: u16) -> Result<(), Illegal> {
        self.past.push(self.board.clone());
        match self.board.play(mv) {
            Ok(()) => {
                self.moves.push(mv);
                Ok(())
            }
            Err(e) => {
                self.past.pop();
                Err(e)
            }
        }
    }

    /// Play `mv` for `color`. The colour must be the side to move.
    pub fn play_as(&mut self, color: u8, mv: u16) -> Result<(), String> {
        if self.board.to_move() != color {
            return Err("color".into());
        }
        self.play(mv).map_err(|e| e.reason().to_string())
    }

    pub fn undo(&mut self) -> Result<(), String> {
        let prev = self.past.pop().ok_or_else(|| "cannot undo".to_string())?;
        self.board = prev;
        self.moves.pop();
        Ok(())
    }

    pub fn place_fixed_handicap(&mut self, count: usize) -> Result<Vec<u16>, String> {
        if !self.moves.is_empty() || !self.handicap.is_empty() {
            return Err("board not empty".into());
        }
        let pts = self.board.place_fixed_handicap(count)?;
        self.handicap = pts.clone();
        Ok(pts)
    }

    pub fn place_free_handicap(&mut self, pts: &[u16]) -> Result<(), String> {
        if !self.moves.is_empty() || !self.handicap.is_empty() {
            return Err("board not empty".into());
        }
        self.board.place_free_handicap(pts)?;
        self.handicap = pts.to_vec();
        Ok(())
    }

    /// Replay `moves` from an empty board. `Err` is the illegal move's reason.
    pub fn from_moves(n: usize, komi: f32, moves: &[u16]) -> Result<Self, String> {
        let mut g = Self::new(n, komi);
        for &m in moves {
            g.play(m).map_err(|e| e.reason().to_string())?;
        }
        Ok(g)
    }

    pub fn state_json(&self, id: Option<&str>) -> Json {
        let b = &self.board;
        let n = b.n();
        let mut pairs = Vec::new();
        if let Some(id) = id {
            pairs.push(("id".to_string(), Json::str(id)));
        }
        pairs.push(("size".into(), Json::num(n as f64)));
        pairs.push(("komi".into(), Json::num(b.komi() as f64)));
        pairs.push(("to_move".into(), Json::str(color_name(b.to_move()))));
        pairs.push(("board".into(), Json::str(flat(b))));
        let moves = self
            .moves
            .iter()
            .map(|&m| Json::str(to_gtp(n, m)))
            .collect();
        pairs.push(("moves".into(), Json::Array(moves)));
        pairs.push(("game_over".into(), Json::Bool(b.game_over())));
        Json::Object(pairs)
    }
}

pub fn flat(board: &Board) -> String {
    board
        .stones()
        .iter()
        .map(|&s| match s {
            BLACK => 'X',
            WHITE => 'O',
            _ => '.',
        })
        .collect()
}

pub fn color_name(color: u8) -> &'static str {
    if color == BLACK {
        "B"
    } else {
        "W"
    }
}

pub fn parse_color(s: &str) -> Option<u8> {
    match s.trim().to_ascii_lowercase().as_str() {
        "b" | "black" => Some(BLACK),
        "w" | "white" => Some(WHITE),
        _ => None,
    }
}

pub fn parse_vertex(n: usize, s: &str) -> Option<u16> {
    coord::parse_gtp(n, s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::PASS;

    #[test]
    fn undo_restores_the_stone() {
        let mut g = Game::new(5, 7.5);
        g.play(0).unwrap();
        assert_eq!(g.board().stone(0), BLACK);
        g.undo().unwrap();
        assert_eq!(g.board().stone(0), 0);
        assert_eq!(g.board().to_move(), BLACK);
        assert!(g.undo().is_err());
        g.play(PASS).unwrap();
        g.play(PASS).unwrap();
        assert!(g.board().game_over());
    }
}
