//! Gontrain engine: rules, features, GTNN inference, MCTS, and (native) interfaces.
//! Zero external crates.

pub mod board;
pub mod cli;
pub mod coord;
pub mod eval;
pub mod features;
pub mod game;
pub mod gtd;
pub mod json;
pub mod mcts;
pub mod nn;
pub mod rng;

#[cfg(not(target_arch = "wasm32"))]
pub mod gtp;
#[cfg(not(target_arch = "wasm32"))]
pub mod http;
#[cfg(not(target_arch = "wasm32"))]
pub mod matchplay;
#[cfg(not(target_arch = "wasm32"))]
pub mod selfplay;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

pub const VERSION: &str = "0.1.0";
pub const MAX_BOARD: usize = 19;
pub const PLANES: usize = 12;
pub const GLOBALS: usize = 5;
