//! Gontrain engine: rules, features, GTNN inference, MCTS, and (native) interfaces.
//! Zero external crates.

pub mod board;
pub mod coord;
pub mod features;
pub mod nn;
pub mod rng;

pub const VERSION: &str = "0.1.0";
pub const MAX_BOARD: usize = 19;
pub const PLANES: usize = 12;
pub const GLOBALS: usize = 5;
