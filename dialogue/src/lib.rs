//! The code printed in the dialogue. `v1`, `v3` and `wire` are its text; only page breaks were removed,
//! one string cut off by the page edge was closed (`"CORRUPTED"`), and `wasm-bindgen` was left out of `wire`.
//! Do not fix anything here: the tests are about what this code does.
#![allow(dead_code, clippy::all)]
#[rustfmt::skip]
pub mod v1;
#[rustfmt::skip]
pub mod v3;
#[rustfmt::skip]
pub mod wire;
