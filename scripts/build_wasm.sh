#!/bin/sh
# Build the gontrain cdylib for wasm32-unknown-unknown and copy it to web/.
set -eu
cd "$(dirname "$0")/.."
if ! rustup target list --installed | grep -qx wasm32-unknown-unknown; then
  rustup target add wasm32-unknown-unknown
fi
cargo build --release --target wasm32-unknown-unknown -p gontrain --lib
src="target/wasm32-unknown-unknown/release/gontrain.wasm"
if [ ! -f "$src" ]; then
  src="target/wasm32-unknown-unknown/release/libgontrain.wasm"
fi
mkdir -p web
cp "$src" web/gontrain.wasm
echo "wrote web/gontrain.wasm"
