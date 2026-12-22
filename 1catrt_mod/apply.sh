#!/usr/bin/env bash
set -euo pipefail
MOD_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$MOD_DIR/.." && pwd)"
FOLD12_ROOT="${LLM_FOLD12_DIR:-$REPO_ROOT/../LLM-Fold12}"
TARGET="${1:-$HOME/1CatRT}"
if [[ ! -f "$FOLD12_ROOT/csrc/p12_moe.cu" || ! -f "$FOLD12_ROOT/csrc/p12_common.cuh" ]]; then
  echo "[LLM-Fold12-1CatRT] Core LLM-Fold12 checkout not found at $FOLD12_ROOT (set LLM_FOLD12_DIR=/path/to/LLM-Fold12)" >&2
  exit 1
fi
echo "[LLM-Fold12-1CatRT] Applying patch + overlay to $TARGET (base $(cat "$MOD_DIR/base_commit.txt"))"
git -C "$TARGET" apply --check "$MOD_DIR/1catrt_p12_mod.patch"
git -C "$TARGET" apply "$MOD_DIR/1catrt_p12_mod.patch"
if [[ -d "$MOD_DIR/overlay" ]]; then
  cp -a "$MOD_DIR/overlay/." "$TARGET/"
fi
cp -f "$FOLD12_ROOT/csrc/p12_moe.cu" "$TARGET/csrc/sm70/kernels/moe/p12_moe_kernel.cuh"
cp -f "$FOLD12_ROOT/csrc/p12_common.cuh" "$TARGET/csrc/sm70/kernels/moe/p12_common.cuh"
echo "[LLM-Fold12-1CatRT] Done. Rebuild lib1cat_sm70.so and cargo build --release --bin onecat."
