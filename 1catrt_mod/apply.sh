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
if [[ -f "$MOD_DIR/fold12_commit.txt" ]] && git -C "$FOLD12_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  PIN_SHA="$(tr -d '[:space:]' < "$MOD_DIR/fold12_commit.txt")"
  CUR_SHA="$(git -C "$FOLD12_ROOT" rev-parse --short HEAD 2>/dev/null || true)"
  if [[ -n "$PIN_SHA" && -n "$CUR_SHA" && "$CUR_SHA" != "$PIN_SHA"* && "$PIN_SHA" != "$CUR_SHA"* ]]; then
    echo "[LLM-Fold12-1CatRT] WARNING: LLM-Fold12 at $CUR_SHA (verified pin: $PIN_SHA)" >&2
    if [[ "${STRICT_FOLD12_PIN:-0}" == "1" ]]; then
      exit 1
    fi
  fi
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
