#!/usr/bin/env bash
set -euo pipefail
MOD_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$MOD_DIR/.." && pwd)"
if [[ -n "${KOYORI_DIR:-}" ]]; then
  KOYORI_ROOT="$KOYORI_DIR"
elif [[ -n "${LLM_FOLD12_DIR:-}" ]]; then
  KOYORI_ROOT="$LLM_FOLD12_DIR"
elif [[ -d "$REPO_ROOT/../koyori" ]]; then
  KOYORI_ROOT="$REPO_ROOT/../koyori"
else
  KOYORI_ROOT="$REPO_ROOT/../LLM-Fold12"
fi
TARGET="${1:-$HOME/1CatRT}"
if [[ ! -f "$KOYORI_ROOT/csrc/p12_moe.cu" || ! -f "$KOYORI_ROOT/csrc/p12_common.cuh" ]]; then
  echo "[Koyori-1CatRT] Core Koyori checkout not found at $KOYORI_ROOT (set KOYORI_DIR=/path/to/koyori)" >&2
  exit 1
fi
PIN_FILE="$MOD_DIR/koyori_commit.txt"
[[ -f "$PIN_FILE" ]] || PIN_FILE="$MOD_DIR/fold12_commit.txt"
if [[ -f "$PIN_FILE" ]] && git -C "$KOYORI_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  PIN_SHA="$(tr -d '[:space:]' < "$PIN_FILE")"
  CUR_SHA="$(git -C "$KOYORI_ROOT" rev-parse --short HEAD 2>/dev/null || true)"
  if [[ -n "$PIN_SHA" && -n "$CUR_SHA" && "$CUR_SHA" != "$PIN_SHA"* && "$PIN_SHA" != "$CUR_SHA"* ]]; then
    echo "[Koyori-1CatRT] WARNING: Koyori at $CUR_SHA (verified pin: $PIN_SHA)" >&2
    if [[ "${STRICT_KOYORI_PIN:-${STRICT_FOLD12_PIN:-0}}" == "1" ]]; then
      exit 1
    fi
  fi
fi
echo "[Koyori-1CatRT] Applying patch + overlay to $TARGET (base $(cat "$MOD_DIR/base_commit.txt"))"
git -C "$TARGET" apply --check "$MOD_DIR/1catrt_p12_mod.patch"
git -C "$TARGET" apply "$MOD_DIR/1catrt_p12_mod.patch"
if [[ -d "$MOD_DIR/overlay" ]]; then
  cp -a "$MOD_DIR/overlay/." "$TARGET/"
fi
cp -f "$KOYORI_ROOT/csrc/p12_moe.cu" "$TARGET/csrc/sm70/kernels/moe/p12_moe_kernel.cuh"
cp -f "$KOYORI_ROOT/csrc/p12_common.cuh" "$TARGET/csrc/sm70/kernels/moe/p12_common.cuh"
echo "[Koyori-1CatRT] Done. Rebuild lib1cat_sm70.so and cargo build --release --bin onecat."
