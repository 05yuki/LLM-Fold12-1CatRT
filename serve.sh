#!/usr/bin/env bash
# Transparent BF16 -> lossless 12-bit p12 launcher for 1CatRT (4x V100 / SM70).
# Usage:
#   MODEL=/path/to/hf-bf16-checkpoint ./serve.sh
#   CPU_KV_TOKENS=1048576 MODEL=/path/to/hf-bf16-checkpoint ./serve.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FOLD12_ROOT="${LLM_FOLD12_DIR:-$ROOT/../LLM-Fold12}"
ONECAT_BIN="${ONECAT_BIN:-$(command -v onecat 2>/dev/null || echo "$HOME/.local/bin/onecat")}"
MODEL="${MODEL:?Set MODEL=/path/to/hf-bf16-checkpoint}"
TP="${TP:-4}"
PORT="${PORT:-8000}"
KVD="${KVD:-int8}"
if [[ -n "${CPU_KV_TOKENS:-}" ]]; then
  export LLM_FOLD12_CPU_KV_TOKENS="$CPU_KV_TOKENS"
  SEQS="${SEQS:-1}"
else
  SEQS="${SEQS:-4}"
fi
export LLM_FOLD12_LIB_DIR="${LLM_FOLD12_LIB_DIR:-$FOLD12_ROOT/csrc}"
if [[ -d "$HOME/1CatRT/build/cpp" ]]; then
  export LD_LIBRARY_PATH="$HOME/1CatRT/build/cpp:${LD_LIBRARY_PATH:-}"
fi
export LLM_FOLD12_TEXT_ONLY="${TEXT_ONLY:-1}"

_P_ARGS=(--model "$MODEL" --tp "$TP" --kv-codec "$KVD" --max-concurrency "$SEQS")
[[ -n "${CHUNK:-}" ]] && _P_ARGS+=(--prefill-chunk "$CHUNK")
[[ -n "${MTP_MODEL:-}" ]] && _P_ARGS+=(--assistant "$MTP_MODEL")
python3 "$ROOT/tools/plan_1catrt.py" "${_P_ARGS[@]}"
_JSON="$(python3 "$ROOT/tools/plan_1catrt.py" "${_P_ARGS[@]}" --json)"
read -r _PACK_DIR _CHUNK _UTIL _CONC _ASSIST _AKIND < <(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["pack_dir"], d["prefill_chunk"], d["gpu_memory_util"], d["max_concurrency"], d["assistant_path"] or "-", d["assistant_kind"])' "$_JSON")
_PACK_DIR="${PACK_DIR:-$_PACK_DIR}"
_UTIL="${UTIL:-$_UTIL}"
_CONC="${SEQS_OVERRIDE:-$_CONC}"
if [[ ! -f "$_PACK_DIR/pack_meta.json" || ! -f "$_PACK_DIR/rank0.1cw" ]]; then
  echo "[LLM-Fold12-1CatRT] Packing -> $_PACK_DIR"
  _PACK_CMD=("$ONECAT_BIN" pack --model "$MODEL" --out "$_PACK_DIR" --tp "$TP" --p12 true)
  if [[ "$_ASSIST" != "-" && "$_AKIND" == "dflash2" ]]; then
    _PACK_CMD+=(--dflash2-dir "$_ASSIST")
  fi
  "${_PACK_CMD[@]}"
fi
exec "$ONECAT_BIN" serve --model "$_PACK_DIR" --tp "$TP" --kv-codec "$KVD" --max-concurrency "$_CONC" --prefill-chunk "$_CHUNK" --gpu-memory-util "$_UTIL" --port "$PORT" ${EXTRA:-}
