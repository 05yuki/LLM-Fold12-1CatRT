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
export LLM_FOLD12_SKIP_VISION="${LLM_FOLD12_TEXT_ONLY}"
export ONECAT_PACK_P12="${ONECAT_PACK_P12:-1}"
export LLM_FOLD12_P12_PACK="${LLM_FOLD12_P12_PACK:-1}"

_P_ARGS=(--model "$MODEL" --tp "$TP" --kv-codec "$KVD" --max-concurrency "$SEQS")
[[ -n "${CHUNK:-}" ]] && _P_ARGS+=(--prefill-chunk "$CHUNK")
[[ -n "${MTP_MODEL:-}" ]] && _P_ARGS+=(--assistant "$MTP_MODEL")
python3 "$ROOT/tools/plan_1catrt.py" "${_P_ARGS[@]}"
_JSON="$(python3 "$ROOT/tools/plan_1catrt.py" "${_P_ARGS[@]}" --json)"
read -r _PACK_DIR _CHUNK _UTIL _CONC _ASSIST _AKIND < <(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["pack_dir"], d["prefill_chunk"], d["gpu_memory_util"], d["max_concurrency"], d["assistant_path"] or "-", d["assistant_kind"])' "$_JSON")
_PACK_DIR="${PACK_DIR:-$_PACK_DIR}"
_CHUNK="${CHUNK:-$_CHUNK}"
_UTIL="${UTIL:-$_UTIL}"
_CONC="${SEQS_OVERRIDE:-$_CONC}"
if [[ "$_ASSIST" != "-" && "$_AKIND" != "dflash2" ]]; then
  export LLM_FOLD12_DRAFT_MODEL="$_ASSIST"
fi

_NEED_PACK=0
if [[ "${FORCE_REPACK:-0}" == "1" ]]; then
  _NEED_PACK=1
elif [[ ! -f "$_PACK_DIR/pack_meta.json" ]]; then
  _NEED_PACK=1
else
  for (( _r = 0; _r < TP; _r++ )); do
    if [[ ! -f "$_PACK_DIR/rank${_r}.1cw" ]]; then
      _NEED_PACK=1
      break
    fi
  done
fi

_FP_NOW="$(python3 - "$MODEL" "$_ASSIST" "$TP" <<'PY'
import glob, hashlib, json, os, sys
model, assist, tp = sys.argv[1], sys.argv[2], int(sys.argv[3])
entries = []
for base in ([model] + ([assist] if assist != "-" and os.path.isdir(assist) else [])):
    for pat in ("config.json", "model.safetensors.index.json", "*.safetensors"):
        for path in sorted(glob.glob(os.path.join(base, pat))):
            st = os.stat(path)
            entries.append([os.path.relpath(path, base), st.st_size, int(st.st_mtime)])
payload = json.dumps({"tp": tp, "assist": assist, "files": entries}, separators=(",", ":"))
print(hashlib.sha256(payload.encode()).hexdigest())
PY
)"
_FP_FILE="$_PACK_DIR/.fold12_source_fp"
if [[ "$_NEED_PACK" -eq 0 ]]; then
  if [[ ! -f "$_FP_FILE" || "$(cat "$_FP_FILE")" != "$_FP_NOW" ]]; then
    echo "[LLM-Fold12-1CatRT] Checkpoint changed or fingerprint missing -> repacking $_PACK_DIR"
    _NEED_PACK=1
  fi
fi

if [[ "$_NEED_PACK" -eq 1 ]]; then
  echo "[LLM-Fold12-1CatRT] Packing -> $_PACK_DIR"
  _PACK_CMD=("$ONECAT_BIN" pack --model "$MODEL" --out "$_PACK_DIR" --tp "$TP" --p12 true)
  if [[ "$_ASSIST" != "-" && "$_AKIND" == "dflash2" ]]; then
    _PACK_CMD+=(--dflash2-dir "$_ASSIST")
  fi
  "${_PACK_CMD[@]}"
  printf '%s\n' "$_FP_NOW" > "$_FP_FILE"
fi
exec "$ONECAT_BIN" serve --model "$_PACK_DIR" --tp "$TP" --kv-codec "$KVD" --max-concurrency "$_CONC" --prefill-chunk "$_CHUNK" --gpu-memory-util "$_UTIL" --port "$PORT" ${EXTRA:-}
