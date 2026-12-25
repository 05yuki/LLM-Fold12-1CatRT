#!/usr/bin/env bash
# Transparent BF16 -> lossless 12-bit p12 (Koyori) launcher for 1CatRT (4x V100 / SM70).
# Usage:
#   MODEL=/path/to/hf-bf16-checkpoint ./serve.sh
#   CPU_KV_TOKENS=1048576 MODEL=/path/to/hf-bf16-checkpoint ./serve.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${KOYORI_DIR:-}" ]]; then
  KOYORI_ROOT="$KOYORI_DIR"
elif [[ -n "${LLM_FOLD12_DIR:-}" ]]; then
  KOYORI_ROOT="$LLM_FOLD12_DIR"
elif [[ -d "$ROOT/../koyori" ]]; then
  KOYORI_ROOT="$ROOT/../koyori"
else
  KOYORI_ROOT="$ROOT/../LLM-Fold12"
fi
ONECAT_ROOT="${ONECAT_ROOT:-$HOME/1CatRT}"
ONECAT_BIN="${ONECAT_BIN:-$(command -v onecat 2>/dev/null || { [[ -x "$HOME/.local/bin/onecat" ]] && echo "$HOME/.local/bin/onecat"; } || echo "$ONECAT_ROOT/crates/target/release/onecat")}"
MODEL="${MODEL:?Set MODEL=/path/to/hf-bf16-checkpoint}"
TP="${TP:-}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
KVD="${KVD:-p12}"
export ONECAT_DFLASH_KV_CODEC="${ONECAT_DFLASH_KV_CODEC:-$KVD}"
if [[ -n "${CPU_KV_TOKENS:-${KOYORI_CPU_KV_TOKENS:-}}" ]]; then
  export KOYORI_CPU_KV_TOKENS="${CPU_KV_TOKENS:-$KOYORI_CPU_KV_TOKENS}"
  export LLM_FOLD12_CPU_KV_TOKENS="$KOYORI_CPU_KV_TOKENS"
fi
export KOYORI_LIB_DIR="${KOYORI_LIB_DIR:-${LLM_FOLD12_LIB_DIR:-$KOYORI_ROOT/csrc}}"
export LLM_FOLD12_LIB_DIR="$KOYORI_LIB_DIR"
if [[ -d "$ONECAT_ROOT/build/cpp" ]]; then
  export LD_LIBRARY_PATH="$ONECAT_ROOT/build/cpp:${LD_LIBRARY_PATH:-}"
  export ONECAT_BACKEND_LIB_DIR="${ONECAT_BACKEND_LIB_DIR:-$ONECAT_ROOT/build/cpp}"
fi
export KOYORI_TEXT_ONLY="${TEXT_ONLY:-${KOYORI_TEXT_ONLY:-${LLM_FOLD12_TEXT_ONLY:-0}}}"
export LLM_FOLD12_TEXT_ONLY="$KOYORI_TEXT_ONLY"
export LLM_FOLD12_SKIP_VISION="$KOYORI_TEXT_ONLY"
export KOYORI_VISION_OFFLOAD="${KOYORI_VISION_OFFLOAD:-${LLM_FOLD12_VISION_OFFLOAD:-1}}"
export LLM_FOLD12_VISION_OFFLOAD="$KOYORI_VISION_OFFLOAD"
_P12_FLAG="${ONECAT_PACK_P12:-${KOYORI_P12_PACK:-${LLM_FOLD12_P12_PACK:-1}}}"
export ONECAT_PACK_P12="$_P12_FLAG"
export KOYORI_P12_PACK="$_P12_FLAG"
export LLM_FOLD12_P12_PACK="$_P12_FLAG"
_P12_BOOL="true"
[[ "$_P12_FLAG" == "0" || "$_P12_FLAG" == "false" ]] && _P12_BOOL="false"

_P_ARGS=(--model "$MODEL" --kv-codec "$KVD")
[[ -n "$TP" ]] && _P_ARGS+=(--tp "$TP")
[[ -n "${SEQS:-}" ]] && _P_ARGS+=(--max-concurrency "$SEQS")
[[ -n "${CHUNK:-}" ]] && _P_ARGS+=(--prefill-chunk "$CHUNK")
[[ -n "${MTP_MODEL:-}" ]] && _P_ARGS+=(--assistant "$MTP_MODEL")
python3 "$ROOT/tools/plan_1catrt.py" "${_P_ARGS[@]}"
_JSON="$(python3 "$ROOT/tools/plan_1catrt.py" "${_P_ARGS[@]}" --json)"
read -r _TP _PACK_DIR _CHUNK _UTIL _CONC _ASSIST _AKIND < <(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["tp"], d["pack_dir"], d["prefill_chunk"], d["gpu_memory_util"], d["max_concurrency"], d["assistant_path"] or "-", d["assistant_kind"])' "$_JSON")
TP="${TP:-$_TP}"
_PACK_DIR="${PACK_DIR:-$_PACK_DIR}"
_CHUNK="${CHUNK:-$_CHUNK}"
_UTIL="${UTIL:-$_UTIL}"
_CONC="${SEQS_OVERRIDE:-$_CONC}"
if [[ "$_ASSIST" != "-" && "$_AKIND" != "dflash2" ]]; then
  export KOYORI_DRAFT_MODEL="$_ASSIST"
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

_PIN_FILE="$ROOT/1catrt_mod/koyori_commit.txt"
[[ -f "$_PIN_FILE" ]] || _PIN_FILE="$ROOT/1catrt_mod/fold12_commit.txt"
_HOST_EMB="${KOYORI_HOST_EMBED:-${LLM_FOLD12_HOST_EMBED:-}}"
[[ -n "$_HOST_EMB" ]] && export LLM_FOLD12_HOST_EMBED="$_HOST_EMB"
_FP_NOW="$(python3 - "$MODEL" "$_ASSIST" "$TP" "$KOYORI_TEXT_ONLY" "$KOYORI_VISION_OFFLOAD" "$_P12_FLAG" "$_HOST_EMB" "$_PIN_FILE" <<'PYFP'
import glob, hashlib, json, os, sys
model, assist, tp, text_only, vision_offload, p12_flag, host_embed, commit_file = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7], sys.argv[8]
)
koyori_pin = open(commit_file).read().strip() if os.path.isfile(commit_file) else ""
entries = []
for base in ([model] + ([assist] if assist != "-" and os.path.isdir(assist) else [])):
    for pat in ("config.json", "model.safetensors.index.json", "*.safetensors"):
        for path in sorted(glob.glob(os.path.join(base, pat))):
            st = os.stat(path)
            entries.append([os.path.relpath(path, base), st.st_size, int(st.st_mtime)])
payload = json.dumps({
    "tp": tp, "assist": assist, "text_only": text_only, "vision_offload": vision_offload,
    "p12": p12_flag, "host_embed": host_embed, "fold12_pin": koyori_pin,
    "files": entries,
}, separators=(",", ":"))
print(hashlib.sha256(payload.encode()).hexdigest())
PYFP
)"
_FP_FILE="$_PACK_DIR/.fold12_source_fp"
if [[ "$_NEED_PACK" -eq 0 ]]; then
  if [[ -f "$_FP_FILE" ]]; then
    if [[ "$(cat "$_FP_FILE")" != "$_FP_NOW" ]]; then
      echo "[Koyori-1CatRT] Checkpoint or pack options changed -> repacking $_PACK_DIR"
      _NEED_PACK=1
    fi
  elif [[ -n "${PACK_DIR:-}" ]]; then
    echo "[Koyori-1CatRT] Reusing existing explicit PACK_DIR=$_PACK_DIR (no fingerprint; set FORCE_REPACK=1 to overwrite)"
  else
    echo "[Koyori-1CatRT] Fingerprint missing for auto pack dir -> repacking $_PACK_DIR"
    _NEED_PACK=1
  fi
fi

if [[ "$_NEED_PACK" -eq 1 ]]; then
  echo "[Koyori-1CatRT] Packing -> $_PACK_DIR"
  _PACK_CMD=("$ONECAT_BIN" pack --model "$MODEL" --out "$_PACK_DIR" --tp "$TP" --p12 "$_P12_BOOL")
  if [[ "$_ASSIST" != "-" && "$_AKIND" == "dflash2" ]]; then
    _PACK_CMD+=(--dflash2-dir "$_ASSIST")
  fi
  "${_PACK_CMD[@]}"
  printf '%s\n' "$_FP_NOW" > "$_FP_FILE"
fi
exec "$ONECAT_BIN" serve --model "$_PACK_DIR" --tp "$TP" --kv-codec "$KVD" --max-concurrency "$_CONC" --prefill-chunk "$_CHUNK" --gpu-memory-util "$_UTIL" --host "$HOST" --port "$PORT" ${EXTRA:-}
