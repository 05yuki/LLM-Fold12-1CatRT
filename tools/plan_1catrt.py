#!/usr/bin/env python3
"""Model-agnostic launch planner & yuzuri-style MOD reporter for 1CatRT + Koyori.

Derives all runtime parameters strictly from checkpoint config.json / params.json,
safetensors headers, sibling assistant checkpoints, and live GPU/RAM telemetry
using hardware- and memory-budget physics (zero model-name whitelists).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
from pathlib import Path


def query_gpus() -> list[tuple[float, float, int]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total,memory.free,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
    )
    all_gpus: list[tuple[float, float, int]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        tot = float(parts[0]) / 1024.0
        free = float(parts[1]) / 1024.0
        cc = int(parts[2].replace(".", ""))
        all_gpus.append((tot, free, cc))
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and vis.lower() != "all":
        selected: list[tuple[float, float, int]] = []
        for tok in vis.split(","):
            tok = tok.strip()
            if tok.isdigit():
                idx = int(tok)
                if 0 <= idx < len(all_gpus):
                    selected.append(all_gpus[idx])
        if selected:
            return selected
    return all_gpus


def inspect_safetensors_dtypes(model_dir: Path) -> dict[str, set[str]]:
    """Sample tensor dtypes grouped by structural role from safetensors headers (metadata-only, fast)."""
    roles: dict[str, set[str]] = {"dense": set(), "moe": set(), "ple": set(), "embed": set()}
    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        idx_path = model_dir / "consolidated.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        files = sorted(set(idx["weight_map"].values()))
    else:
        files = sorted(p.name for p in model_dir.glob("*.safetensors"))

    for fn in files:
        fp = model_dir / fn
        if not fp.exists():
            continue
        with open(fp, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for k, v in hdr.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            dt = v.get("dtype", "")
            if "ngram_embedding.shard_" in k:
                roles["ple"].add(dt)
            elif "embed_tokens" in k:
                roles["embed"].add(dt)
            elif ".experts." in k and any(p in k for p in ("gate_up_proj", "down_proj", "gate_proj", "up_proj")):
                roles["moe"].add(dt)
            elif k.endswith(".weight") and len(v.get("shape", [])) == 2:
                roles["dense"].add(dt)
    return roles


def detect_assistant(model_dir: Path, explicit: str | None) -> tuple[str | None, str]:
    cand = Path(explicit) if explicit else Path(str(model_dir).rstrip("/") + "-assistant")
    cfg_p = cand / "config.json"
    if not cfg_p.is_file():
        return None, "none"
    cfg = json.loads(cfg_p.read_text())
    archs = cfg.get("architectures") or []
    mtype = str(cfg.get("model_type", "")).lower()
    if any("dflash" in a.lower() for a in archs) or "dflash" in mtype:
        return str(cand), "dflash2"
    return str(cand), "qonly_mtp"


def _extract_arch_dims(cfg: dict) -> tuple[int, int, int, int, int]:
    """Return (hidden_size, dense_intermediate, moe_intermediate, num_experts, top_k)."""
    tc = cfg.get("text_config", cfg)
    moe_cfg = tc.get("moe") if isinstance(tc.get("moe"), dict) else {}
    hidden = int(tc.get("hidden_size") or tc.get("dim") or 4096)
    dense_inter = int(tc.get("intermediate_size") or tc.get("hidden_dim") or hidden * 3)
    num_experts = int(
        tc.get("num_experts")
        or tc.get("num_local_experts")
        or tc.get("num_routed_experts")
        or moe_cfg.get("num_experts")
        or 0
    )
    moe_inter = int(
        tc.get("moe_intermediate_size")
        or moe_cfg.get("intermediate_size")
        or (dense_inter if num_experts > 1 else 0)
    )
    top_k = int(
        tc.get("num_experts_per_tok")
        or tc.get("top_k")
        or moe_cfg.get("num_experts_per_tok")
        or (2 if num_experts > 1 else 1)
    )
    return hidden, dense_inter, moe_inter, num_experts, top_k


def _estimate_dir_vram_bytes(
    ckpt_dir: Path,
    tp: int,
    *,
    p12_enabled: bool,
    skip_vision: bool,
    host_embed: bool,
    is_assistant: bool = False,
) -> float:
    """Estimate per-GPU weight bytes from safetensors headers using TP & P12 physics."""
    total_bytes = 0.0
    for sf in sorted(ckpt_dir.glob("*.safetensors")):
        with sf.open("rb") as f:
            hlen = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(hlen))
        for k, meta in hdr.items():
            if k == "__metadata__" or not isinstance(meta, dict):
                continue
            kl = k.lower()
            if any(skip in kl for skip in ("ple_embedding", "ngram_embedding")):
                continue
            if skip_vision and any(skip in kl for skip in ("vision", "visual")):
                continue
            if host_embed and "embed_tokens" in kl:
                continue
            # Assistant sidecars share backbone embeddings / lm_head instead of duplicating them.
            if is_assistant and any(shared in kl for shared in ("embed_tokens", "lm_head")):
                continue
            dt = str(meta.get("dtype", ""))
            offs = meta.get("data_offsets") or [0, 0]
            nbytes = max(0, int(offs[1]) - int(offs[0]))
            scale = 0.75 if (p12_enabled and dt == "BF16") else 1.0
            shape = meta.get("shape") or []
            replicated = (len(shape) <= 1) or any(
                tok in kl for tok in ("norm", "router", "mtp.", "shared_expert_gate")
            )
            total_bytes += (nbytes * scale) * (max(1, tp) if replicated else 1.0)
    return total_bytes / max(1, tp)


def derive_runtime_params(
    *,
    total_gib: float,
    min_free_gib: float,
    est_weight_gib: float,
    hidden_size: int,
    dense_inter: int,
    moe_inter: int,
    num_experts: int,
    top_k: int,
    tp: int,
    has_swa: bool,
    assist_kind: str,
    cpu_kv_enabled: bool,
    req_max_conc: int | None,
    req_chunk: int | None,
) -> dict:
    """Pure physics-based derivation of prefill_chunk, gpu_memory_util, and max_concurrency.

    All outputs follow from:
      - residual_gib: net per-GPU VRAM left after weights, P12 LUT/alignment, and CUDA context
      - act_bytes_per_tok: peak per-token prefill activation footprint scaled by TP
      - safety_margin_gib: fixed physical CUDA/graph headroom interpolated by residual tightness
    """
    runtime_overhead_gib = 0.35 + 0.05 * est_weight_gib
    residual_gib = min_free_gib - est_weight_gib - runtime_overhead_gib

    # Peak per-token prefill activation scratch (attention QKV/O + MLP/MoE intermediates +
    # MoE top-k token gather/scatter permutation buffers, BF16/FP16 with multi-buffer factor).
    eff_inter = max(dense_inter, moe_inter * max(1, top_k)) if num_experts > 1 else dense_inter
    base_bytes_per_tok = (6 * hidden_size + 3 * (eff_inter / max(1, tp))) * 2
    moe_perm_bytes_per_tok = (4 * max(1, top_k) * hidden_size + num_experts * 4) if num_experts > 1 else 0
    act_bytes_per_tok = float((base_bytes_per_tok + moe_perm_bytes_per_tok) * 1.5)

    # Choose the largest power-of-two chunk in {1024, 2048, 4096} whose activation scratch
    # stays within the prefill scratch budget while leaving a minimum KV floor.
    if req_chunk is not None:
        chunk = req_chunk
    else:
        min_kv_floor_gib = 0.75
        scratch_budget_gib = max(0.0, min(0.18 * residual_gib, residual_gib - min_kv_floor_gib))
        scratch_budget_bytes = scratch_budget_gib * (1024 ** 3)
        chunk = 1024
        for cand in (4096, 2048, 1024):
            if cand * act_bytes_per_tok <= scratch_budget_bytes:
                chunk = cand
                break
        if has_swa and chunk > 4096:
            chunk = 4096

    # Mini-PD (max_concurrency >= 2) allocates a private prefill lane (~0.5 GiB) + extra prefix slots.
    # Require enough residual VRAM to host both the prefill lane and a usable KV pool.
    min_pd_residual_gib = 2.4
    if assist_kind == "dflash2" or cpu_kv_enabled:
        max_conc = 1
    else:
        base_conc = req_max_conc if req_max_conc is not None else 4
        max_conc = base_conc if residual_gib >= min_pd_residual_gib else 1

    # Continuous physical safety margin -> gpu_memory_util (no binary cliff, scales across 16G/24G/32G/80G).
    # Tight VRAM (residual <= 1.5 GiB): 0.32 GiB margin (0.98 on 16 GiB).
    # Roomy VRAM (residual >= 3.5 GiB): 0.80 GiB margin (0.95 on 16 GiB).
    t = max(0.0, min(1.0, (residual_gib - 1.5) / 2.0))
    safety_margin_gib = 0.32 + t * (0.80 - 0.32)
    util_raw = (total_gib - safety_margin_gib) / max(total_gib, 1.0)
    gpu_memory_util = round(max(0.90, min(0.98, util_raw)), 2)

    return {
        "residual_gib": round(residual_gib, 2),
        "act_kib_per_tok": round(act_bytes_per_tok / 1024.0, 1),
        "prefill_chunk": chunk,
        "gpu_memory_util": gpu_memory_util,
        "max_concurrency": max_conc,
    }


def plan(
    model_dir: Path,
    tp: int | None,
    assistant_arg: str | None,
    kv_codec: str,
    max_conc: int | None,
    chunk: int | None,
    *,
    gpus: list[tuple[float, float, int]] | None = None,
) -> dict:
    cfg_file = model_dir / "config.json"
    if not cfg_file.exists() and (model_dir / "params.json").exists():
        cfg_file = model_dir / "params.json"
    cfg = json.loads(cfg_file.read_text())
    tc = cfg.get("text_config", cfg)
    gpus = gpus if gpus is not None else query_gpus()
    if tp is None or tp <= 0:
        tp = max(1, len(gpus)) if gpus else 1
    cc = gpus[0][2] if gpus else 70
    total_gib = min(g[0] for g in gpus[:tp]) if gpus else 16.0
    min_free_gib = min(g[1] for g in gpus[:tp]) if gpus else 16.0

    roles = inspect_safetensors_dtypes(model_dir)
    hidden, dense_inter, moe_inter, num_experts, top_k = _extract_arch_dims(cfg)
    is_moe = num_experts > 1
    ltypes = tc.get("layer_types") or []
    has_swa = any("sliding" in str(t).lower() for t in ltypes)
    has_ple = bool(roles["ple"])
    has_bf16_dense = "BF16" in roles["dense"]
    has_bf16_moe = is_moe and ("BF16" in roles["moe"])
    has_bf16_ple = "BF16" in roles["ple"]

    p12_enabled = os.environ.get("ONECAT_PACK_P12", os.environ.get("KOYORI_P12_PACK", os.environ.get("LLM_FOLD12_P12_PACK", "1"))) not in ("0", "false")
    text_only = os.environ.get("KOYORI_TEXT_ONLY", os.environ.get("LLM_FOLD12_TEXT_ONLY", "0")) == "1"
    vision_offload = os.environ.get("KOYORI_VISION_OFFLOAD", os.environ.get("LLM_FOLD12_VISION_OFFLOAD", "1")) != "0"
    host_embed = os.environ.get("KOYORI_HOST_EMBED", os.environ.get("LLM_FOLD12_HOST_EMBED", "0")) == "1"
    cpu_kv_enabled = bool(os.environ.get("KOYORI_CPU_KV_TOKENS") or os.environ.get("LLM_FOLD12_CPU_KV_TOKENS") or os.environ.get("CPU_KV_TOKENS"))
    skip_vision_vram = text_only or vision_offload

    assist_path, assist_kind = detect_assistant(model_dir, assistant_arg)
    est_bytes = _estimate_dir_vram_bytes(
        model_dir,
        tp,
        p12_enabled=p12_enabled,
        skip_vision=skip_vision_vram,
        host_embed=host_embed,
        is_assistant=False,
    )
    if assist_path:
        est_bytes += _estimate_dir_vram_bytes(
            Path(assist_path),
            tp,
            p12_enabled=p12_enabled,
            skip_vision=True,
            host_embed=False,
            is_assistant=True,
        )
    est_weight_gib = est_bytes / (1024 ** 3)

    derived = derive_runtime_params(
        total_gib=total_gib,
        min_free_gib=min_free_gib,
        est_weight_gib=est_weight_gib,
        hidden_size=hidden,
        dense_inter=dense_inter,
        moe_inter=moe_inter,
        num_experts=num_experts,
        top_k=top_k,
        tp=tp,
        has_swa=has_swa,
        assist_kind=assist_kind,
        cpu_kv_enabled=cpu_kv_enabled,
        req_max_conc=max_conc,
        req_chunk=chunk,
    )

    pack_parent = model_dir.parent / ".1cat-packs"
    suffix = "p12-mod" if (p12_enabled and (has_bf16_dense or has_bf16_moe or has_bf16_ple)) else "std"
    if assist_path and assist_kind == "dflash2":
        suffix += "-dflash2"
    pack_dir = pack_parent / f"{model_dir.name}-{suffix}-tp{tp}"

    features = [
        ("p12_dense", "on" if (p12_enabled and has_bf16_dense) else "off",
         "BF16 dense projections -> 12-bit lossless P12 (SM70 HMMA884)" if (p12_enabled and has_bf16_dense) else "no BF16 dense projections"),
        ("p12_moe", "on" if (p12_enabled and has_bf16_moe) else "off",
         "BF16 routed MoE -> dynamic dlopen libp12_moe.so (-25% VRAM)" if (p12_enabled and has_bf16_moe) else "not BF16 MoE"),
        ("p12_ple", "on" if (p12_enabled and has_bf16_ple) else ("tree" if has_ple else "off"),
         "BF16 PLE table -> lossless ple_ngram_p12.bin (0 VRAM, bit-exact)" if (p12_enabled and has_bf16_ple) else ("native FP8 PLE" if has_ple else "no PLE")),
        ("vision_offload", "on" if (vision_offload and not text_only) else ("skip" if text_only else "off"),
         "0-VRAM on-demand vision.1cw offload" if (vision_offload and not text_only) else ("text-only mode" if text_only else "resident vision tower")),
        ("live_kv_budget", "on", "unconditional live cudaMemGetInfo KV maximization"),
        ("swa_ring_kv", "on" if has_swa else "off", "sliding window attention detected" if has_swa else "no SWA layers"),
        ("assistant_spec", "on" if assist_path else "off",
         f"{assist_kind} ({Path(assist_path).name})" if assist_path else "no sibling assistant checkpoint"),
    ]

    return {
        "model": str(model_dir),
        "gpu_memory_util": derived["gpu_memory_util"],
        "pack_dir": str(pack_dir),
        "tp": tp,
        "cc": cc,
        "total_gib": round(total_gib, 2),
        "min_free_gib": round(min_free_gib, 2),
        "est_weight_gib": round(est_weight_gib, 2),
        "residual_gib": derived["residual_gib"],
        "act_kib_per_tok": derived["act_kib_per_tok"],
        "is_moe": is_moe,
        "has_bf16_dense": has_bf16_dense,
        "has_bf16_moe": has_bf16_moe,
        "has_bf16_ple": has_bf16_ple,
        "assistant_path": assist_path,
        "assistant_kind": assist_kind,
        "kv_codec": kv_codec,
        "max_concurrency": derived["max_concurrency"],
        "prefill_chunk": derived["prefill_chunk"],
        "features": features,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=0, help="Tensor parallel size (0 = auto-detect visible GPUs)")
    ap.add_argument("--assistant", default=None)
    ap.add_argument("--kv-codec", default="p12")
    ap.add_argument("--max-concurrency", type=int, default=None)
    ap.add_argument("--prefill-chunk", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    res = plan(Path(args.model), args.tp or None, args.assistant, args.kv_codec, args.max_concurrency, args.prefill_chunk)
    if args.json:
        print(json.dumps(res, indent=2))
        return

    print(
        f"[Koyori / 1CatRT MOD] model={Path(res['model']).name} tp={res['tp']} sm={res['cc']} "
        f"free={res['min_free_gib']} GiB/GPU weight~{res['est_weight_gib']} GiB residual~{res['residual_gib']} GiB "
        f"chunk={res['prefill_chunk']} conc={res['max_concurrency']} util={res['gpu_memory_util']}"
    )
    for name, status, note in res["features"]:
        print(f"[Koyori / 1CatRT MOD] {status:<4s} {name:<16s} {note}")
    print(f"[Koyori / 1CatRT MOD] pack_dir={res['pack_dir']}")


if __name__ == "__main__":
    main()
