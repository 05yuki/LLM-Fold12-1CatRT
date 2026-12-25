# Koyori-1CatRT

Dedicated lossless 12-bit BF16 (`p12`) MOD for [1CatRT](https://github.com/1CatAI/1CatRT), built on [Koyori](https://github.com/05yuki/koyori) (`FORMAT.md`).

Models stay unmodified BF16 Hugging Face checkpoints on disk; Koyori packs eligible dense/MoE/PLE weights into bit-exact 12-bit `p12` on the fly (`-0.0 -> +0.0` normalization, ~25% smaller VRAM footprint, zero calibration) and serves them with native SM70 Volta HMMA884 + MoE kernels, default BF16 block-exponent 12-bit KV cache (`KVD=p12`, `S1 + E4(rel) + M7`, synced to DFlash2), 1M host-mapped CPU KV overflow with HBM-prefix RadixCache eviction, Gemma 4 SWA Ring KV, and unconditional 0-VRAM on-demand `vision.1cw` offload (`KOYORI_VISION_OFFLOAD=1`, `TEXT_ONLY=0` by default). Note: `serve.sh` defaults to `KVD=p12` KV cache and FP16 SM70 compute (set `KVD=int8` to opt into 8-bit KV for larger HBM pools).

[Koyori Core](https://github.com/05yuki/koyori) · [Format Spec](https://github.com/05yuki/koyori/blob/main/FORMAT.md) · [Structure](#structure) · [Quick start](#quick-start) · [Results](#results--four-tesla-v100-sxm2-gpus-16-gb-each)

> [!NOTE]
> Looking for the **engine-agnostic core** — transparent PyTorch / Hugging Face MOD (`koyori.fold_model()`), native CUDA, Apple Silicon Metal/MPS (`torch.mps.compile_shader`), Vulkan WGSL, AVX2+OpenMP CPU packer, vLLM plugin, and AnTT formal proofs?
> Those live in **[05yuki/koyori](https://github.com/05yuki/koyori)**. This repository is the companion 1CatRT extension (same core/extension split as `yuzuri` / `yuzuri-deepseek-v4.1-flash-1017`).

## Structure

- [`1catrt_mod/1catrt_p12_mod.patch`](1catrt_mod/1catrt_p12_mod.patch) — minimal upstream hook patch against `1CatRT` base commit [`1catrt_mod/base_commit.txt`](1catrt_mod/base_commit.txt)
- [`1catrt_mod/overlay/`](1catrt_mod/overlay) — self-contained Koyori `p12` modules (SM70 `p12_gemm.cu`, `p12_hmma_loader.cuh`, `p12_kv_codec.cuh`, `paged_attn_prefill_d512_fold12.cuh`, `moe_p12_bridge.cu`, `p12_common.cuh`, `p12_moe_kernel.cuh`, `p12_pack.rs`, `p12_ffi.rs`, `vmm_fold12.rs`, `p12_linear.rs`, `cpu_kv_fold12.rs`, `swa_ring_fold12.rs`, `ple_p12.rs`)
- [`tools/plan_1catrt.py`](tools/plan_1catrt.py) — automatic VRAM / chunk / concurrency / speculative planner (zero manual overrides)
- [`tools/release_pass.sh`](tools/release_pass.sh) — automated 10-config release pass with AnTT/Rattle proof gate and cell-by-cell regression audit
- [`serve.sh`](serve.sh) — one-command auto-pack and serve launcher

## Quick start

Clone [Koyori](https://github.com/05yuki/koyori), this repository, and [1CatRT](https://github.com/1CatAI/1CatRT) as siblings, then apply and build:

```bash
git clone https://github.com/05yuki/koyori.git
git clone https://github.com/05yuki/koyori-1catrt.git
git clone https://github.com/1CatAI/1CatRT.git

cd koyori && git checkout "$(cat ../koyori-1catrt/1catrt_mod/koyori_commit.txt)" && cd ..
cd 1CatRT && git checkout "$(cat ../koyori-1catrt/1catrt_mod/base_commit.txt)"
../koyori-1catrt/1catrt_mod/apply.sh "$(pwd)"
cmake --build build -j && (cd crates && cargo build --release --bin onecat)
# See 1catrt_mod/README.md for full build prerequisites and flags.
```

Serve any unmodified BF16 checkpoint (add `CPU_KV_TOKENS=1048576` for 1M host-mapped CPU KV):

```bash
cd koyori-1catrt
MODEL=/path/to/hf-bf16-checkpoint ./serve.sh
```

## Results — Four Tesla V100-SXM2 GPUs (16 GB each)

Throughput is in tokens/s (measured at 200W GPU power limit with `temperature=0.0`, `KVD=p12` default BF16 block-exponent 12-bit KV cache, default 0-VRAM `vision.1cw` offload, 512 generated tokens per tier, 3-trial deterministic median for sub-30s tiers, and each model's speculative decoding head). Decode rates are short-prompt throughput after the first token. All seven models pack eligible BF16 weights bit-exactly into `p12` (`-0.0 -> +0.0`) with zero manual launch overrides.

| Model | Packed (GiB/GPU) | KV pool | Speculative | Decode | Prefill | Long decode |
|---|---:|---:|---|---:|---|---|
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 13.82 | 86.2K | MTP3 | 136.9 | 8,519 (4K) / 8,555 (16K) / 8,459 (64K) | 136.9 (16K) / 158.1 (64K) |
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (1M CPU KV) | 13.82 | 1,048.6K | MTP3 | 135.3 | 8,570 (16K) / 8,484 (64K) / 8,262 (128K) | 136.7 (16K) / 156.0 (64K) / 143.4 (128K) |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 10.88 | 356.9K | DFlash2-7 | 99.4 | 3,454 (4K) / 3,646 (16K) / 2,934 (64K) | 127.9 (16K) / 104.4 (64K) |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (1M CPU KV) | 10.88 | 1,048.6K | DFlash2-7 | 97.8 | 3,654 (16K) / 2,928 (64K) / 2,311 (128K) | 143.9 (16K) / 103.7 (64K) / 122.9 (128K) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 13.44 | 68.8K | MTP4 | 203.0 | 8,515 (4K) / 7,952 (16K) | 214.3 (16K) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (1M CPU KV) | 13.44 | 1,048.6K | MTP4 | 242.3 | 7,726 (16K) / 7,563 (64K) / 914 (128K) | 186.0 (16K) / 158.5 (64K) / 124.4 (128K) |
| [Qwen3.8-27B](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated) | 10.67 | 249.4K | MTP4 | 143.2 | 3,853 (4K) / 3,502 (16K) / 2,180 (64K) | 140.7 (16K) / 115.7 (64K) |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | 12.93 | 262.2K | MTP | 295.4 | 10,533 (4K) / 9,744 (16K) / 6,350 (64K) | 291.6 (16K) / 270.2 (64K) |
| [Gemma 4 31B-it](https://huggingface.co/google/gemma-4-31B-it) | 11.00 | 102.1K | Q-only MTP4 | 93.8 | 3,012 (4K) / 2,906 (16K) / 2,376 (64K) | 68.1 (16K) / 38.2 (64K) |
| [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | 9.68 | 480.0K | Q-only MTP4 | 219.5 | 11,535 (4K) / 11,384 (16K) / 9,252 (64K) | 174.0 (16K) / 115.2 (64K) |

### Checkpoints (Hugging Face)

- **NemoChonk-Nano-95B-A7B-Preview:** [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- **Muse-Glimmer-1.5-30B:** [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
- **Qwen4-35B-A3B:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Qwen3.8-27B (abliterated):** [huihui-ai/Huihui-Qwen3.8-27B-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated) (base: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B))
- **Qwen3.5-35B-A3B:** [Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- **Gemma 4 31B-it:** [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it)
- **Gemma 4 26B-A4B-it:** [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)

## License

The standalone MOD and overlay code in this repository is licensed under Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream [1CatRT](https://github.com/1CatAI/1CatRT) (`2ed3243cc` and later) is distributed under `MITNC-1.0` (non-commercial) with Apache-2.0 vLLM-derived portions; applying this MOD to a `1CatRT` tree produces a combined build governed by upstream `1CatRT`'s `MITNC-1.0` terms.
