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
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 13.67 | 190.3K | MTP3 | 153.5 | 8,300 (4K) / 8,368 (16K) / 8,234 (64K) | 149.8 (16K) / 173.0 (64K) |
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (1M CPU KV) | 13.67 | 1,048.6K | MTP3 | 153.6 | 8,335 (16K) / 8,274 (64K) / 8,063 (128K) | 150.0 (16K) / 173.1 (64K) / 154.0 (128K) |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 10.88 | 356.9K | DFlash2-7 | 100.8 | 3,457 (4K) / 3,652 (16K) / 2,926 (64K) | 140.1 (16K) / 100.0 (64K) |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (1M CPU KV) | 10.88 | 1,048.6K | DFlash2-7 | 101.7 | 3,630 (16K) / 2,921 (64K) / 2,307 (128K) | 139.5 (16K) / 100.7 (64K) / 105.3 (128K) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 13.44 | 68.8K | MTP4 | 224.8 | 8,415 (4K) / 7,844 (16K) | 241.1 (16K) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (1M CPU KV) | 13.44 | 1,048.6K | MTP4 | 259.4 | 7,655 (16K) / 7,483 (64K) / 909 (128K) | 185.2 (16K) / 182.1 (64K) / 126.5 (128K) |
| [Qwen3.8-27B](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated) | 10.67 | 249.4K | MTP4 | 143.6 | 3,846 (4K) / 3,506 (16K) / 2,182 (64K) | 140.4 (16K) / 115.5 (64K) |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | 12.93 | 262.2K | MTP | 315.8 | 10,358 (4K) / 9,630 (16K) / 6,316 (64K) | 309.9 (16K) / 283.2 (64K) |
| [Gemma 4 31B-it](https://huggingface.co/google/gemma-4-31B-it) | 11.00 | 102.1K | Q-only MTP4 | 96.1 | 3,029 (4K) / 2,906 (16K) / 2,384 (64K) | 68.7 (16K) / 38.4 (64K) |
| [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | 9.68 | 480.0K | Q-only MTP4 | 228.8 | 11,341 (4K) / 11,226 (16K) / 9,171 (64K) | 176.8 (16K) / 116.0 (64K) |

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
