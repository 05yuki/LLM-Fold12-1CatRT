# LLM-Fold12-1CatRT

Dedicated lossless 12-bit BF16 (`p12`) MOD for [1CatRT](https://github.com/1CatAI/1CatRT), built on the [LLM-Fold12](https://github.com/05yuki/LLM-Fold12) format (`FORMAT.md`).

Models stay unmodified BF16 Hugging Face checkpoints on disk; the MOD packs eligible dense/MoE/PLE weights into bit-exact 12-bit `p12` on the fly (`-0.0 -> +0.0` normalization, ~25% smaller VRAM footprint, zero calibration) and serves them with native SM70 Volta HMMA884 + MoE kernels, 1M host-mapped CPU KV overflow, Gemma 4 SWA Ring KV, and unconditional 0-VRAM on-demand `vision.1cw` offload (`LLM_FOLD12_VISION_OFFLOAD=1`, `TEXT_ONLY=0` by default). Note: `serve.sh` defaults to `KVD=int8` KV cache and FP16 SM70 compute.

[LLM-Fold12 Core](https://github.com/05yuki/LLM-Fold12) · [Format Spec](https://github.com/05yuki/LLM-Fold12/blob/main/FORMAT.md) · [Structure](#structure) · [Quick start](#quick-start) · [Results](#results--four-tesla-v100-sxm2-gpus-16-gb-each)

> [!NOTE]
> Looking for the **engine-agnostic core** — transparent PyTorch / Hugging Face MOD (`llm_fold12.fold_model()`), native CUDA, Apple Silicon Metal/MPS (`torch.mps.compile_shader`), Vulkan WGSL, AVX2+OpenMP CPU packer, vLLM plugin, and AnTT formal proofs?
> Those live in **[05yuki/LLM-Fold12](https://github.com/05yuki/LLM-Fold12)**. This repository is the companion 1CatRT extension (same core/extension split as `yuzuri` / `yuzuri-deepseek-v4.1-flash-1017`).

## Structure

- [`1catrt_mod/1catrt_p12_mod.patch`](1catrt_mod/1catrt_p12_mod.patch) — minimal upstream hook patch against `1CatRT` base commit [`1catrt_mod/base_commit.txt`](1catrt_mod/base_commit.txt)
- [`1catrt_mod/overlay/`](1catrt_mod/overlay) — self-contained Fold12 modules (SM70 `p12_gemm.cu`, `p12_hmma_loader.cuh`, `paged_attn_prefill_d512_fold12.cuh`, `moe_p12_bridge.cu`, `p12_pack.rs`, `p12_ffi.rs`, `vmm_fold12.rs`, `p12_linear.rs`, `cpu_kv_fold12.rs`, `swa_ring_fold12.rs`, `ple_p12.rs`)
- [`tools/plan_1catrt.py`](tools/plan_1catrt.py) — automatic VRAM / chunk / concurrency / speculative planner (zero manual overrides)
- [`tools/release_pass.sh`](tools/release_pass.sh) — automated 10-config release pass with AnTT/Rattle proof gate and cell-by-cell regression audit
- [`serve.sh`](serve.sh) — one-command auto-pack and serve launcher

## Quick start

Clone [LLM-Fold12](https://github.com/05yuki/LLM-Fold12), this repository, and [1CatRT](https://github.com/1CatAI/1CatRT) as siblings, then apply and build:

```bash
git clone https://github.com/05yuki/LLM-Fold12.git
git clone https://github.com/05yuki/LLM-Fold12-1CatRT.git
git clone https://github.com/1CatAI/1CatRT.git

cd LLM-Fold12 && git checkout "$(cat ../LLM-Fold12-1CatRT/1catrt_mod/fold12_commit.txt)" && cd ..
cd 1CatRT && git checkout "$(cat ../LLM-Fold12-1CatRT/1catrt_mod/base_commit.txt)"
../LLM-Fold12-1CatRT/1catrt_mod/apply.sh "$(pwd)"
cmake --build build -j && (cd crates && cargo build --release --bin onecat)
# See 1catrt_mod/README.md for full build prerequisites and flags.
```

Serve any unmodified BF16 checkpoint (add `CPU_KV_TOKENS=1048576` for 1M host-mapped CPU KV):

```bash
cd LLM-Fold12-1CatRT
MODEL=/path/to/hf-bf16-checkpoint ./serve.sh
```

## Results — Four Tesla V100-SXM2 GPUs (16 GB each)

Throughput is in tokens/s (measured at 200W GPU power limit with `temperature=0.0`, `KVD=int8`, `TEXT_ONLY=1`, 512 generated tokens per tier, and each model's speculative decoding head). Decode rates are short-prompt throughput after the first token. All seven models pack eligible BF16 weights bit-exactly into `p12` (`-0.0 -> +0.0`) with zero manual launch overrides.

| Model | Packed (GiB/GPU) | KV pool | Speculative | Decode | Prefill | Long decode |
|---|---:|---:|---|---:|---|---|
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 13.82 | 119.0K | MTP3 | 140.5 | 7,459 (4K) / 8,438 (16K) / 8,291 (64K) | 145.8 (16K) / 142.5 (64K) |
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (1M CPU KV) | 13.82 | 1,048.6K | MTP3 | 133.9 | 8,260 (16K) / 8,304 (64K) / 7,941 (128K) | 139.9 (16K) / 140.2 (64K) / 133.0 (128K) |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 10.88 | 312.8K | DFlash2-7 | 90.5 | 3,832 (4K) / 3,588 (16K) / 2,943 (64K) | 88.2 (64K) |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (1M CPU KV) | 10.88 | 1,048.6K | DFlash2-7 | 92.3 | 3,585 (16K) / 2,940 (64K) / 2,372 (128K) | 109.4 (64K) / 76.7 (128K) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 13.44 | 96.0K | MTP4 | 207.1 | 8,330 (4K) / 9,285 (16K) | 198.5 (16K) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (1M CPU KV) | 13.44 | 1,048.6K | MTP4 | 229.2 | 9,107 (16K) / 9,272 (64K) / 8,947 (128K) | 212.7 (16K) / 182.4 (64K) / 150.9 (128K) |
| [Qwen3.8-27B](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated) | 10.67 | 316.9K | MTP4 | 117.8 | 3,913 (4K) / 3,908 (16K) / 3,401 (64K) | 118.4 (64K) |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | 12.93 | 388.6K | MTP | 334.7 | 9,897 (4K) / 9,317 (16K) / 6,161 (64K) | 296.3 (64K) |
| [Gemma 4 31B-it](https://huggingface.co/google/gemma-4-31B-it) | 11.00 | 178.4K | Q-only MTP4 | 92.1 | 2,976 (4K) / 3,005 (16K) / 2,494 (64K) | 77.2 (16K) / 51.9 (64K) |
| [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | 9.68 | 749.0K | Q-only MTP4 | 234.3 | 11,970 (4K) / 11,379 (16K) / 9,575 (64K) | 191.9 (16K) / 140.8 (64K) |

### Checkpoints (Hugging Face)

- **NemoChonk-Nano-95B-A7B-Preview:** [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- **Muse-Glimmer-1.5-30B:** [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
- **Qwen4-35B-A3B:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Qwen3.8-27B (abliterated):** [huihui-ai/Huihui-Qwen3.8-27B-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated) (base: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B))
- **Qwen3.5-35B-A3B:** [Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- **Gemma 4 31B-it:** [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it)
- **Gemma 4 26B-A4B-it:** [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)

## License

Apache-2.0 — see [LICENSE](LICENSE).
