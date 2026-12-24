# LLM-Fold12-1CatRT

Dedicated lossless 12-bit BF16 (`p12`) MOD for [1CatRT](https://github.com/1CatAI/1CatRT), built on the [LLM-Fold12](https://github.com/05yuki/LLM-Fold12) format (`FORMAT.md`).

Models stay unmodified BF16 Hugging Face checkpoints on disk; the MOD packs eligible dense/MoE/PLE weights into bit-exact 12-bit `p12` on the fly (`-0.0 -> +0.0` normalization, ~25% smaller VRAM footprint, zero calibration) and serves them with native SM70 Volta HMMA884 + MoE kernels, default BF16 block-exponent 12-bit KV cache (`KVD=p12`, `S1 + E4(rel) + M7`, synced to DFlash2), 1M host-mapped CPU KV overflow, Gemma 4 SWA Ring KV, and unconditional 0-VRAM on-demand `vision.1cw` offload (`LLM_FOLD12_VISION_OFFLOAD=1`, `TEXT_ONLY=0` by default). Note: `serve.sh` defaults to `KVD=p12` KV cache and FP16 SM70 compute (set `KVD=int8` to opt into 8-bit KV for larger HBM pools).

[LLM-Fold12 Core](https://github.com/05yuki/LLM-Fold12) · [Format Spec](https://github.com/05yuki/LLM-Fold12/blob/main/FORMAT.md) · [Structure](#structure) · [Quick start](#quick-start) · [Results](#results--four-tesla-v100-sxm2-gpus-16-gb-each)

> [!NOTE]
> Looking for the **engine-agnostic core** — transparent PyTorch / Hugging Face MOD (`llm_fold12.fold_model()`), native CUDA, Apple Silicon Metal/MPS (`torch.mps.compile_shader`), Vulkan WGSL, AVX2+OpenMP CPU packer, vLLM plugin, and AnTT formal proofs?
> Those live in **[05yuki/LLM-Fold12](https://github.com/05yuki/LLM-Fold12)**. This repository is the companion 1CatRT extension (same core/extension split as `yuzuri` / `yuzuri-deepseek-v4.1-flash-1017`).

## Structure

- [`1catrt_mod/1catrt_p12_mod.patch`](1catrt_mod/1catrt_p12_mod.patch) — minimal upstream hook patch against `1CatRT` base commit [`1catrt_mod/base_commit.txt`](1catrt_mod/base_commit.txt)
- [`1catrt_mod/overlay/`](1catrt_mod/overlay) — self-contained Fold12 modules (SM70 `p12_gemm.cu`, `p12_hmma_loader.cuh`, `p12_kv_codec.cuh`, `paged_attn_prefill_d512_fold12.cuh`, `moe_p12_bridge.cu`, `p12_common.cuh`, `p12_moe_kernel.cuh`, `p12_pack.rs`, `p12_ffi.rs`, `vmm_fold12.rs`, `p12_linear.rs`, `cpu_kv_fold12.rs`, `swa_ring_fold12.rs`, `ple_p12.rs`)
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

Throughput is in tokens/s (measured at 200W GPU power limit with `temperature=0.0`, `KVD=p12` default BF16 block-exponent 12-bit KV cache, `TEXT_ONLY=1`, 512 generated tokens per tier, and each model's speculative decoding head). Decode rates are short-prompt throughput after the first token. All seven models pack eligible BF16 weights bit-exactly into `p12` (`-0.0 -> +0.0`) with zero manual launch overrides.

| Model | Packed (GiB/GPU) | KV pool | Speculative | Decode | Prefill | Long decode |
|---|---:|---:|---|---:|---|---|
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 13.82 | 89.2K | MTP3 | 136.1 | 7,558 (4K) / 8,299 (16K) / 8,145 (64K) | 126.2 (16K) / 149.0 (64K) |
| [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (1M CPU KV) | 13.82 | 1,048.6K | MTP3 | 135.2 | 8,118 (16K) / 8,181 (64K) / 7,795 (128K) | 132.3 (16K) / 146.0 (64K) / 140.2 (128K) |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 10.88 | 168.9K | DFlash2-7 | 99.4 | 3,815 (4K) / 3,523 (16K) / 2,849 (64K) | 106.9 (16K) / 102.0 (64K) |
| [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (1M CPU KV) | 10.88 | 1,048.6K | DFlash2-7 | 93.3 | 3,522 (16K) / 2,848 (64K) / 197 (128K) | 99.2 (16K) / 77.9 (64K) / 6.1 (128K) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 13.44 | 70.0K | MTP4 | 200.3 | 7,690 (4K) / 7,624 (16K) | 199.4 (16K) |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (1M CPU KV) | 13.44 | 1,048.6K | MTP4 | 212.6 | 7,312 (16K) / 7,233 (64K) / 904 (128K) | 166.0 (16K) / 163.3 (64K) / 122.3 (128K) |
| [Qwen3.8-27B](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated) | 10.67 | 212.3K | MTP4 | 130.1 | 3,848 (4K) / 3,401 (16K) / 2,198 (64K) | 140.8 (16K) / 102.1 (64K) |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | 12.93 | 263.7K | MTP | 294.9 | 10,647 (4K) / 9,913 (16K) / 6,440 (64K) | 281.0 (16K) / 215.8 (64K) |
| [Gemma 4 31B-it](https://huggingface.co/google/gemma-4-31B-it) | 11.00 | 102.1K | Q-only MTP4 | 93.2 | 2,828 (4K) / 2,875 (16K) / 2,403 (64K) | 68.6 (16K) / 36.5 (64K) |
| [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | 9.68 | 480.0K | Q-only MTP4 | 217.2 | 11,544 (4K) / 10,965 (16K) / 9,272 (64K) | 169.6 (16K) / 109.1 (64K) |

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
