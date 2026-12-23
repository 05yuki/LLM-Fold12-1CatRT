# LLM-Fold12-1CatRT

Dedicated lossless 12-bit BF16 (`p12`) MOD for [1CatRT](https://github.com/1CatAI/1CatRT), built on the [LLM-Fold12](https://github.com/05yuki/LLM-Fold12) format (`FORMAT.md`).

Models stay unmodified BF16 Hugging Face checkpoints on disk; the MOD packs eligible dense/MoE/PLE weights into bit-exact 12-bit `p12` on the fly (`-0.0 -> +0.0` normalization, ~25% smaller VRAM footprint, zero calibration) and serves them with native SM70 Volta HMMA884 + MoE kernels, 1M host-mapped CPU KV overflow, and Gemma 4 SWA Ring KV. Note: `serve.sh` defaults to `KVD=int8` KV cache, FP16 SM70 compute, and `TEXT_ONLY=1` (skipping vision towers unless `TEXT_ONLY=0`).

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

Throughput is in tokens/s (measured with `temperature=0.0`, `KVD=int8`, `TEXT_ONLY=1`, and each model's speculative decoding head). Decode rates are short-prompt throughput after the first token. All seven models pack eligible BF16 weights bit-exactly into `p12` (`-0.0 -> +0.0`) with zero manual launch overrides.

| Model | Packed (GiB/GPU) | KV pool | Speculative | Decode | Prefill | Long decode |
|---|---:|---:|---|---:|---|---|
| NemoChonk-Nano-95B-A7B-Preview | 13.82 | 125.6K | MTP3 | 150.5 | 7,631 (4K) / 8,557 (16K) / 10,467 (64K) | 169.7 (16K) |
| NemoChonk-Nano-95B-A7B-Preview (1M CPU KV) | 13.82 | 1,048.6K | MTP3 | 145.7 | 8,421 (16K) / 8,417 (64K) / 8,062 (128K) | 166.2 (16K) / 149.4 (64K) / 151.2 (128K) |
| Muse-Glimmer-1.5-30B | 10.88 | 312.8K | DFlash2-7 | 147.8 | 3,896 (4K) / 3,567 (16K) / 2,982 (64K) | 89.3 (64K) |
| Muse-Glimmer-1.5-30B (1M CPU KV) | 10.88 | 1,048.6K | DFlash2-7 | 90.6 | 3,601 (16K) / 2,914 (64K) / 2,315 (128K) | 85.0 (64K) / 65.0 (128K) |
| Qwen4-35B-A3B | 13.44 | 96.0K | MTP4 | 205.6 | 7,257 (4K) / 8,217 (16K) | 201.4 (16K) |
| Qwen4-35B-A3B (1M CPU KV) | 13.44 | 1,048.6K | MTP4 | 215.4 | 8,015 (16K) / 8,125 (64K) / 7,924 (128K) | 190.6 (16K) / 162.7 (64K) / 145.8 (128K) |
| Qwen3.8-27B | 10.67 | 316.9K | MTP4 | 121.8 | 3,839 (4K) / 3,912 (16K) / 3,428 (64K) | 115.1 (64K) |
| Qwen3.5-35B-A3B | 12.93 | 336.6K | MTP | 463.6 | 8,675 (4K) / 8,149 (16K) / 5,699 (64K) | 418.0 (64K) |
| Gemma 4 31B-it | 11.00 | 178.4K | Q-only MTP4 | 104.6 | 3,019 (4K) / 3,029 (16K) / 2,516 (64K) | 61.0 (16K) / 41.3 (64K) |
| Gemma 4 26B-A4B-it | 9.68 | 749.0K | Q-only MTP4 | 253.4 | 8,956 (4K) / 9,061 (16K) / 7,929 (64K) | 161.7 (16K) / 109.7 (64K) |

## License

Apache-2.0 — see [LICENSE](LICENSE).
