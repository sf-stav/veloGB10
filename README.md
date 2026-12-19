<p align="center">
  <img src="assets/veloengine_logo.png" alt="VeloEngine" width="480">
</p>

# VeloEngine (formerly known as veloGB10)

**A from-scratch Rust + CUDA inference engine for NVIDIA GB10 machines (DGX Spark and compatible OEM systems) — one box, or a cluster of up to eight, tensor-parallel over Velo-Fabric.**

One binary serves a hand-selected set of large language models — dense, MoE, hybrid GatedDeltaNet + GQA, and vision-language — from NVFP4/FP8 and EXL3 (ExLlamaV3 trellis) packs, with speculative decoding, prefix caching, and an OpenAI-compatible API. Every model family is ported, measured, and gated on real GB10 hardware before it ships.

---

## Quickstart

**Website & docs:** **[veloengine.ai](https://veloengine.ai)** — quickstart, guides, live docs, and **[full performance benchmarks](https://veloengine.ai/bench/)**.

**One-line binary installer** (aarch64 Linux, GB10 GPU; no build, no root):

```sh
curl -fsSL https://raw.githubusercontent.com/sf-stav/VeloEngine/main/install.sh | sh
```

Then serve a model (self-update later with `gb10_inference --update`):

```sh
gb10_inference --server --model-dir <model-dir> --port 9000
```

`--model-dir` takes a local directory or a Hugging Face repo id. Full walkthroughs per model family are in the **[usage guides](docs/usage-guides)**.

---

## Supported models & performance

All numbers are **directly measured** on GB10 clusters (DGX Spark, 128 GB unified LPDDR5x, Velo-Fabric 200GbE RoCEv2), labeled with pack and topology. Full per-topology tables: [docs/usage-guides/BEST_WAYS_TO_RUN.md](docs/usage-guides/BEST_WAYS_TO_RUN.md). Details and measurement conventions: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

| Model | Recommended pack | Decode (T=0 / sampled) | Long-ctx prefill / decode | Multi-user (sust / e2e) | Topologies |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **DeepSeek-V4.1-Flash** | EXL3 2.9 bpw + Engram | `141.5` / `149.3` tok/s | `6,864` / `51.4` (24K) · `5,485` / `81.6` (128K) | c=8: `313.4 / 253.9` | TP=1–8 |
| **DeepSeek-V4.1-Flash** | Stock native FP8/MXFP4 | `98.9` / `125.1` tok/s | `4,677` (TP=4) / `52.1` (24K) | c=4: `187.6 / 146.6` | TP=1–8 |
| **Naive-N0.5-Flash** (309B) | EXL3 3.5 bpw + FP8 draft | `114.6` / `134.1` tok/s | `1,982` / `80.4` (11K) | c=4: `184.0 / 175.9` | TP=1–8 |
| **Gemma 4 26B-A4B MoE** | RedHatAI NVFP4 + DFlash | `240.1` / `178.2` tok/s* | `12,308` / `193.7` (8K) | c=8: `1,106.5 / 1,007.1` | TP=1–8 |
| **Gemma 4 31B Dense** | RedHatAI NVFP4 + DFlash | `120.9` / `99.6` tok/s* | `2,803` / `58.9` (128K) | c=8: `579.7 / 517.9` | TP=1–8 |
| **Ling-3.2-Air** | ModelOpt NVFP4 + NextN v2 | `167.0` (`175.7` TP=8*) tok/s | `3,921` / `162.5` (13.3K) | c=32: `1,015.1 / 919.8` (DP2×TP4) | TP=1–8 |
| **Inkling-2-Mini** | NVFP4 + `DotH-DWarp-v1` | `168` med / `137.2–160.5` tok/s | `5,753` / `151.7` (13K) | c=4: `274.0` | TP=1–8 + Pool |
| **Inkling-2-Mini** | NVFP4 + stock DSpark | `208.9` / `162.7` tok/s | `7,869` / `157.2` (8K) | c=8: `647.2 / 534.7` | TP=1–8 + Pool |
| **Inkling-2-Small** (393 GB) | Stock native NVFP4/MXFP8 | `112.2` / `95.4` tok/s | `1,512` / `89.9` (495K) | c=16: `342.4 / 273.4` | TP=1–8 (+ EXL3) |
| **Qwen3.8-Flash-Next EXL3** | 3.05 bpw DotH-MTP | `127.7` / `113.5` tok/s | `4,209` PF (24K, TP=8) | c=8: `282.3 / 270.0` | TP=1–8 |
| **Qwen3.8-Flash-Next FP4-Local** | FP4-Local-DotH-MTP | `95.3` / `79.2` tok/s | `4,300` PF (24K, TP=8) | c=4: `136.3 / 105.6` | TP=1–8 |
| **Qwen3.8-27B** | NVFP4-FULL + DFlash2/MTP | `69.4–72.2` / `52.3–66.6` tok/s | `2,053` / `40.0` (8K) | c=8: `228.0 / 214.0` | TP=1–8 |
| **Kimi-K3.1-Pro** (2.8T) | VeloQ1-1.86bpw + DSpark-CHALICE | `32.2–45.6` / `80.3` c=8 (`T=1.0`) tok/s (TP=8) | `647–782` PF @ 64K, GPU MoonViT-V2 vision | c=8: `75.0–80.3` | TP=8 |
| **Amazon Ergo** (1.1T / 56.9B) | Asym-TFQ5 3.0bpw + SealKV K4V2 + Ergo-DSpark | `51.1` / `35–40.8` tok/s (TP=8) | `634–726` (23.6K–41.4K) / `36.4` | warm prefix: `10,682 eff` (564 ms TTFT) | TP=4–8 |
| **Qwen4-35B-A3B** | **VeloQ1-2.26bpw (25 GB, latest)** / Asym-TFQ5 ladder / FP8 / BF16 / RadixArk NVFP4 + DWarp-v2 | **`107–149` (TP=1 VeloQ1) / `235–304` (TP=8 `T=1.0`) tok/s** | 250K prefill `97.7 s` (`2,522` tok/s, NIAH PASS) · 32K TTFT `12.35 s` · `256K–1M` SealKV | c=8: `444–491` (TP=8) · c=4: `165–192` (TP=1) | TP=1–8 |
| **MiniCPM5-15B-A2.5B** | Asym-TFQ5-3.00bpw + DWarp-v1 | `612.3`–`682` / `368.7–621` tok/s (TP=8) | `2,093` (33K NIAH PASS) | c=32: `2,341.2` agg (DP4×TP2) | TP=1–8 + Pool |
| **RecursiveSI Flint-v1.1** | NVFP4 / Asym-TFQ5-3.0bpw + Flint-DFlash2 | `116.1` / `165.1 med / 184.9 peak` tok/s | — | — | TP=1–8 |
| **Qwen3.6-35B-A3B** | EXL3 3.5 bpw / NVFP4 + DFlash | `138.2` / `145.0` (EXL3) tok/s | `1,248` (2K NVFP4) | — | TP=1–8 |
| **Qwen3.5 family** (0.8B–122B) | NVFP4-MIXED | `270.7` (0.8B) – `46.1` (122B) tok/s | `504` (122B, 2K) | c=4: `706.4 / 582.8` (0.8B) | TP=1–8 |
| **Tencent Hy3** (295B-A21B) | NVFP4 (kv=q4) | `~25` tok/s | fits 256K ctx | — | TP=1–8 |

\* Gemma 4 and Ling-3.2-Air TP=8 rows were measured Nov 28–29, before the Dec 1 NVFP4-drafter optimizations; current builds are expected to equal or exceed these numbers.

**Also served:** drop-in Qwen3.5/3.6 packs (Ornith-1.5-122B, KAT-Coder-V2.5, VeriLoop-E2, Qwen3.6-27B) on the same engine. **Elastic pool:** `--exec-mode elastic-pool` runs multiple DP×TP replicas (e.g. DP2×TP4) behind one prefix-aware router.

---

## Usage guides

| Guide | Model family |
| :--- | :--- |
| [BEST_WAYS_TO_RUN.md](docs/usage-guides/BEST_WAYS_TO_RUN.md) | All families: recommended pack + topology at a glance |
| [DEEPSEEK_V41_FLASH_SETUP.md](docs/usage-guides/DEEPSEEK_V41_FLASH_SETUP.md) | DeepSeek-V4.1-Flash (EXL3 + stock native) |
| [GEMMA_4_SETUP.md](docs/usage-guides/GEMMA_4_SETUP.md) | Gemma 4 (26B-A4B MoE & 31B dense, NVFP4 & EXL3) |
| [LING_32_AIR_SETUP.md](docs/usage-guides/LING_32_AIR_SETUP.md) | Ling-3.2-Air (ModelOpt NVFP4, stock FP8) |
| [INKLING_2_MINI_SETUP.md](docs/usage-guides/INKLING_2_MINI_SETUP.md) | Inkling-2-Mini (26.4B, DWarp-v1 drafter) |
| [INKLING_2_SMALL_SETUP.md](docs/usage-guides/INKLING_2_SMALL_SETUP.md) | Inkling-2-Small (393 GB, 1M context) |
| [NAIVE_N0.5_FLASH_SETUP.md](docs/usage-guides/NAIVE_N0.5_FLASH_SETUP.md) | Naive-N0.5-Flash (309B MoE, EXL3) |
| [QWEN_38_FLASH_NEXT_SETUP.md](docs/usage-guides/QWEN_38_FLASH_NEXT_SETUP.md) | Qwen3.8-Flash-Next (EXL3 packs) |
| [QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md](docs/usage-guides/QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md) | Qwen3.8-Flash-Next (FP4-Local) |
| [QWEN_27B_SETUP.md](docs/usage-guides/QWEN_27B_SETUP.md) | Qwen3.8-27B (NVFP4 / FP8 / EXL3) |
| [QWEN_35_36_FAMILY_SETUP.md](docs/usage-guides/QWEN_35_36_FAMILY_SETUP.md) | Qwen3.5 / Qwen3.6 family + drop-in packs |
| [HY3_SETUP.md](docs/usage-guides/HY3_SETUP.md) | Tencent Hy3 (295B-A21B) |
| [QWEN4_35B_SETUP.md](docs/usage-guides/QWEN4_35B_SETUP.md) | Qwen4-35B-A3B (Asym-TFQ5, RadixArk NVFP4, DWarp/DFlash2/MTP) |
| [ERGO_SETUP.md](docs/usage-guides/ERGO_SETUP.md) | Amazon Ergo (1.1T, Asym-TFQ5 + SealKV + Ergo-DSpark) |
| [KIMI_K31_PRO_SETUP.md](docs/usage-guides/KIMI_K31_PRO_SETUP.md) | Kimi-K3.1-Pro (2.8T, EXL3 K2-MC/K6 + DSpark) |
| [MINICPM5_SETUP.md](docs/usage-guides/MINICPM5_SETUP.md) | MiniCPM5-15B-A2.5B (Asym-TFQ5 + DWarp-v1) |
| [FLINT_V11_SETUP.md](docs/usage-guides/FLINT_V11_SETUP.md) | RecursiveSI Flint-v1.1 (NVFP4 / Asym-TFQ5 + Flint-DFlash2) |
| [MANAGING_CACHE.md](docs/usage-guides/MANAGING_CACHE.md) | TP shard-cache management (`--cached-models-*`) |

More docs in [docs/](docs/): [PERFORMANCE.md](docs/PERFORMANCE.md) (full benchmark tables & conventions), [VELO_FABRIC.md](VELO_FABRIC.md) (multi-box transport), [OPERATIONS.md](docs/OPERATIONS.md), [KV_POOL.md](docs/KV_POOL.md), [VELO_FABRIC_BENCHMARKS.md](docs/VELO_FABRIC_BENCHMARKS.md), [README_ARCHIVE.md](docs/README_ARCHIVE.md) (the pre-overhaul README, kept for reference), and [CHANGELOG.md](CHANGELOG.md).

---

## Requirements

- 1–8× NVIDIA DGX Spark (GB10, sm_121a); multi-box TP uses the ConnectX-7 interconnect / Velo-Fabric
- Prebuilt release binary (recommended), or Rust + CUDA toolkit to build from source (`cargo build --release`)
- NVFP4/FP8- or EXL3-quantized model packs (links per family in the guides)

**Correctness gates are the contract:** greedy losslessness (SPRT-tested), batch invariance, distribution-exact stochastic sampling, and TP byte-identity must all be green for a build to ship.

**Status:** actively developed — see [CHANGELOG.md](CHANGELOG.md) for the latest release (v0.8.2) and [docs/README_ARCHIVE.md](docs/README_ARCHIVE.md) for roadmap notes. Pair it with [VeloBenchmark](https://velobenchmark.com) for point-and-click benchmarking of any OpenAI-compatible endpoint.

---

## Sponsorship & support

VeloEngine is a **one-man project by [Stav Katsoulis](https://github.com/sf-stav)** — kernels, scheduler, transport, gates, docs, and releases are all done in one person's limited time. Bug reports and well-formed issues are always free and welcome. If you need something specific and soon — a model port, a feature, tuning for your workload, TP beyond your current topology — **special work requests are taken on at a price**: open an issue describing the work and it will be quoted.

## Acknowledgements

Community contributions are credited per-release in [CREDITS.md](CREDITS.md) and [CHANGELOG.md](CHANGELOG.md).

- [`cudarc`](https://github.com/coreylowman/cudarc) — Rust CUDA driver-API bindings.
- Hugging Face `tokenizers` / `safetensors`; `minijinja`; `axum` + `tokio`.
- Alibaba's Qwen team, DeepSeek, Google, inclusionAI, Tencent, z-lab — the model families this engine serves.
- [`tool-eval-bench`](https://github.com/SeraphimSerapis/tool-eval-bench/) — the benchmark harness behind every number.
- NVIDIA — the DGX Spark.

## AI full disclosure

This software is developed with strong assistance from open source LLM models (GLM & Kimi) and with experienced software architect humans leading the technical direction, many ideas, testing, and extensive debugging over a long time. We say this openly because it shaped how the project was built. If you are not happy with AI-developed code, this software is not for you. This would also not exist without existing knowledge and source code written by hand by actual humans — see [docs/README_ARCHIVE.md](docs/README_ARCHIVE.md) for the full community acknowledgement.
