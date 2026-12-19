# Best ways to run — all supported models & recommended recipes

Copy-paste launch recipes and verified Hugging Face sources for **every model family and target + drafter combination** supported on **VeloEngine** (`gb10_inference`, single self-contained static binary — no external `src/ptx/` folder needed).

---

## Complete Model Setup Index

| Model Family | Recommended Sources (Verified Public on Hugging Face) | Supported Topologies | Detailed Setup Guide |
| :--- | :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash** *(EXL3 + Engram & Stock Native FP8/MXFP4)* | [doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram](https://huggingface.co/doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram) · [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | TP=2/3/4/6/8 (EXL3) · TP=3/4/6/8 (Native) | [DEEPSEEK_V41_FLASH_SETUP.md](DEEPSEEK_V41_FLASH_SETUP.md) |
| **Qwen4-35B-A3B** *(`VeloQ1-2.26bpw`, `Asym-TFQ5` 5-Tier Ladder, Stock `FP8`, Stock `BF16` & `RadixArk` NVFP4 + `DotH-DWarp-v2` / `DFlash2` / Native `MTP`)* | [**doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw**](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw) (`25 GB`, **Latest**) · [doth4580/Qwen4-35B-A3B-Asym-TFQ5-3.00bpw](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-3.00bpw) · [4.00bpw](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-4.00bpw) · [3.33bpw](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-3.33bpw) · [2.67bpw](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-2.67bpw) · [2.33bpw](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-2.33bpw) · [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [**doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4**](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4) · [BF16](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2) · [Dflash2-NVFP4](https://huggingface.co/doth4580/Qwen4-35B-A3B-Dflash2-NVFP4) | **TP=1 (`107–149` VeloQ1 / `113–145` TFQ5 / `48–50` FP8 / `32–37` BF16 `T=1.0`, `256K`–`1M` SealKV), TP=2/3/4/6 (`158–206` `c=1`, `309` `c=4` VeloQ1 `TP=4`), TP=8 (`235–304` `c=1`, `266–276` `c=4`, `444–491` `c=8`)** | [QWEN4_35B_SETUP.md](QWEN4_35B_SETUP.md) |
| **Qwen3.8-Flash-Next EXL3** *(+ DotH-MTP / HermiHg-MTP / Lygodactylus)* | [doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP) · [4.05bpw-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-4.05bpw-DotH-MTP) | TP=1, TP=2, TP=4, TP=6, TP=8 | [QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md) |
| **Qwen3.8-Flash-Next FP4-Local** *(+ DotH-MTP Sidecar)* | [doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP) · [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | TP=1, TP=2, TP=4, TP=6, TP=8 | [QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md](QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md) |
| **Qwen3.8-27B** *(NVFP4 / FP8 / EXL3 + DFlash 2)* | [doth4580/Qwen3.8-27B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.8-27B-NVFP4-FULL) · [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) + [doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED) | TP=1, TP=2, TP=4 | [QWEN_27B_SETUP.md](QWEN_27B_SETUP.md) |
| **Qwen3.5 / Qwen3.6 & Drop-Ins** *(35B-A3B + DFlash, 122B, Ornith, KAT-Coder, VeriLoop)* | [doth4580/Qwen3.6-35B-A3B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.6-35B-A3B-NVFP4-FULL) + [z-lab/Qwen3.6-35B-A3B-DFlash](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash) · [Qwen3.5-0.8B..122B](https://huggingface.co/doth4580) | TP=1, TP=2, TP=4 | [QWEN_35_36_FAMILY_SETUP.md](QWEN_35_36_FAMILY_SETUP.md) |
| **Inkling-2-Mini (+ DotH-DWarp-v1)** *(Preview)* | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) + [doth4580/Inkling-2-Mini-DotH-DWarp-v1](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1) | TP=1, TP=2, TP=3, TP=4, TP=6, TP=8 | [INKLING_2_MINI_SETUP.md](INKLING_2_MINI_SETUP.md) |
| **Inkling-2-Small** *(`VeloQ1 2.00 bpw` + Bundled 5L/8-tap MTP + 23L Vision)* | [**doth4580/Inkling-2-Small-VeloQ1-2.00bpw**](https://huggingface.co/doth4580/Inkling-2-Small-VeloQ1-2.00bpw) (`154 GiB`) | **TP=2 (`48.5` `T=0` / `35.7` `T=0.85` / `63.5` `m=4`, `256K` FP8 KV), TP=3/4/6, TP=8 (`94.6` `T=0` / `88.3` `T=0.85` / `115.7` math / `266` `m=8`, `320K` FP16 KV)** | [INKLING_2_SMALL_SETUP.md](INKLING_2_SMALL_SETUP.md) |
| **Google Gemma 4** *(31B NVFP4/EXL3 & 26B-A4B MoE + DFlash / DFlash2, Preview)* | [RedHatAI/gemma-4-31B-it-NVFP4](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4) + [z-lab/gemma-4-31B-it-DFlash](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash) · [RedHatAI/gemma-4-26B-A4B-it-NVFP4](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4) + [z-lab/gemma-4-26B-A4B-it-DFlash](https://huggingface.co/z-lab/gemma-4-26B-A4B-it-DFlash) | TP=1, TP=2, TP=3, TP=4, TP=6, TP=8 | [GEMMA_4_SETUP.md](GEMMA_4_SETUP.md) |
| **Ling-3.2-Air** *(NVFP4 & Stock FP8, Preview)* | [timbuksu/Ling-3.2-Air-NVFP4](https://huggingface.co/timbuksu/Ling-3.2-Air-NVFP4) · [inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) | TP=1..8 (NVFP4) · TP=2..8 (FP8) | [LING_32_AIR_SETUP.md](LING_32_AIR_SETUP.md) |
| **Naive-N0.5-Flash EXL3 (+ FP8 Draft)** *(Preview)* | [doth4580/Naive-N0.5-Flash-EXL3-3.5bpw](https://huggingface.co/doth4580/Naive-N0.5-Flash-EXL3-3.5bpw) + [NaiveAI/Naive-N0.5-Flash-FP8-Draft](https://huggingface.co/NaiveAI/Naive-N0.5-Flash-FP8-Draft) | TP=2, TP=3, TP=4, TP=6, TP=8 | [NAIVE_N0.5_FLASH_SETUP.md](NAIVE_N0.5_FLASH_SETUP.md) |
| **Tencent Hy3 (295B-A21B NVFP4)** *(Preview)* | [doth4580/Tencent-Hy3-295B-A21B-NVFP4](https://huggingface.co/doth4580/Tencent-Hy3-295B-A21B-NVFP4) | TP=2 | [HY3_SETUP.md](HY3_SETUP.md) |
| **Amazon Ergo (1.1T / 56.9B `Asym-TFQ5` + `SealKV` & MXFP4 MoE + Ergo-DSpark)** | [doth4580/Ergo-Asym-TFQ5-3.0bpw](https://huggingface.co/doth4580/Ergo-Asym-TFQ5-3.0bpw) (`426.4 GiB`, **Recommended**) · [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) (`626 GB`) + [Amazon-FMR/Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark) | **TP=8 (`35–51 tok/s`, `634–726 pf_tok/s`, `131K` SealKV), TP=6 (`29–35 tok/s`), TP=4 (`20–27 tok/s`)** · TP=1 (4L Slice) | [ERGO_SETUP.md](ERGO_SETUP.md) |
| **RecursiveSI Flint 1.1 (39.8B-A2.5B `Asym-TFQ5`, `NVFP4`, `Bf12` + `Flint-DFlash2`)** | [doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw](https://huggingface.co/doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw) (`15.95 GB` hybrid / `17.47 GB` `bf12`, **Recommended**) · [RecursiveSI/flint-v1.1-nvfp4](https://huggingface.co/RecursiveSI/flint-v1.1-nvfp4) · [RecursiveSI/flint-v1.1](https://huggingface.co/RecursiveSI/flint-v1.1) + [incoai/Flint-DFlash2](https://huggingface.co/incoai/Flint-DFlash2) | **TP=1 (`161–185 tok/s` math `T=1.0`, `256` `B=4`, `581` `COPYPF+DF2`), TP=2, TP=3, TP=4, TP=6, TP=8** | [FLINT_V11_SETUP.md](FLINT_V11_SETUP.md) |
| **MiniCPM5-15B-A2.5B (`Asym-TFQ5-3.00bpw` & `BF16` + `SealKV 512K` + `DotH-DWarp-v1`)** | [doth4580/MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw](https://huggingface.co/doth4580/MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw) (`8.01 GB`, **Recommended**) · [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) + [doth4580/MiniCPM5-15B-A2.5B-DotH-DWarp-v1](https://huggingface.co/doth4580/MiniCPM5-15B-A2.5B-DotH-DWarp-v1) | **TP=1 (`357 tok/s` `T=1.0`, `775` `c=32`), TP=2/3/4/6, TP=8 (`682 tok/s` math / `473` think / `1,366` `c=32`), 8-Box Elastic Pool (`2,351 tok/s` `c=32`)** | [MINICPM5_SETUP.md](MINICPM5_SETUP.md) |
| **Kimi-K3.1-Pro (~2.8T `VeloQ1-1.86bpw` + `KDA` + `DSA` + `MoonViT-V2` + `DSpark-CHALICE-NVFP4`)** | [**doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw**](https://huggingface.co/doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw) (`665.4 GiB`) + [**doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4**](https://huggingface.co/doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4) (`1.52 GiB`) | **TP=8 (`733–782 pf_tok/s`, `647` @ `64K`, `32.2–45.6` solo `T=1.0`, `58.7` `c=4`, `80.3`/`75.0 T=1.0` `c=8`, `256K` ctx / `64K` out, GPU `MoonViT-V2` `601 ms` 1080p)** | [KIMI_K31_PRO_SETUP.md](KIMI_K31_PRO_SETUP.md) |

---

## Before You Start

1. **Single static binary on every machine:** Copy the exact same `gb10_inference` binary to the head and every peer node. No separate `src/ptx/` folder is needed.
2. **Start peer nodes once (multi-node only):**
   ```bash
   ./gb10_inference --node --port 29500
   ```
3. **Download models on the head only:** Use `hf download <repo> --local-dir ./<folder>`. You never copy models or drafters to peer nodes — the head ships each rank's required shards automatically into `~/.cache/gb10_tp` (see [MANAGING_CACHE.md](MANAGING_CACHE.md)).
4. **Replace `192.0.2.x` example IPs** with your own peer node addresses.

---

## Special Highlight: `Inkling-2-Mini` + Our Custom `DotH-DWarp-v1` Drafter

[`doth4580/Inkling-2-Mini-DotH-DWarp-v1`](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1) is our own open-weights, hardware-co-designed 419M-parameter speculative drafter trained specifically for `thinkingmachines/Inkling-2-Mini` on the **DWarp** framework. Using a 4-layer hybrid SWA+Global block-diffusion backbone (`B = 16`, up to 15 parallel draft tokens/pass) wrapped in `DynConv2`, a 32 KB L1-resident Top-64 Markov shortlist, plausibility-gated Carry-Over Edit (`q >= 0.05`), and a pre-quantized `4/6-MSE` NVFP4 backbone (`dwarp_nvfp4.safetensors`, auto-selected by default), it remains **100% mathematically lossless** under exact target verification while lifting median decode by **+29.6% to +37.7%** across TP=1/2/4 and eliminating creative-prose acceptance collapse. See the [**DWarp-v1 Hugging Face model card**](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1) and [INKLING_2_MINI_SETUP.md](INKLING_2_MINI_SETUP.md) for full details.

```bash
# TP=1 (single box, ~73.6 tok/s median)
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Mini \
  --spec-source dwarp --draft-dir ./Inkling-2-Mini-DotH-DWarp-v1 \
  --max-batch 8 --max-seq-len 65536 --inkling2-expert-act native \
  --prefix-cache on --thermal-guard off

# TP=4 (head + 3 nodes, ~168 tok/s median / 233 tok/s c=4)
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Mini \
  --spec-source dwarp --draft-dir ./Inkling-2-Mini-DotH-DWarp-v1 \
  --max-batch 8 --max-seq-len 65536 --inkling2-expert-act native \
  --prefix-cache on --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --thermal-guard off
```

---

## Quick-Start Launch Recipes

### DeepSeek-V4.1-Flash (EXL3 2.9 bpw + Engram — TP=4 / TP=8)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --max-batch 8 --max-seq-len 1048576 --max-tokens 131072 \
  --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```
*(For Stock Native `deepseek-ai/DeepSeek-V4.1-Flash-1017` at TP=3/4/6/8, point `--model-dir` at `./DeepSeek-V4.1-Flash-1017`; see [DEEPSEEK_V41_FLASH_SETUP.md](DEEPSEEK_V41_FLASH_SETUP.md).)*

### Qwen4-35B-A3B (`VeloQ1-2.26bpw`, `Asym-TFQ5` 3.00–4.00 bpw, Stock `FP8`, Stock `BF16` & `RadixArk` NVFP4 + `DotH-DWarp-v2` — ALL 6 Worlds: TP=1 / 2 / 3 / 4 / 6 / 8)

```bash
# Recommended: Download latest VeloQ1-2.26bpw (25 GB) + pre-baked DotH-DWarp-v2-NVFP4 (448 MiB)
hf download doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw --local-dir ./Qwen4-35B-A3B-VeloQ1-2.26bpw
hf download doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 --local-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4

# TP=1 latest VeloQ1-2.26bpw (107-149 tok/s T=1.0, 170.7 c=4, 256K ctx / 64K output)
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen4-35B-A3B-VeloQ1-2.26bpw \
  --spec-source dwarp --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --kv-cache k8v4 --dense-dtype auto --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --prefix-pool-gb 32 --thermal-guard off

# TP=8 latest VeloQ1-2.26bpw (1.47 GB/rank MoE, full 256K prompt + 64K output simultaneously)
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen4-35B-A3B-VeloQ1-2.26bpw \
  --spec-source dwarp --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --tp 8 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --kv-cache k8v4 --dense-dtype auto --max-batch 8 --max-seq-len 327680 --max-tokens 65536 \
  --prefix-cache on --prefix-pool-gb 32 --thermal-guard off

# Alternative: TP=1 Asym-TFQ5-3.00bpw (112.6 Macro / 133-145 c=2..4 T=1.0, 2.06K QSA prefill, PrefixPool + df2_carry auto-ON)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --kv-cache k8v4 --max-batch 8 --max-seq-len 65536 --max-tokens 16384 \
  --prefix-cache on --prefix-pool-gb 32 --thermal-guard off

# TP=1 Stock FP8 (60.2 GB — 47.9 tok/s T=1.0 / 50.0 T=0.0, 84.9 agg c=4, 100% GPU-resident + CUDA graphs, kv=bf16)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-FP8 \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2 \
  --kv-cache bf16 --max-batch 4 --max-seq-len 131072 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off

# TP=1 Stock BF16 (113.7 GB — 36.7 tok/s T=1.0 / 32.4 T=0.0, 58.8 agg c=4; auto-stages PLE to local NVMe if on NAS)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2 \
  --ple-offload ssd --kv-cache bf16 --max-batch 4 --max-seq-len 131072 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off

# TP=4 Stock FP8 (101.1 tok/s T=1.0, 162.6 agg c=4) or Stock BF16 (72.6 T=1.0 / 85.7 T=0.0, 112.1 agg c=4, GPU-resident PLE + graphs!)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-FP8 \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache bf16 --max-batch 4 --max-seq-len 131072 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off

# TP=1 single-box 256K x 16 lanes (or 1M x 6-12 sessions) with optional SealKV (--kv-cache sealkv / sealkv-k2v2)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --max-batch 16 --max-seq-len 262144 --kv-cache sealkv --max-tokens 32768 \
  --prefix-cache on --thermal-guard off

# TP=4 mid-cluster sweet spot (206.2 Macro / 270 math T=1.0, 256+ c=4, 405 c=8)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --max-batch 8 --max-seq-len 131072 --kv-cache k8v4 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off

# TP=8 peak cluster speed (235-304 c=1 T=1.0, 266-276 c=4 packed DWarp, 444-491 c=8, 3.70K QSA prefill, 0.40 ms PrefixPool)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-4.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --tp 8 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --max-batch 8 --max-seq-len 131072 --kv-cache k8v4 --max-tokens 32768 \
  --prefix-cache on --prefix-pool-gb 32 --thermal-guard off
```
*(Swap `--model-dir` to `4.00bpw` / `3.33bpw` / `2.67bpw` / `2.33bpw`, `./Qwen4-35B-A3B-NVFP4` (`261 tok/s` `c=1` / `455` `c=8` on TP=8), swap `--draft-dir` to `./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4` (auto-enables Waves 1–4: auto `--df2-carry on` + per-slot ring bank + persistent cross-slot GPU `PrefixPool` (`--prefix-pool-gb 32` default; `0.40–0.64 ms` restore with `df2_carry=true` across `> max_batch` sessions), quant/KV-aware online-calibrated `conf_head` Adaptive Verify Depth, Dual-Block `B=8`/`B=16` + tiny `B=4` packed graphs, real Pass-2 `B=4` Pivot-Tree, shortlist-gated `--df2-edit auto`, CUDA-graphed concurrent packed multi-lane DWarp `b=2..4` (`133–145 tok/s` TP=1 / `226–276 tok/s` TP=8 at `T=1.0`), seamless DWarp survival across `c >= 5` bursts (`0` MTP fallbacks), and zero-alloc TFQ5 prefill + Tensor-Core QSA (`2.06K tok/s` TP=1 / `3.70K tok/s` TP=8 up to 31K context) — hitting **`112.6`/`116.7 tok/s`** TP=1, **`206.2 tok/s`** TP=4, **`234.8–242.7` `T=1.0` / `252.8` `T=0.0`** TP=8 on `3.00bpw`, plus **`196.1` Macro / `331.4` `lctx`** on TP=8 `4.00bpw` `T=1.0`, and up to **`477.7 tok/s`** TP=8 / **`227.7 tok/s`** TP=1 on verbatim code edits with opt-in `--copy-span on`!), pass `--spec-source dflash2-rq` (`299.9 tok/s` `T=1.0` on TP=8), or omit `--draft-dir` to use bundled Native `MTP.0`; TP=2 / TP=3 / TP=6 use the exact same flags — see [QWEN4_35B_SETUP.md](QWEN4_35B_SETUP.md) for all 6 worlds.)*

### Qwen3.8-Flash-Next EXL3 3.05 bpw + DotH-MTP (TP=1 / TP=4)

```bash
# TP=4 sweet spot (~127.7 tok/s greedy / 191.3 tok/s c=4)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --thermal-guard off
```
*(For FP4-Local, swap `--model-dir` to `./Qwen3.8-Flash-Next-FP4-Local-DotH-MTP`; see [QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md](QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md).)*

### Gemma 4 31B-it NVFP4 + DFlash (TP=1 / TP=8)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./gemma-4-31B-it-NVFP4 \
  --draft-dir ./gemma-4-31B-it-DFlash \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```
*(Works identically for **Gemma 4 26B-A4B-it MoE** with `./gemma-4-26B-A4B-it-NVFP4` + `./gemma-4-26B-A4B-it-DFlash`, reaching `240 tok/s` greedy and `1,106 tok/s` c=8 at TP=8!)*

### Ling-3.2-Air NVFP4 + Bundled NextN/MTP v2 (TP=1 / TP=8)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Ling-3.2-Air-NVFP4 \
  --max-batch 16 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

### Inkling-2-Small `VeloQ1 2.00 bpw` (TP=2 & TP=8 — `154 GiB`, bundled 5L/8-tap MTP, 23L Vision, up to 1M ctx)

```bash
# TP=8 peak speed (40-50 GiB/box, 70-81 GiB free, 94.6 T=0 / 88.3 T=0.85 / 115.7 math / 266 c=8, 320K full FP16 KV)
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Inkling-2-Small-VeloQ1-2.00bpw \
  --max-batch 8 --max-seq-len 327680 --max-tokens 65536 \
  --mtp auto --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off

# TP=2 minimum 2-box footprint (48.5 T=0 / 35.7 T=0.85 / 63.5 m=4, 256K auto FP8 KV, unlocks DP4xTP2)
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Inkling-2-Small-VeloQ1-2.00bpw \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --mtp auto --prefix-cache on --tp 2 \
  --nodes 192.0.2.12:29500 \
  --thermal-guard off
```

### Naive-N0.5-Flash EXL3 3.5 bpw + FP8 Draft (TP=4 / TP=8)

```bash
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Naive-N0.5-Flash-EXL3-3.5bpw \
  --draft-dir ./Naive-N0.5-Flash-FP8-Draft \
  --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --max-seq-len 262144 --max-batch 4 --max-tokens 65536 \
  --prefix-cache on --thermal-guard off
```

### Qwen3.8-27B NVFP4 + DFlash 2 (TP=1 / TP=2 / TP=4)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-27B-NVFP4-FULL \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache k8v8 --max-seq-len 262144 --max-batch 1 --max-tokens 65536 \
  --prefix-cache on --default-presence-penalty 0.0 \
  --mtp auto --fp8-prefill on --reasoning-effort low \
  --df2-block 16 --df2-round-shard on \
  --spec-source dflash2 --draft-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED
```
*(For official `Qwen/Qwen3.8-27B-FP8`, use `--model-dir ./Qwen3.8-27B-FP8` and `--df2-round-shard off`.)*

### Qwen3.6-35B-A3B NVFP4 + DFlash (TP=1 / TP=2 / TP=4)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.6-35B-A3B-NVFP4-FULL \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache k8v8 --fp8-prefill off \
  --max-seq-len 262144 --max-batch 1 --max-tokens 65536 \
  --default-presence-penalty 0.0 --prefix-cache on --mtp auto \
  --df2-block 16 --df2-round-shard on \
  --spec-source dflash --draft-dir ./Qwen3.6-35B-A3B-DFlash
```

### Amazon Ergo (`doth4580/Ergo-Asym-TFQ5-3.0bpw` + `SealKV` & Stock `Amazon-FMR/Ergo` + `Ergo-DSpark` — `TP=8` / `TP=6` / `TP=4`!)

```bash
# TP=8 recommended — doth4580/Ergo-Asym-TFQ5-3.0bpw + 131K SealKvK4V2 (35-40 tok/s @ T=0.7, 40.8 tok/s @ T=0.6+pen, 51.1 tok/s greedy, 634-726 pf_tok/s!)
./gb10_inference --server --port 9000 \
  --model-dir ./Ergo-Asym-TFQ5-3.0bpw \
  --ergo-draft ./Ergo-dspark \
  --ergo-moe-layout ep --ergo-ep-mirror 20 \
  --ergo-dense-dtype nvfp4 --ergo-head-dtype auto \
  --ergo-kv-dtype sealkv-k4v2 --ergo-spectr on --ergo-tree-budget 7 \
  --ergo-draft-dtype nvfp4 --ergo-draft-head auto --ergo-draft-tau 0.30 \
  --max-seq-len 131072 --tp 8 \
  --nodes 192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard on

# TP=6 serve — doth4580/Ergo-Asym-TFQ5-3.0bpw + 64K SealKvK4V2 (34-35 tok/s live HTTP @ T=0.7)
./gb10_inference --server --port 9000 \
  --model-dir ./Ergo-Asym-TFQ5-3.0bpw \
  --ergo-draft ./Ergo-dspark \
  --ergo-moe-layout ep --ergo-ep-mirror 16 \
  --ergo-dense-dtype nvfp4 --ergo-head-dtype auto \
  --ergo-kv-dtype sealkv-k4v2 --ergo-spectr on --ergo-tree-budget 7 \
  --ergo-draft-dtype nvfp4 --ergo-draft-head auto --ergo-draft-tau 0.30 \
  --max-seq-len 65536 --tp 6 \
  --nodes 192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.16:29500 \
  --thermal-guard on

# TP=8 / TP=6 — Stock 626 GB MXFP4 (34-40 tok/s @ TP=8; 29-33 tok/s @ TP=6)
./gb10_inference --server --port 9000 \
  --model-dir ./Ergo \
  --ergo-draft ./Ergo-dspark \
  --ergo-moe-layout inner-tp \
  --ergo-dense-dtype nvfp4 --ergo-head-dtype auto \
  --ergo-kv-dtype sealkv-k4v2 --ergo-spectr off --ergo-draft-head auto --ergo-draft-tau 0.30 \
  --max-seq-len 65536 --tp 8 \
  --nodes 192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard on
```
*(Swap `--ergo-dense-dtype nvfp4 --ergo-head-dtype auto` to `--ergo-dense-dtype bf12` for **100% lossless dense precision**; see [ERGO_SETUP.md](ERGO_SETUP.md) for `TP=4` 4-box `Ergo-Asym-TFQ5-3.0bpw` (`27.0 tok/s` greedy / `20+ tok/s` `T=0.7` / `399+ pf_tok/s`), `sealkv-k2v2` ultra-compact KV, and Stock MXFP4 `TP=6` recipes.)*

### RecursiveSI Flint 1.1 (`Asym-TFQ5-3.0bpw` & `NVFP4` + `Flint-DFlash2` — TP=1 / 2 / 3 / 4 / 6 / 8)

```bash
# TP=1 fastest high-quality sweet spot (15.95 GB + 0.33 GB DF2, -36.7% KL vs NVFP4; 161 tok/s math, 256 B=4, 581 COPYPF)
./gb10_inference --server --port 9000 \
  --model-dir ./Flint-v1.1-Asym-TFQ5-3.0bpw \
  --flint-stock-weights nvfp4 \
  --draft-dir ./Flint-DFlash2 \
  --flint-df2-weights nvfp4 \
  --max-batch 8 --max-seq-len 32768 --max-tokens 16384 \
  --prefix-cache on --json-schema-enforce on --thermal-guard off
```
*(Omit `--flint-stock-weights nvfp4` for exact 0-ULP `Bf12` non-MoE trunk, swap `--model-dir` to `./flint-v1.1-nvfp4` or `./flint-v1.1`, or add `--tp 4|8 --nodes ...` for multi-node — see [FLINT_V11_SETUP.md](FLINT_V11_SETUP.md).)*

### MiniCPM5-15B-A2.5B (`Asym-TFQ5-3.00bpw` + `SealKV 512K` + `DotH-DWarp-v1` — TP=1..8 & 8-Box Elastic Pool)

```bash
# TP=8 fastest single-lane (682 tok/s math T=0.7, 621 T=1.0, 473 think, 1,366 c=32)
./gb10_inference --server --port 9000 \
  --model-dir ./MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw \
  --draft-dir ./MiniCPM5-15B-A2.5B-DotH-DWarp-v1 \
  --tp 8 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --minicpm5-dense-dtype fp8 --minicpm5-kv-dtype sealkv-k4v2 --minicpm5-moe-layout dyn-ep \
  --max-batch 32 --max-seq-len 131072 --thermal-guard off

# 8-box DP4xTP2 Elastic Pool peak multi-user (2,341 tok/s agg c=32 @ 94.2 tok/s/lane!)
./gb10_inference --server --port 9000 \
  --exec-mode elastic-pool --pool-tp 2 \
  --model-dir ./MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw \
  --draft-dir ./MiniCPM5-15B-A2.5B-DotH-DWarp-v1 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --minicpm5-dense-dtype fp8 --minicpm5-kv-dtype sealkv-k4v2 --minicpm5-moe-layout dyn-ep \
  --max-batch 32 --max-seq-len 65536 --thermal-guard off
```
*(Runs on a single GB10 at `357 tok/s` `T=1.0` / `775 tok/s` `c=32` / up to `512K` SealKV by omitting `--tp` and `--nodes` — see [MINICPM5_SETUP.md](MINICPM5_SETUP.md).)*

### Kimi-K3.1-Pro (~2.8T `VeloQ1-1.86bpw` + `nvfp4-mla` / `BF12` KV + `DSpark-CHALICE-NVFP4` & GPU `MoonViT-V2` — TP=8)

```bash
# TP=8 production launch (665.4 GiB -> 82.03 GiB/box, 733-782 pf_tok/s, 32.2-45.6 solo T=1.0, 75.0-80.3 c=8, 256K ctx / 64K out)
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Kimi-K3.1-Pro-VeloQ1-1.86bpw \
  --draft-dir ./Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4 \
  --tp 8 --head \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --max-seq-len 262144 --max-tokens 65536 --max-batch 8 \
  --kv-cache nvfp4-mla --prefix-cache on \
  --suffix-drafter on --history-drafts on \
  --json-schema-enforce on --dsv41-tp4-single-kib 2048 \
  --thermal-guard off
```
*(Swap `--kv-cache nvfp4-mla` to `--kv-cache bf12` for 0-ULP lossless MLA KV; see [KIMI_K31_PRO_SETUP.md](KIMI_K31_PRO_SETUP.md).)*

### Multi-User Elastic Pool (`DP2 × TP4` / `DP4 × TP2` — Any Model Family on 4–8 Nodes)

Add `--exec-mode elastic-pool --pool-tp 4` (or `2` or `1`) on 8 nodes to split into independent TP sub-clusters behind a prefix-affinity streaming HTTP router — delivering **`+43–52%` higher `c=32` e2e throughput** and **`5.7×–10.5×` lower TTFT** than a single symmetric TP=8 group:

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Ling-3.2-Air-NVFP4 \
  --exec-mode elastic-pool --pool-tp 4 \
  --max-batch 16 --max-seq-len 65536 --kv-cache bf12 --prefix-cache on \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```
