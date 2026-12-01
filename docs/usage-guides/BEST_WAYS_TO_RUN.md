# Best ways to run — all supported models & recommended recipes

Copy-paste launch recipes and verified Hugging Face sources for **every model family and target + drafter combination** supported on **veloGB10** (`gb10_inference`, single self-contained static binary — no external `src/ptx/` folder needed).

---

## Complete Model Setup Index

| Model Family | Recommended Sources (Verified Public on Hugging Face) | Supported Topologies | Detailed Setup Guide |
| :--- | :--- | :--- | :--- |
| **DeepSeek-V4.1-Flash** *(EXL3 + Engram & Stock Native FP8/MXFP4)* | [doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram](https://huggingface.co/doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram) · [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | TP=2/3/4/6/8 (EXL3) · TP=3/4/6/8 (Native) | [DEEPSEEK_V41_FLASH_SETUP.md](DEEPSEEK_V41_FLASH_SETUP.md) |
| **Qwen3.8-Flash-Next EXL3** *(+ DotH-MTP / HermiHg-MTP / Lygodactylus)* | [doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP) · [4.05bpw-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-4.05bpw-DotH-MTP) | TP=1, TP=2, TP=4, TP=6, TP=8 | [QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md) |
| **Qwen3.8-Flash-Next FP4-Local** *(+ DotH-MTP Sidecar)* | [doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP) · [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | TP=1, TP=2, TP=4, TP=6, TP=8 | [QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md](QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md) |
| **Qwen3.8-27B** *(NVFP4 / FP8 / EXL3 + DFlash 2)* | [doth4580/Qwen3.8-27B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.8-27B-NVFP4-FULL) · [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) + [doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED) | TP=1, TP=2, TP=4 | [QWEN_27B_SETUP.md](QWEN_27B_SETUP.md) |
| **Qwen3.5 / Qwen3.6 & Drop-Ins** *(35B-A3B + DFlash, 122B, Ornith, KAT-Coder, VeriLoop)* | [doth4580/Qwen3.6-35B-A3B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.6-35B-A3B-NVFP4-FULL) + [z-lab/Qwen3.6-35B-A3B-DFlash](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash) · [Qwen3.5-0.8B..122B](https://huggingface.co/doth4580) | TP=1, TP=2, TP=4 | [QWEN_35_36_FAMILY_SETUP.md](QWEN_35_36_FAMILY_SETUP.md) |
| **Inkling-2-Mini (+ DotH-DWarp-v1)** *(Preview)* | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) + [doth4580/Inkling-2-Mini-DotH-DWarp-v1](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1) | TP=1, TP=2, TP=3, TP=4, TP=6, TP=8 | [INKLING_2_MINI_SETUP.md](INKLING_2_MINI_SETUP.md) |
| **Inkling-2-Small** *(Native NVFP4/MXFP8 & EXL3 `mul1`, Preview)* | [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) · [0xSero/Inkling-2-Small-EXL3-3.48bpw](https://huggingface.co/0xSero/Inkling-2-Small-EXL3-3.48bpw) | TP=4/6/8 (Native) · TP=3/4/6/8 (EXL3) | [INKLING_2_SMALL_SETUP.md](INKLING_2_SMALL_SETUP.md) |
| **Google Gemma 4** *(31B NVFP4/EXL3 & 26B-A4B MoE + DFlash / DFlash2, Preview)* | [RedHatAI/gemma-4-31B-it-NVFP4](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4) + [z-lab/gemma-4-31B-it-DFlash](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash) · [RedHatAI/gemma-4-26B-A4B-it-NVFP4](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4) + [z-lab/gemma-4-26B-A4B-it-DFlash](https://huggingface.co/z-lab/gemma-4-26B-A4B-it-DFlash) | TP=1, TP=2, TP=3, TP=4, TP=6, TP=8 | [GEMMA_4_SETUP.md](GEMMA_4_SETUP.md) |
| **Ling-3.2-Air** *(NVFP4 & Stock FP8, Preview)* | [timbuksu/Ling-3.2-Air-NVFP4](https://huggingface.co/timbuksu/Ling-3.2-Air-NVFP4) · [inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) | TP=1..8 (NVFP4) · TP=2..8 (FP8) | [LING_32_AIR_SETUP.md](LING_32_AIR_SETUP.md) |
| **Naive-N0.5-Flash EXL3 (+ FP8 Draft)** *(Preview)* | [doth4580/Naive-N0.5-Flash-EXL3-3.5bpw](https://huggingface.co/doth4580/Naive-N0.5-Flash-EXL3-3.5bpw) + [NaiveAI/Naive-N0.5-Flash-FP8-Draft](https://huggingface.co/NaiveAI/Naive-N0.5-Flash-FP8-Draft) | TP=2, TP=3, TP=4, TP=6, TP=8 | [NAIVE_N0.5_FLASH_SETUP.md](NAIVE_N0.5_FLASH_SETUP.md) |
| **Tencent Hy3 (295B-A21B NVFP4)** *(Preview)* | [doth4580/Tencent-Hy3-295B-A21B-NVFP4](https://huggingface.co/doth4580/Tencent-Hy3-295B-A21B-NVFP4) | TP=2 | [HY3_SETUP.md](HY3_SETUP.md) |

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

### Inkling-2-Small Native NVFP4/MXFP8 (TP=8 — `16s` warm boot, up to 1M ctx)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Small \
  --max-batch 8 --max-seq-len 524288 --max-tokens 65536 \
  --mtp auto --inkling2-expert-act native --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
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
