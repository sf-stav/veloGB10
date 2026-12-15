# Qwen4-35B-A3B (`VeloQ1-2.26bpw`, `Asym-TFQ5` Quality Ladder, Stock `FP8`, Stock `BF16` & `RadixArk` NVFP4) + `DotH-DWarp-v2` / `DFlash2` / Native `MTP` — step-by-step setup

This guide walks through bringing up **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** on **veloGB10** (`gb10_inference`) across **all 6 Velo-Fabric topologies — TP=1, TP=2, TP=3, TP=4, TP=6, and TP=8** — using our latest **`VeloQ1-2.26bpw`** variable-rate RTAQ + CHALICE-NVFP4 hybrid pack ([`doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw`](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw), **`25 GiB`**), our **5-tier Sensitivity-Asymmetric `L=16` Trellis (`Asym-TFQ5`) quality ladder**, **[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** (official stock 128×128 block-scaled FP8 MoE + FP8 PLE + lossless BF16 dense, GPU-resident on 1× GB10), **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (official stock unquantized BF16: `--ple-offload ssd` on 1× GB10 with zero-config local NVMe caching, or 100% GPU-resident with full CUDA graphs on TP=2..8), or **[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** (ModelOpt mixed-precision), paired with our recommended pre-baked **[`doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4)** causal drafter (`448 MiB`, ready out of the box; unquantized BF16 source at [`doth4580/Qwen4-35B-A3B-DotH-DWarp-v2`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2); auto-enables calibrated `conf_head` adaptive depth, Dual-Block `B=8`/`B=16` + `B=4` packed CUDA graphs, lossless Pass-2 `B=4` 2-Branch Pivot-Tree, shortlist-gated Carry-Over Edit, persistent cross-slot GPU `PrefixPool` with DWarp ring carry, CUDA-graphed concurrent `b=2..4` packed DWarp, and seamless `c >= 5` burst survival), our pre-baked **[`doth4580/Qwen4-35B-A3B-Dflash2-NVFP4`](https://huggingface.co/doth4580/Qwen4-35B-A3B-Dflash2-NVFP4)**, or the model's bundled **Native `MTP.0` head**.

> **100% Lossless Sampled (`T > 0`) Speculation:** All `VeloQ1`, `Asym-TFQ5`, `Stock FP8`, `Stock BF16`, and `RadixArk-NVFP4` paths run CUDA-graphed **exact Leviathan / 2-stage without-replacement Pivot-Tree rejection sampling** at `temperature > 0` (`T=1.0`, `top_p=0.95`, `top_k=20`, full OpenAI penalties) — across both `b=1` and concurrent `b=2..4` packed multi-lane DWarp, plus distributed vocab-parallel top-64 verification (`1-RTT` gather, zero full-vocab all-gather) — with **zero greedy-only gating**. All hardware verification gates (`--probe-state` `0.0000000` `N=1..=8`, `--bench-mtp` `LOSSLESS_OK`, `--bench-mtp-sample` / `--bench-df2-sample-realq` `DISTRIBUTION_OK`), `ptx_local_spill_ratchet` (`0` new spills), and `compute-sanitizer --tool memcheck` (`0` errors) pass on NVIDIA GB10 (`sm_121a`).

### Recommended Checkpoints & Quality Ladder (Latest VeloQ1 + All Alternatives)

| Hugging Face Repo | Format & Tier | Routed MoE (`gate / up / down`) | Disk Size | `KL(T=1.0)` ↓ | Top-1 ↑ | TP=1 `T=1.0` (`DWarp-v2`) / TP=4 `T=1.0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **[`doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw`](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw)** | **`VeloQ1` 2.26 bpw** *(Latest — Smallest & Fastest Hybrid)* | Variable `RTAQ` `rx2 ∈ [3..8]` (`2.26` avg) + CHALICE-NVFP4/BF16 dense | **`25.0 GB`** | `0.1684` (`bf16`) / `0.1722` (`auto`) | `87.48%` / `87.27%` | **`107–149`** (`170.7` `c=4`) / **`158.3`** (`308.8` `c=4`) tok/s |
| **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** | **Stock `BF16`** *(Gold Full Precision, Prod)* | `16.0 bpw` BF16 (`41 GB` BF16 PLE) | `113.68 GB` | **`0`** | **`100.00%`** | **`36.7`** (`58.8` `c=4`) / **`72.6`** (`85.7` `T=0`, `112.1` `c=4`) tok/s |
| **[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** | **Stock `FP8`** *(128×128 Block-FP8 + BF16 Dense, Prod)* | `8.0 bpw` FP8 (`20.5 GB` FP8 PLE) | `60.16 GB` | Near-BF16 | Near-100% | **`47.9`** (`50.0` `T=0`, `84.9` `c=4`) / **`101.1`** (`162.6` `c=4`) tok/s |
| **[`doth4580/Qwen4-35B-A3B-Asym-TFQ5-4.00bpw`](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-4.00bpw)** | `Asym-TFQ5` **Ultra** *(Best Quantized Quality)* | `4.0 / 4.0 / 4.0` (`4.00`) | **`34.88 GB`** | **`0.07273`** | **`92.51%`** | `102.7` (`151.2` / `102.0`) tok/s |
| **[`doth4580/Qwen4-35B-A3B-Asym-TFQ5-3.33bpw`](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-3.33bpw)** | `Asym-TFQ5` **Pro** *(High Fidelity)* | `3.0 / 3.5 / 3.5` (`3.33`) | **`32.13 GB`** | **`0.09584`** | **`91.15%`** | **`113.5`** (`142.6` / `129.0`) tok/s |
| **[`doth4580/Qwen4-35B-A3B-Asym-TFQ5-3.00bpw`](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-3.00bpw)** | `Asym-TFQ5` **Balanced** *(Uniform TFQ5 Sweet Spot)* | `2.5 / 3.0 / 3.5` (`3.00`) | **`30.75 GB`** | **`0.11060`** | **`90.28%`** | **`108.4`** (`144.7` / `121.2`) / **`206.2`** tok/s |
| **[`doth4580/Qwen4-35B-A3B-Asym-TFQ5-2.67bpw`](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-2.67bpw)** | `Asym-TFQ5` **Compact** *(+ Boundary/MTP Prot.)* | `2.0 / 2.5 / 3.5` (`2.68`) | **`29.48 GB`** | `0.14763` | `88.74%` | `106.0` (`135.4` / `127.5`) tok/s |
| **[`doth4580/Qwen4-35B-A3B-Asym-TFQ5-2.33bpw`](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-2.33bpw)** | `Asym-TFQ5` **Eco** *(+ Boundary/MTP Prot.)* | `2.0 / 2.0 / 3.0` (`2.37`) | **`28.17 GB`** | `0.17015` | `87.80%` | `99.6` (`121.6` / `124.2`) tok/s |
| **[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** | NVIDIA ModelOpt `NVFP4` + `FP8` PLE | `4.5 bpw` NVFP4 (`FP8` PLE) | `46.92 GB` | `0.09428` | `91.35%` | `82.4` (`97.3` / `97.3`) tok/s |

- **Why `VeloQ1-2.26bpw` & `Asym-TFQ5` stand out:** `VeloQ1-2.26bpw` (`25.0 GB`, `9.48 GB` MoE total / `1.47 GB`/rank at `TP=8`) combines variable-rate per-expert RTAQ `TFP5 v5` (`rx2 ∈ [3..8]`) with mixed CHALICE-NVFP4 / Gold-BF16 dense layers and `ΔPPL = -0.024` to `-0.091` vs Gold BF16 (`KL = 0.1684–0.1722 nats`, beating `2.33bpw` at a smaller `25 GB` footprint while hitting **`107–149 tok/s`** solo / **`170.7 tok/s`** `c=4` on 1× GB10 and **`308.8 tok/s`** `c=4` on TP=4). For maximum quantized fidelity, `Asym-TFQ5-4.00bpw` (`34.88 GB`) delivers **`22.9%` lower Forward-KL** (`0.07273` vs `0.09428`) and **`+1.17%` higher Top-1 agreement** (`92.51%` vs `91.35%`) than `46.92 GB` `RadixArk/Qwen4-35B-A3B-NVFP4` while being **`25.7%` smaller** and **`+25%`–`+55%` faster**. Even `Asym-TFQ5-3.33bpw` (`32.13 GB`, `31.6%` smaller) beats `RadixArk-NVFP4` on both `math_think` (`0.12650` vs `0.13396` KL) and `code_tools` (`0.11378` vs `0.11397` KL) while running **`113.5 tok/s` mean** on a single GB10!
- **Architecture:** `40` layers (`30` Gated DeltaNet `GDN` + `10` sparse `QSA` full attention), hidden `2048`, **4-stream Hyper-Connections (`hc_count=4`, `8192` wide residual)**, `24` Q heads / `2` KV heads (`head_dim 256`, partial RoPE `64`), `16` GDN K-heads / `48` GDN V-heads (`hd=128`), `256` routed SwiGLU experts top-8 (`moe_inter 512`) + gated shared SwiGLU expert (`1024`), vocab `248,320`, `128`-dim Per-Layer Embedding (`PLE`) n-gram table at layer `L01` (`160,003,584 × 128`: `11.52 GB` NVFP4 in `Asym-TFQ5`, `20.48 GB` FP8 in `RadixArk-NVFP4`, `40.96 GB` BF16 in raw BF16), bundled `MTP.0` drafter, and 27-layer BF16 Vision ViT (`model.visual.*`).
- **Full context:** Trained up to **1,048,576 tokens (1M)** via QSA sparse attention (`2,051`-token dense window + top-K compressed page selection). Verified `100%` (8/8) exact Needle-in-a-Haystack recall across `5K / 20K / 40K` on TP=1 and TP=4 (`1,894 tok/s` cold prefill, `75,374 eff_tok/s` warm prefix hit at `262.6 ms` TTFT).
- **Multimodal, Tools & Reasoning:** 27-layer Vision ViT image inputs (`image_url`), native Qwen4 `<tool_call><function=...>...</function></tool_call>` XML tool calling, `<think>...</think>` reasoning split into `reasoning_content`, and 5-level `reasoning_effort` (`none` / `minimal` / `low` / `medium` / `high`) are all live-verified on both `Asym-TFQ5` and `RadixArk-NVFP4`.

> **The head ships only the shards each node needs — you do not copy the model or drafter to peer nodes.**
> The head plans every rank's shard and streams it into `~/.cache/gb10_tp` on each peer. Warm restarts attach in seconds without re-transferring weights.

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node.

### Target pack (head only)

Download **one** pack onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

```bash
# Option A (Latest Recommended — 25.0 GB VeloQ1 2.26 bpw: variable-rate RTAQ TFP5 v5 + CHALICE-NVFP4/BF16 dense)
hf download doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw \
  --local-dir ./Qwen4-35B-A3B-VeloQ1-2.26bpw

# Option B (Uniform Asym-TFQ5 Balanced — 30.75 GB 3.00 bpw)
# hf download doth4580/Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
#   --local-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw

# Option C (Best Quantized Quality — 34.88 GB Asym-TFQ5 4.00 bpw: 22.9% lower KL than RadixArk-NVFP4)
# hf download doth4580/Qwen4-35B-A3B-Asym-TFQ5-4.00bpw \
#   --local-dir ./Qwen4-35B-A3B-Asym-TFQ5-4.00bpw

# Option D (Other Uniform Asym-TFQ5 Tiers — 3.33bpw / 2.67bpw / 2.33bpw)
# hf download doth4580/Qwen4-35B-A3B-Asym-TFQ5-3.33bpw --local-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.33bpw
# hf download doth4580/Qwen4-35B-A3B-Asym-TFQ5-2.67bpw --local-dir ./Qwen4-35B-A3B-Asym-TFQ5-2.67bpw
# hf download doth4580/Qwen4-35B-A3B-Asym-TFQ5-2.33bpw --local-dir ./Qwen4-35B-A3B-Asym-TFQ5-2.33bpw

# Option E (Official Stock 128x128 FP8 + BF16 Dense — 60.16 GB; 100% GPU-resident on 1x GB10!)
# hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ./Qwen4-35B-A3B-FP8

# Option F (Official Stock Gold BF16 — 113.68 GB; --ple-offload ssd on 1x GB10, 100% GPU-resident on TP=2..8!)
# hf download Qwen/Qwen4-35B-A3B --local-dir ./Qwen4-35B-A3B

# Option G (NVIDIA ModelOpt NVFP4 + FP8 PLE — 46.92 GB)
# hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./Qwen4-35B-A3B-NVFP4
```

### Recommended Drafter (peak single-user & `c=2..4` speed): [`DotH-DWarp-v2-NVFP4`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4) (or `DFlash2-NVFP4`)

Pair any pack above with our pre-baked **`4/6-MSE` NVFP4** **[`doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4)** causal drafter (`448 MiB`, **ready out of the box** — trained on a clean 200M 6-regime corpus with on-policy rejected-suffix Carry-Over Edit, 50/50 Branch-B Pivot-Tree supervision, and `ECE=0.021` `conf_head`; unquantized `765 MiB` BF16 source at [`doth4580/Qwen4-35B-A3B-DotH-DWarp-v2`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2)), or our pre-baked stock **`DFlash2`** drafter **[`doth4580/Qwen4-35B-A3B-Dflash2-NVFP4`](https://huggingface.co/doth4580/Qwen4-35B-A3B-Dflash2-NVFP4)** (`438 MiB`):

```bash
# Option 1 (Recommended — ready out of the box, 448 MiB, no bake step required):
hf download doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --local-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4

# Option 2 (Unquantized BF16 source — 765 MiB; run BF16 directly or re-bake NVFP4 locally in ~3s):
# hf download doth4580/Qwen4-35B-A3B-DotH-DWarp-v2 --local-dir ./Qwen4-35B-A3B-DotH-DWarp-v2
# ./gb10_inference --df2-bake-nvfp4 --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2 --out ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4

# Option 3: Pre-baked NVFP4 Stock DFlash2 (438 MiB)
# hf download doth4580/Qwen4-35B-A3B-Dflash2-NVFP4 --local-dir ./Qwen4-35B-A3B-Dflash2-NVFP4
```

*(Just pass `--draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4` — `DWarp-v2` is auto-detected and automatically enables the full Waves 1–4 stack: **auto `--df2-carry on` with lazy per-slot + prefill-end ring bank + persistent cross-slot GPU `PrefixPool` (`--prefix-pool-gb 32` default; `0.40–0.64 ms` restore with `df2_carry=true` across `> max_batch` conversations)**, **quant/KV-aware `conf_head` Adaptive Verify Depth (`--df2-adapt on` + SPMD online calibration)**, **Dual-Block dynamic `B=8`/`B=16` + tiny `B=4` packed + conditional `edit_proj` CUDA graphs (`--df2-dual-block on`)**, **CUDA-graphed lossless 2-Branch Pivot-Tree with real Pass-2 `B=4` Branch-B (`--df2-tree-adapt on --df2-tree-pass2 on`)**, **shortlist-gated Carry-Over Edit (`--df2-edit auto` on v2; `off` on v1)**, **zero-bounce GPU-direct candidate packing**, **CUDA-graphed concurrent packed multi-lane DWarp (`b=2..4`, `T > 0` + `T = 0` + mixed-temp across TP=1..8: `133.1 / 145.3 / 142.2 tok/s` on TP=1 `4.00bpw` `T=1.0`, `225.8 / 269.5 / 276.0` on TP=8)**, **seamless DWarp survival across `c >= 5` bursts (`0` MTP fallbacks when dropping `c=6 → c=2 → c=1`)**, and **zero-alloc TFQ5 prefill + SM121a BF16 Tensor-Core QSA gather (`2,062 tok/s` TP=1 / `3,704 tok/s` TP=8 cold up to 31K context)**! On `Asym-TFQ5-3.00bpw`, single-stream hits **`112.6`/`116.7 tok/s`** on TP=1, **`206.2 tok/s`** on TP=4, and **`234.8–242.7` `T=1.0` / `252.8` `T=0.0` (`291.8` code, `303.7` math)** on TP=8; on `Asym-TFQ5-4.00bpw`, `T=1.0` hits **`196.1` Macro / `331.4` `lctx`** on TP=8 (add opt-in `--copy-span on` for verbatim code-edit workloads up to **`227.7 tok/s` TP=1 / `477.7 tok/s` TP=8** at `T=1.0`). Explicit `--df2-block 8|16`, `--df2-carry off`, `--df2-dual-block off`, `--df2-tree-pass2 off`, `--df2-adapt off`, `--df2-tree-adapt off`, `--df2-edit off|auto|on`, `--prefix-pool-gb <GiB>`, and `--qsa-scalar` overrides are always honored. Omit `--draft-dir` to run the pack's bundled **Native `MTP.0` head** automatically via `--mtp auto`.)*

Expected directory layout (`Asym-TFQ5-3.00bpw`):

```text
Qwen4-35B-A3B-Asym-TFQ5-3.00bpw/
├── LICENSE, README.md, config.json, generation_config.json
├── quantization_config.json, quant_manifest.json, eval_ppl_kl_results.json
├── pw_v5_tables.bin                          (16 KiB PWV5 v5 Gaussian quantile LUT)
├── model.safetensors.index.json
├── nonmoe-00001-of-00002.safetensors         (3.61 GB lossless BF16 dense, HC-4, routers, ViT)
├── nonmoe-00002-of-00002.safetensors         (3.04 GB lossless BF16 embed/lm_head/shared/MTP)
├── ple_ngram_nvfp4.bin, ple_ngram_nvfp4.json (11.52 GB NVFP4 128-dim PLE table, 21.21 dB SNR)
├── moe_L00.tffp5 ... moe_L39.tffp5           (40 x 291.9 MiB TFP5 v5 SwiGLU MoE shards)
├── moe_mtp.tffp5                             (291.9 MiB TFP5 v5 MTP.0 MoE shard)
└── tiktoken.model, tokenizer_config.json, tokenizer-compat/
```

---

## 2. Start the nodes (multi-node TP=2 / TP=3 / TP=4 / TP=6 / TP=8 only)

> **Single machine (TP=1) needs no node process.** Skip directly to §3 and use the TP=1 command.

On **each peer machine**, start one worker node process before starting the head:

```bash
./gb10_inference --node --port 29500
```

Nodes require **no model path and no other flags**. The head preslices **2D `(EP × Inner-TP)`** MoE shards on the fly (`12.54 GB -> 1.6 GB` per rank at TP=8, `3.2 GB` at TP=4 on `Asym-TFQ5`; `18.3 GB -> 2.3 GB` per rank on `RadixArk-NVFP4`) and ships only each peer's slice into `~/.cache/gb10_tp`. Replace the RFC 5737 `192.0.2.x` example IPs below with your own peer node addresses.

---

## 3. Bring up the server on the head

### Latest `VeloQ1-2.26bpw` Launch Commands (`256K`–`320K` Context / `64K` Output, TP=1 / TP=4 / TP=8)

```bash
# TP=1 (single box — 25.0 GB, 107-149 tok/s T=1.0, 170.7 c=4, 256K ctx / 64K output)
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen4-35B-A3B-VeloQ1-2.26bpw \
  --spec-source dwarp --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --kv-cache k8v4 --dense-dtype auto \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --prefix-pool-gb 32 --thermal-guard off

# TP=4 (3 nodes + head — 2.67 GB/rank MoE, 158.3 T=1.0, 308.8 c=4, 256K ctx / 64K output)
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen4-35B-A3B-VeloQ1-2.26bpw \
  --spec-source dwarp --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache k8v4 --dense-dtype auto \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --prefix-pool-gb 32 --thermal-guard off

# TP=8 (7 nodes + head — 1.47 GB/rank MoE, 320K full 256K prompt + 64K output simultaneously)
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen4-35B-A3B-VeloQ1-2.26bpw \
  --spec-source dwarp --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --tp 8 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --kv-cache k8v4 --dense-dtype auto \
  --max-batch 8 --max-seq-len 327680 --max-tokens 65536 \
  --prefix-cache on --prefix-pool-gb 32 --thermal-guard off
```

*(Omit `--spec-source dwarp --draft-dir ...` to run the bundled variable-rate `moe_mtp.tffp5` `MTP.0` head with zero external drafter, or pass `--dense-dtype bf16` for exact-Gold-QDA dense precision (`KL = 0.1684 nats`). TP=2, TP=3, and TP=6 use identical flags.)*

### Alternative: Uniform `Asym-TFQ5` (`3.00bpw` / `4.00bpw`) — Single Machine (TP=1) with `DotH-DWarp-v2-NVFP4` (`112.6` Macro / `133–145` `c=2..4` `T=1.0`, `2.06K tok/s` QSA prefill, `PrefixPool` + `df2_carry` auto-ON)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --kv-cache k8v4 --max-batch 8 --max-seq-len 65536 --max-tokens 16384 \
  --prefix-cache on --prefix-pool-gb 32 --thermal-guard off
```

*(Works identically with `4.00bpw`, `3.33bpw`, `2.67bpw`, `2.33bpw`, or `./Qwen4-35B-A3B-NVFP4`, and with unbaked BF16 `--draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2` or stock `--draft-dir ./Qwen4-35B-A3B-Dflash2-NVFP4`. No `--spec-source` flag is required — `--spec-source auto` detects `DWarp-v2` automatically and enables Waves 1–4. Add `--copy-span on` for verbatim code-edit workloads up to **`227.7 tok/s`** TP=1 / **`477.7 tok/s`** TP=8 at `T=1.0`.)*

### Single machine (TP=1) — Ultra-Long Context (`256K` × `16` lanes or **`1M` × `6–12` sessions**) with **SealKV** + `PrefixPool`

```bash
# 256K x 16 lanes on ONE box with SealKV-K4V2 (3.69 bpw, 23.1 GiB free; k8v4 OOMs at mb=16!)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --max-batch 16 --max-seq-len 262144 --kv-cache sealkv --max-tokens 32768 \
  --prefix-cache on --thermal-guard off

# Full 1M context (1,048,576 tokens) on ONE GB10:
# - Simultaneous active 1M slots: up to 6-7 (--kv-cache sealkv / sealkv-k2v2), or 7-8 with --ple-offload ssd
# - Interleaved warm full-1M sessions via PrefixPool (zero re-prefill, df2_carry=true): up to 8-10 (10-12 w/ --ple-offload ssd)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --max-batch 2 --max-seq-len 1048576 --kv-cache sealkv-k2v2 --max-tokens 32768 \
  --prefix-cache on --prefix-pool-gb 60 --prefix-pool-floor-gb 10 --thermal-guard off
```

*(Pass `--kv-cache sealkv` (alias `sealkv-k4v2`, `3.69 bpw`, `10.52 GiB`/active 1M slot, `7.23 GiB`/warm 1M `PrefixPool` entry) or `--kv-cache sealkv-k2v2` (`2.69 bpw`, `9.27 GiB`/active 1M slot, `5.98 GiB`/warm 1M `PrefixPool` entry) on any TP=1/2/3/4/6/8 launch — `TpConfig` ships the KV layout automatically to zero-config `--node` workers.)*

**Shared KV pool (TP=1):** `--kv-pool lazy --kv-pool-gb N` backs the positional planes (SealKV sealed + QSA, or row-major K + V + QSA under `--kv-cache k8v4` and friends) with one
shared page pool instead of `max-batch × max-seq-len` fixed slabs, so 8 lanes can each *reach* 1M while the
total live context is bounded by the pool (idle lanes evict to the PrefixPool; see `docs/KV_POOL.md`).
With the lazy pool, a same-prefix request issued while the original lane is still decoding (the `/btw`
shape) forks from that lane's checkpoint: completely filled 2 MiB pages are aliased between the lanes
at no extra pool cost, and only the partial tail pages are copied:

```bash
# c=8, up to 1M per request, ~32 GB shared KV budget across all lanes
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --max-batch 8 --max-seq-len 1048576 --kv-cache sealkv --max-tokens 32768 \
  --kv-pool lazy --kv-pool-gb 32 \
  --prefix-cache on --prefix-pool-gb 24 --prefix-pool-floor-gb 10 --thermal-guard off
```

### Single machine (TP=1) — Zero Extra Drafter Download (Bundled Native `MTP.0`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
  --max-batch 8 --max-seq-len 65536 --max-tokens 16384 \
  --prefix-cache on --thermal-guard off
```

### TP=2 (1 node + head — `197–206 tok/s` `T=1.0`, `201 tok/s` `c=4`, `307 tok/s` `c=8`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --tp 2 --nodes 192.0.2.12:29500 \
  --kv-cache k8v4 --max-batch 8 --max-seq-len 131072 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off
```

### TP=4 (3 nodes + head — `206–283 tok/s` `T=1.0`, `256+ tok/s` `c=4`, `405 tok/s` `c=8`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-3.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache k8v4 --max-batch 8 --max-seq-len 131072 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off
```

### TP=8 (7 nodes + head — Peak Cluster Speed: `235–304 tok/s` `c=1` `DWarp-v2` `T=1.0`, `266–276` `c=4` packed DWarp, `444–491` `c=8`, `3.70K tok/s` QSA prefill, `0.40 ms` `PrefixPool` restore)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-Asym-TFQ5-4.00bpw \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --tp 8 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --max-batch 8 --max-seq-len 131072 --kv-cache k8v4 --max-tokens 32768 \
  --prefix-cache on --prefix-pool-gb 32 --thermal-guard off
```

*(TP=3 and TP=6 work with the identical flags using `--tp 3 --nodes ...` (2 peers) or `--tp 6 --nodes ...` (5 peers). Swap `--model-dir` to `3.00bpw` for peak raw speed (`234.8–242.7` `T=1.0` Macro, `291.8` code, `303.7` math, `480.5` `c=8`), add `--df2-block 8` for peak short-horizon `T=1.0` (`242.7 tok/s`), or add `--copy-span on` for verbatim code-edit workloads up to **`477.7 tok/s`** at `T=1.0`.)*

### `RadixArk/Qwen4-35B-A3B-NVFP4` (TP=1 / TP=4 / TP=8 — identical flags)

```bash
# TP=1
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-NVFP4 \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --max-batch 8 --max-seq-len 65536 --max-tokens 16384 \
  --prefix-cache on --thermal-guard off

# TP=8
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-NVFP4 \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 \
  --tp 8 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --max-batch 8 --max-seq-len 131072 --kv-cache k8v4 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off
```

### Official Stock `Qwen/Qwen4-35B-A3B-FP8` (`60.16 GB` — 100% Stock FP8 MoE + FP8 PLE + Lossless BF16 Dense, Production)

Fits **100% GPU-resident with full trunk + DWarp CUDA graphs on a single GB10** (`~60 GB` weights + PLE, `--kv-cache bf16` lossless KV cache), and scales seamlessly across TP=2/3/4/6/8 via automatic 2D `(EP × Inner-TP)` presliced shard shipping (`32.73 GiB/rank` at TP=4). Boot automatically skips the 10 PLE-only safetensors shards during trunk load (`-19.20 GB`).

```bash
# TP=1 (1x GB10 — 47.9 tok/s T=1.0 / 50.0 tok/s T=0.0, 84.9 agg tok/s c=4, 100% GPU-resident + CUDA graphs)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-FP8 \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2 \
  --kv-cache bf16 --max-batch 4 --max-seq-len 131072 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off

# TP=4 (4x GB10 — 101.1 tok/s T=1.0 / 97.1 tok/s T=0.0, 162.6 agg tok/s c=4, 1,573 tok/s prefill, 169 ms prefix-hit)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-FP8 \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache bf16 --max-batch 4 --max-seq-len 131072 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off
```
*(You can also pair with `--draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4` for identical lossless output with lower drafter overhead, or omit `--draft-dir` to use the checkpoint's bundled FP8 `MTP.0` head.)*

### Official Stock Gold `Qwen/Qwen4-35B-A3B` (`113.68 GB` Unquantized BF16 — Production, TP=1 & TP=2..8)

Runs **100% unquantized stock BF16 weights everywhere** (zero load-time quantization: `--dense-dtype auto` stays `bf16` on stock BF16/FP8) with our `234–285 GB/s` 128-bit `uint4` vectorized BF16 MoE & 16-column BF16 dense GEMM kernels. Boot automatically skips the 10 PLE-only shards (`-38.40 GB`). On 1× GB10, pass `--ple-offload ssd` (auto-staged to local NVMe when served from NAS/HDD); on **TP=2/4/8**, the entire 40.96 GB BF16 PLE table stays **100% GPU-resident with full CUDA graphs** (`60.04 GiB/rank` at TP=4 via 2D `EP × IT` preslicing)!

```bash
# TP=1 (1x GB10 — 36.7 tok/s T=1.0 / 32.4 tok/s T=0.0, 58.8 agg tok/s c=4; auto-caches PLE to local NVMe if on NAS)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2 \
  --ple-offload ssd --kv-cache bf16 \
  --max-batch 4 --max-seq-len 131072 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off

# TP=4 (4x GB10 — 72.6 tok/s T=1.0 / 85.7 tok/s T=0.0, 112.1 agg tok/s c=4, 100% GPU-resident BF16 PLE + CUDA graphs!)
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B \
  --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache bf16 --max-batch 4 --max-seq-len 131072 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off
```

### Quick Verification Request (`T=1.0` sampled + `reasoning_effort`)

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-VeloQ1-2.26bpw",
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "reasoning_effort": "low",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 23 * 19? Show the final number clearly."}]
  }'
```

---

## 4. Performance & Fidelity

### A0. Latest `VeloQ1-2.26bpw` Live Serving Throughput (`256K` Context / `64K` Output, `k8v4`, `--dense-dtype auto`)

Measured live with `--max-seq-len 262144 --max-tokens 65536 --max-batch 8 --kv-cache k8v4` (`compute-sanitizer --tool memcheck`: `0 errors`, exact bit-identical greedy `none == mtp == dwarp`, `b=4` batch invariance `True`, `31,488 / 31,488` XXH64 verified, 4-domain held-out `KL(T=1.0) = 0.1684 nats` `bf16` / `0.1722 nats` `fp8-gdn`, `Top-1 = 87.5%` / `87.3%`, `ΔPPL = -0.024` to `-0.091` vs Gold BF16):

| Topology | Spec Mode | MoE / Box (`2D` layout) | Greedy `b=1` | `T=0.7` + pen `b=1` / `c=4` agg | `T=1.0` `b=1` (Code / Math) | `T=1.0` `c=4` agg |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TP=1** (`1× GB10`) | `mtp` (bundled) | `9.48 GB` (`1×EP × 1×IT`) | `77.2` / `86.4` tok/s | `81.6` / `147.1` tok/s | `73.0` / `81.3` tok/s | `150.4` tok/s |
| **TP=1** (`1× GB10`) | **`dwarp`** (`DWarp-v2-NVFP4`) | `9.48 GB` (`1×EP × 1×IT`) | **`110.4` / `153.6`** tok/s | **`104.5` / `167.0`** tok/s | **`107.3` / `149.1`** tok/s | **`170.7`** tok/s |
| **TP=2** (`2× GB10`) | `mtp` (bundled) | `4.94 GB` (`1×EP × 2×IT`) | `111.2` tok/s | `109.4` tok/s | `104.0` tok/s | `199.8` tok/s |
| **TP=2** (`2× GB10`) | **`dwarp`** (`DWarp-v2-NVFP4`) | `4.94 GB` (`1×EP × 2×IT`) | **`149.3`** tok/s | **`118.4`** tok/s | **`127.8`** tok/s | **`232.9`** tok/s |
| **TP=4** (`4× GB10`) | **`dwarp`** (`DWarp-v2-NVFP4`) | `2.67 GB` (`1×EP × 4×IT`) | **`259.2`** tok/s | **`131.8`** tok/s | **`158.3`** tok/s | **`308.8`** tok/s |

*(TP=8 stages `1.47 GB`/rank MoE in `2D = 2×EP × 4×IT` with `ctx=327680` × `batch=8` and all DWarp CUDA graphs captured: `B16`, `B8`, `B4_packed`, `edit_twins`, `pass2_B4`, `draft-round`.)*

### A. Full 6-World Live OpenAI `--server` Scaling Matrix (`Asym-TFQ5-3.00bpw`, `RadixArk-NVFP4`, `Stock FP8`, `Stock BF16`)

Measured live over HTTP on NVIDIA GB10 (`sm_121a`, dual-rail 200GbE ConnectX-7 RoCEv2, `ctx=8192` + `131072` `k8v4`, `--max-batch 8`, `--dense-dtype auto` = `fp8-gdn`, `200`-token `c=1` prompts at `T=1.0, top_p=0.95, top_k=20`, `c=4`/`c=8` concurrent `160`-token `T=1.0` batches, `T=0.0` greedy code, and `5,536`-token QSA needle prefill):

| World & Mode (`Asym-TFQ5-3.00bpw` unless noted) | `c=1` Step Time | `c=1` `T=1.0` Peak (Think) | `c=1` `T=0.0` Code | `c=4` `T=1.0` Wall (`dec` / per-user) | `c=8` `T=1.0` Wall (`dec` / per-user) | `5.5K` QSA TTFT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TP=1** · `dflash2` *(1× GB10)* | `33.53 ms` (`1.00×`) | `127–145` (`70.0`) tok/s | `141.5 tok/s` | `138.1` (`152.6` / `34.5/u`) | `198.9` (`230.6` / `24.9/u`) | `2.66–2.92 s` |
| **TP=2** · `dflash2` *(2× GB10)* | `22.71 ms` (`1.48×`) | `197–206` (`96.7`) tok/s | `172.0 tok/s` | `201.3` (`221.2` / `50.3/u`) | `306.8` (`356.6` / `38.3/u`) | `1.86 s` |
| **TP=3** · `dflash2` *(3× GB10)* | `20.13 ms` (`1.67×`) | `219.5` (`118.1`) tok/s | `237.6 tok/s` | `228.4` (`252.8` / `57.1/u`) | `351.1` (`411.1` / `43.9/u`) | `1.71 s` |
| **TP=4** · `dflash2` *(4× GB10)* | `17.61 ms` (`1.90×`) | **`264–283`** (`142.9`) tok/s | `211.8 tok/s` | `258.4` (`288.4` / `64.6/u`) | `405.4` (`478.4` / `50.7/u`) | `1.58 s` |
| **TP=6** · `dflash2` *(6× GB10)* | `16.05 ms` (`2.09×`) | `258.8` (`157.3`) tok/s | `256.9 tok/s` | `285.9` (`319.6` / `71.5/u`) | `452.9` (`540.6` / `56.6/u`) | `1.43 s` |
| **TP=8** · `dflash2` *(8× GB10)* | **`15.54 ms` (`2.16×`)** | **`275–298`** (`152.4`) tok/s | **`280.5 tok/s`** | **`288.5–294.1`** (`326.5` / `73.5/u`) | **`490.6`** (**`589.4`** / **`61.3/u`**) | **`1.40 s`** |
| **TP=8** · `dflash2-rq` *(sampled real-q)* | **`15.17 ms` (`2.21×`)** | **`299.9`** (**`166.2`**) tok/s | `261.3 tok/s` | **`299.5`** (`339.2` / `74.9/u`) | **`487.6`** (`586.4` / `60.9/u`) | **`1.40 s`** |
| **TP=8** · `dflash2` (`131K` `k8v4`) | **`15.54 ms`** | `261.8` (`160.9`) tok/s | **`298.8 tok/s`** | **`299.1`** (`335.8` / `74.8/u`) | **`481.6`** (`576.1` / `60.2/u`) | **`1.42 s`** |
| **TP=8** · Native `MTP.0` *(no drafter)* | **`12.88 ms`** | `192.8` (`165.3`) tok/s | `182.1 tok/s` | **`302.1`** (**`340.3`** / **`75.5/u`**) | **`488.9`** (`588.6` / `61.1/u`) | **`1.41 s`** |
| **TP=1** · `RadixArk-NVFP4` + `dflash2` | `~44 ms` | `98–110` (`53.3`) tok/s | `94.4 tok/s` | `124.9` (`31.2/u`) | `161.6` (`20.2/u`) | `3.26 s` |
| **TP=8** · `RadixArk-NVFP4` + `dflash2` | **`17.27 ms`** | **`261.4`** (`137.2`) tok/s | **`217.5 tok/s`** | **`294.7`** (`336.4` / `73.7/u`) | **`454.8`** (`558.2` / `56.8/u`) | **`1.47 s`** |
| **TP=1** · **Stock `FP8`** (`Qwen4-35B-A3B-FP8` + `DWarp-v2`, `kv=bf16`, GPU PLE + graphs) | `~53 ms` | **`47.9 tok/s`** | **`50.0 tok/s`** | **`84.9`** (`21.2/u`) | — | `4.66 s` (`2.8K`) |
| **TP=4** · **Stock `FP8`** (`Qwen4-35B-A3B-FP8` + `DWarp-v2`, `kv=bf16`, GPU PLE + graphs) | **`25.5 ms`** | **`101.1 tok/s`** | **`97.1 tok/s`** | **`162.6`** (`40.6/u`) | — | **`1.78 s`** (`2.8K`, `169 ms` hit) |
| **TP=1** · **Stock `BF16`** (`Qwen4-35B-A3B` + `DWarp-v2`, `kv=bf16`, `--ple-offload ssd`) | `~65 ms` | **`36.7 tok/s`** | **`32.4 tok/s`** | **`58.8`** (`14.7/u`) | — | `6.09 s` (`2.8K`) |
| **TP=4** · **Stock `BF16`** (`Qwen4-35B-A3B` + `DWarp-v2`, `kv=bf16`, **GPU PLE + graphs**) | **`25.5–29.9 ms`** | **`72.6 tok/s`** | **`85.7 tok/s`** | **`112.1`** (`28.0/u`) | — | **`2.32 s`** (`2.8K`, `222 ms` hit) |

*Before vs After Speed Campaign on TP=8 (`Asym-TFQ5-3.00bpw` + `DFlash2-NVFP4`): `T=1.0` single-stream `131–166 -> 275–299.9 tok/s` (`+80%–109%`), `dflash2-rq` `88.9 -> 299.9 tok/s` (`+237%` / `3.37×`), `T=0.0` greedy `121.3 -> 280.5–298.8 tok/s` (`+131%–146%`), `c=4` `191.0 -> 302.1 tok/s` (`+58%`), `c=8` `490.6 agg tok/s` (`589.4 dec tok/s`), and `5.5K` QSA prefill TTFT `4.13 s -> 1.40 s` (`3.0×` faster)!*

### B. Long-Context QSA Sparse Attention + Needle-in-a-Haystack (`ctx=65536`, `T=1.0`, `Asym-TFQ5-3.00bpw` + `DFlash2-NVFP4`)

| Topology | Prompt Length & Cache Mode | TTFT | Prefill / Effective Rate | Decode (`T=1.0`) | Exact Needle Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **TP=1** (`1× GB10`) | `4,970` tok (Cold Prefill) | `2,612.2 ms` | `1,902.6 tok/s` | **`107.60 tok/s`** | **PASS (100%)** |
| **TP=1** (`1× GB10`) | `19,845` tok (Cold Prefill) | `15,760.1 ms` | `1,259.2 tok/s` | `49.42 tok/s` | **PASS (100%)** |
| **TP=1** (`1× GB10`) | `19,845` tok (Warm Prefix Hit) | **`440.6 ms`** | **`45,036.3 tok/s`** (`35.8×`!) | `72.29 tok/s` | **PASS (100%)** |
| **TP=1** (`1× GB10`) | `39,604` tok (Cold Prefill) | `28,212.5 ms` | `1,403.8 tok/s` | `64.58 tok/s` | **PASS (100%)** |
| **TP=4** (`4× GB10`) | `4,970` tok (Cold Prefill) | `3,545.0 ms` | `1,402.0 tok/s` | `73.14 tok/s` | **PASS (100%)** |
| **TP=4** (`4× GB10`) | `19,790` tok (Cold Prefill) | `11,622.0 ms` | `1,702.8 tok/s` | `74.09 tok/s` | **PASS (100%)** |
| **TP=4** (`4× GB10`) | `19,790` tok (Warm Prefix Hit) | **`262.6 ms`** | **`75,374.3 tok/s`** (`44.3×`!) | `79.94 tok/s` | **PASS (100%)** |
| **TP=4** (`4× GB10`) | `39,549` tok (Cold Prefill) | `20,882.8 ms` | **`1,893.9 tok/s`** | **`89.84 tok/s`** | **PASS (100%)** |

### B2. Optional **SealKV** KV Cache Compression (`--kv-cache sealkv` / `sealkv-k4v2` / `sealkv-k2v2`) — Single-Box 256K × 16-Lane Enabler

SealKV compresses the FullAttention KV cache using orthogonal RHT-128 block rotation (generalized to `head_dim = 128 * nsub`, supporting both `hd=256` and `hd=128`) + exact `L=10` (1,024-state, 2 KiB FP16 Gaussian LUT) Viterbi trellis sealing (`[BF16 Sink-128 | Sealed B=16 Blocks | BF16 Tail-Ring-2048]`, lag `256`). It runs 100% CUDA-graphed for both `T > 0` (`dflash2` / `MTP` lossless Leviathan rejection sampling) and `T = 0`, supports **QSA sparse + dense GQA-packed attention**, `--prefix-cache on` (including arbitrary rewind), and ships via `TpConfig` across TP=1..8 with `0` new PTX `.local` spills.

Measured live on **TP=1 (`1× GB10`, `Asym-TFQ5-3.00bpw` + `DFlash2-NVFP4`, `--max-seq-len 262144`, `--prefix-cache on`)**:

| Mode & Batch (`ctx = 262,144`) | Mem Used (`MemAvail Δ`) | Free RAM | `c=1` `T=1.0` dec | `c=4` `T=1.0` wall (`dec`) | `c=8` `T=1.0` wall (`dec`) | `8.7K` Needle (`ttft`) | `62.7K` / `200.4K` Needle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16` · `max-batch 8` | `94.97 GiB` | `19.8 GiB` | `65.6 tok/s` | `138.5` (`156.5`) | `212.0` (`233.1`) | **PASS** (`5.26 s`) | — |
| `k8v4` · `max-batch 8` | `73.87 GiB` | `40.7 GiB` | `58.8 tok/s` | `137.8` (`155.6`) | `211.8` (`232.9`) | **PASS** (`5.52 s`) | — |
| **`sealkv-k4v2`** (`sealkv`) · `max-batch 8` | **`63.97 GiB`** (`-31.0 GiB`) | **`51.1 GiB`** | `59.7 tok/s` | `135.9` (`153.5`) | `209.5` (`229.8`) | **PASS** (`6.79 s`) | **PASS** (`62.7K` & `200.4K`) |
| **`sealkv-k2v2`** · `max-batch 8` | **`61.24 GiB`** (`-33.7 GiB`) | **`53.3 GiB`** | `59.0 tok/s` | `134.4` (`150.8`) | `207.1` (`229.4`) | **PASS** (`6.31 s`) | **PASS** (`62.7K` & `200.4K`) |
| `k8v4` · `max-batch 16` | `110.01 GiB` | `4.9 GiB` | `58.1 tok/s` | **OOM Crash** | — | — | — |
| **`sealkv-k4v2`** · `max-batch 16` | **`91.62 GiB`** | **`23.1 GiB`** | `59.2 tok/s` | `126.1` (`146.3`) | `188.5` (`210.9`) | **PASS** (`6.08 s`, `88.5` dec) | **`62.7K` (`78.1`) & `200.4K` (`65.8`) PASS** |
| **`sealkv-k2v2`** · `max-batch 16` | **`87.26 GiB`** | **`27.7 GiB`** | `59.0 tok/s` | `136.0` (`155.3`) | `207.6` (`231.1`) | **PASS** (`5.93 s`, `91.2` dec) | **`62.7K` (`77.4`) & `200.4K` (`65.5`) PASS** |
| **TP=4** · **`sealkv-k4v2`** (`131K`, `mb=8`) | Sharded (`TpConfig`) | — | **`102.7 tok/s`** (`123.8` `T=0`) | **`247.7`** (`277.1`) | **`409.7`** (`452.2`) | **PASS** (`3.77 s`, `87.9` dec) | — |

*(Verified gates on `744`-tok sealed prompts: `compute-sanitizer --tool memcheck` = `0 errors` + `LOSSLESS_OK`, `--probe-state` = `RESULT: EXACT N=1..=8`, `--bench-mtp` QSA + dense = `LOSSLESS_OK`, `--bench-mtp-sample` `T=1.0` = `DISTRIBUTION_OK Δ=0.0e0`, and `scripts/owner_check.py` = `exit 0`.)*

### B3. Head-to-Head Drafter Benchmark: `Stock DFlash2-NVFP4` vs [`DotH-DWarp-v2`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2) & `DWarp-v1` (Waves 1–4, TP=1 / TP=4 / TP=8)

Measured live over HTTP on `Qwen4-35B-A3B-Asym-TFQ5-3.00bpw` (`--max-seq-len 16384 --thermal-guard off`, `--release` build) across 5 standardized regimes (`code_tools` `384` tok, `math` `384` tok think-ON, `think_reas` `256` tok think-ON, `prose` `256` tok, `long_ctx` `~9.3K`-token cluster log `256` tok) at **`T=1.0, top_p=0.95, top_k=20`** (exact CUDA-graphed Leviathan / 2-stage without-replacement Pivot-Tree rejection sampling), **`T=0.0`** (100% bit-exact greedy parity), and concurrent `c=4`/`c=8`:

| Topology & Drafter Arm | `T=1.0` Macro (`pool`) `tok/s` | `T=1.0` `prose` | `T=1.0` `code` / `math` / `long_ctx` | `T=1.0` Conc | `T=0.0` Macro (`pool`) `tok/s` | `T=0.0` `prose` / `math` / `long_ctx` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TP=1** · Stock `DFlash2-NVFP4` (`B=8`) | `96.7` (`92.4`) | `64.3` | `83.4` / `130.6` / `84.6` | `134.8` (`c=4`) | `110.0` (`103.1`) | `59.1` / `137.5` / `136.2` |
| **TP=1** · Static `DWarp-v1-NVFP4` (`B=8`) | `106.1` (`101.2`) | `61.5` | `99.5` / `138.4` / `121.4` | `134.7` (`c=4`) | `105.4` (`99.7`) | `58.1` / `134.7` / `127.1` |
| **TP=1** · Static `DWarp-v1-NVFP4` (`B=16`) | `82.9` (`80.0`) | `47.4` | `93.6` / `98.7` / `90.1` | `133.6` (`c=4`) | `83.0` (`77.7`) | `43.2` / `114.4` / `92.8` |
| **TP=1** · **`DWarp-v2 + Tree-Adapt (B=8, edit=auto, auto)`** | **`112.6` (`110.4`)** *(+16.4% / +19.5%)* | **`75.6`** *(+17.6%)* | **`108.9`** / **`139.7`** / **`132.4`** | **`137.4`** (`c=4`) | **`116.0` (`110.4`)** *(+5.5% / +7.1%)* | **`67.9`** / **`140.4`** / **`142.1`** |
| **TP=1** · `DWarp-v1 + Tree-Adapt (B=8, edit=off)` | `110.2` (`110.0`) *(+14.0% / +19.0%)* | **`79.0`** *(+22.9%)* | **`118.6`** / `134.4` / `113.0` | `135.9` (`c=4`) | `114.6` (`110.1`) *(+4.2% / +6.8%)* | `67.8` / `140.8` / `133.6` |
| **TP=4** · Stock `DFlash2-NVFP4` (`B=8`) | `196.5` (`186.5`) | `113.3` | `187.0` / `248.7` / `246.2` | `256.7` (`c=4`) | `220.3` (`209.4`) | `120.7` / `278.4` / `248.4` |
| **TP=4** · Static `DWarp-v1-NVFP4` (`B=8`) | `189.9` (`183.7`) | `111.7` | `198.7` / `248.1` / `200.8` | `252.5` (`c=4`) | `222.7` (`213.0`) | `125.9` / `270.9` / `255.5` |
| **TP=4** · **`DWarp-v2 + Tree-Adapt (B=16, edit=auto, auto)`** | **`206.2` (`201.9`)** *(+4.9% / +8.3%)* | **`136.6`** *(+20.6%)* | **`211.0`** / **`270.4`** *(off)* / `229.3` | `255.9` (`c=4`) | **`224.3`** (`216.0`, `B=8`) | **`130.2`** / **`275.4`** / **`254.4`** |
| **TP=4** · `DWarp-v1 + Tree-Adapt (B=16, edit=off)` | `204.9` (`203.6`) *(+4.3% / +9.2%)* | **`142.0`** *(+25.3%)* | **`222.5`** / `250.6` / `216.9` | `254.5` (`c=4`) | **`225.7` (`219.1`)** *(+2.5% / +4.6%)* | **`138.4`** / `271.0` / **`254.8`** |
| **TP=8** · Stock `DFlash2-NVFP4` (`B=8`) | `210.3` (`206.7`) | `138.1` | `220.3` / `252.4` / `202.5` | `479.8` (`c=8`) | `244.5` (`231.7`) | `138.2` / `306.5` / `284.0` |
| **TP=8** · Static `DWarp-v1-NVFP4` (`B=8`) | `210.4` (`200.2`) | `129.0` | `188.3` / `259.2` / `268.8` | `476.4` (`c=8`) | `245.5` (`229.2`) | `130.8` / `315.8` / `297.1` |
| **TP=8** · **`DWarp-v2 + Tree-Adapt (B=16, edit=auto, auto)`** | **`234.8` (`231.7`)** *(+11.7% / +12.1%)* | **`157.9`** *(+14.3%)* | **`291.8`** / **`299.3`** / **`281.6`** | **`480.5`** (`c=8`) | **`252.8` (`240.0`)** *(+3.4% / +3.6%)* | **`149.0`** / **`331.4`** / **`290.3`** |
| **TP=8** · **`DWarp-v2 + Tree-Adapt (B=8, edit=auto)`** | **`242.7` (`237.6`)** *(+15.4% / +14.9%)* | **`156.0`** *(+13.0%)* | **`286.9`** / **`303.7`** / **`249.1`** | `479.4` (`c=8`) | **`252.8` (`242.0`)** *(+3.4% / +4.4%)* | **`150.6`** / **`317.7`** / `284.2` |
| **TP=8** · `DWarp-v1 + Tree-Adapt (B=16, edit=off)` | `218.1` (`216.9`) *(+3.7% / +4.9%)* | **`172.9`** *(+25.2%)* | `210.3` / `243.0` / `251.0` | `479.7` (`c=8`) | **`253.2` (`240.8`)** *(+3.6% / +3.9%)* | `147.9` / **`331.6`** / `282.7` |
| **TP=8** · `DWarp-v1 + Tree-Adapt (B=8, edit=off)` | `241.7` (`239.5`) *(+14.9% / +15.9%)* | **`177.7`** *(+28.7%)* | `240.8` / `302.2` / `272.3` | `463.9` (`c=8`) | `248.2` (`236.4`) *(+1.5% / +2.0%)* | `148.5` / `308.0` / **`295.4`** |

#### B4. Waves 4A–4D Live Production Highlights (`Asym-TFQ5-4.00bpw` + `DWarp-v2-NVFP4`, `k8v4`, `T = 1.0, p = 0.95, k = 20`)

| Capability (All Auto-ON by Default) | TP=1 (`1× GB10`) | TP=8 (`8× GB10`) |
| :--- | :---: | :---: |
| **Concurrent Packed DWarp `c=2 / c=3 / c=4` (`T=1.0`, graphed forest + `B=4`)** | **`133.1 / 129–145.3 / 142.2 tok/s`** *(+17%–25%)* | **`225.8 / 269.5 / 276.0 tok/s`** *(steady)* / `206.7 / 252.7 / 265.5` *(256-tok wall)* |
| **Cold QSA Sparse Prefill (`~8–9K / ~17–21K / ~31K`, Tensor-Core QSA + zero-alloc)** | **`1,973 / 2,062 / 2,048 tok/s`** *(+27%–48%)*, **3/3 Needle PASS** | **`3,637 / 3,704 / 3,672 tok/s`**, **3/3 Needle PASS** |
| **Cross-Slot GPU `PrefixPool` (`> max_batch`, KV+QSA+GDN+PLE+DWarp ring)** | **`6/6` pool hits**, `df2_carry=true`, **`0.64 ms` restore**, `97 ms` TTFT (`0` MTP) | **`2/2` pool hits (`>mb=8`)**, `df2_carry=true`, **`0.40 ms` restore** (`0` TP mismatch, `0` MTP) |
| **Seamless `c >= 5` Burst Survival (`c=6 → c=2 → c=1`)** | **`274` DWarp rounds** on survivors (**`0` MTP**); `c=8 = 174.7 tok/s` | **`248` DWarp rounds** (`long: 87–90 tok/s`, **`0` MTP**); **`c=8 = 443.9 tok/s`** |

- **Key Takeaways:**
  1. **Zero-flag auto-configuration on `DotH-DWarp-v2`:** Passing `--draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4` automatically enables `--df2-carry on` (per-slot ring bank + persistent GPU `PrefixPool`), quant/KV-aware `conf_head` Adaptive Verify Depth (`M ∈ {3, 4, 5, 6, 8, 12, 16}` + SPMD online target-quantization calibration), Dual-Block `B=8`/`B=16` + tiny `B=4` packed CUDA graphs, real Pass-2 `B=4` 2-Branch Pivot-Tree (`Tree-6`/`Tree-8`), shortlist-gated Carry-Over Edit (`--df2-edit auto` on v2; `off` on v1), CUDA-graphed `b=2..4` concurrent packed DWarp, and seamless `c >= 5` burst survival (`0` MTP fallbacks).
  2. **Side-by-side NVFP4 bake (`448 MiB` vs `765 MiB` BF16):** Preserves `~98%–100%` of `DWarp-v2`'s acceptance length while cutting round latency by `1.0–3.5 ms/r`.
  3. **Optional `--copy-span on`:** Opt-in verbatim copy drafting delivers **`227.7 tok/s`** on TP=1 and **`477.7 tok/s`** (`+11.9%`, `98.2%` copy accept) on TP=8 at `T=1.0` for repetitive code-editing workloads.

### C. Held-Out `248,320`-Vocab FP64 Fidelity Across All 7 Checkpoints (`64 × 1,024 = 65,472` tokens, `0` 32-gram overlap)

| Metric / Domain | Gold `BF16` (`113.68 GB`) | `RadixArk` `NVFP4` (`46.92 GB`) | `4.00bpw` (`34.88 GB`) | `3.33bpw` (`32.13 GB`) | `3.00bpw` (`30.75 GB`) | `2.67bpw` (`29.48 GB`) | `2.33bpw` (`28.17 GB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall `KL(p_BF16 ‖ q)` @ `T=1.0`** *(nats, ↓)* | `0` | `0.09428` | **`0.07273`** | `0.09584` | `0.11060` | `0.14763` | `0.17015` |
| — `math_think` `KL` @ `T=1.0` | `0` | `0.13396` | **`0.09785`** | **`0.12650`** | `0.13992` | `0.18644` | `0.19688` |
| — `code_tools` `KL` @ `T=1.0` | `0` | `0.11397` | **`0.09396`** | **`0.11378`** | `0.12019` | `0.14796` | `0.16509` |
| — `chat` `KL` @ `T=1.0` | `0` | `0.06050` | **`0.04701`** | `0.06580` | `0.07713` | `0.11143` | `0.13616` |
| — `prose` `KL` @ `T=1.0` *(WikiText-2)* | `0` | `0.06869` | **`0.05210`** | `0.07729` | `0.10516` | `0.14469` | `0.18247` |
| **Overall `KL(p_BF16 ‖ q)` @ `T=0.7`** *(↓)* | `0` | `0.13324` | **`0.10303`** | `0.13530` | `0.15587` | `0.20797` | `0.23856` |
| **Overall Top-1 Agreement** *(↑)* | `100.00%` | `91.35%` | **`92.51%`** | `91.15%` | `90.28%` | `88.74%` | `87.80%` |
| **WikiText-2 `prose` `PPL`** *(↓)* | `6.7427` | `6.8068` | **`6.7407`** | **`6.7259`** | **`6.7366`** | `6.7939` | `6.8542` |

*(Forward-KL `KL(p_BF16 ‖ q)` and Top-1 Agreement are primary over raw chat-domain `ΔPPL`, since Gold `BF16` assigns extreme RL-trained logits `~45–48` to `<think>` after `<|im_start|>assistant\n`, producing isolated `NLL=30–42` spikes on non-thinking held-out turns.)*

### D. Runtime `--dense-dtype` Ablation (`Asym-TFQ5-3.00bpw`, `12 × 1,024` Engine Probe)

Because all non-MoE dense weights are stored in **100% lossless BF16** inside `Asym-TFQ5` (and `RadixArk-NVFP4`), you can tune load-time dense precision via `--dense-dtype` without changing packs:

| `--dense-dtype` | Behavior | Engine `PPL` (`Δ` vs `bf16`) | TP=1 `3.00bpw` MTP `T=1.0` (`c=4`) | Recommendation |
| :--- | :--- | :---: | :---: | :--- |
| **`bf16`** | 100% lossless BF16 dense projections | `3.5100` (`+0.0000`) | `46.8` (`75.3`) tok/s | Maximum numerical parity |
| **`fp8-gdn`** *(default `auto`)* | FP8 E4M3 on GDN projections; QSA, routers & `lm_head` stay BF16 | **`3.5554` (`+0.0454`)** | **`69.5` (`119.5`) tok/s** *(+`108–159` w/ DFlash2)* | **Default production sweet spot** |
| **`nvfp4`** | Load-time NVFP4 on dense projections (`lm_head` & routers stay BF16) | `3.7294` (`+0.2194`) | `74.3` (`136.4`) tok/s | Maximum raw MTP/batch throughput |

---

## 5. Topology Sharding & Operational Notes

### Sharding geometry (ALL 6 Velo-Fabric Worlds)

| Topology | Q / KV (`24Q/2KV`) | GDN K / V (`16K/48V`) | Routed MoE (`2D = EP × IT`) | Shared Expert (`1024`) | `DFlash2` (`16Q/2KV`, `6144` inter) | `TFP5` MoE Ship/Rank |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TP=1** | `24 / 2` | `16 / 48` | `1×EP × 1×IT` (`e=256, ni=512`) | `1024` | `16Q/2KV, 6144` | `12.54 GB` (local) |
| **TP=2** | `12 / 1` | `8 / 24` | `1×EP × 2×IT` (`e=256, ni=256`) | `512` | `8Q/1KV, 3072` + vocab-TP head | `6.49 GB` |
| **TP=3** | `8 / 1*` | `[6,5,5] / 16` | `3×EP × 1×IT` (`e=85..86, ni=512`) | `[352,352,320]` | `[4,4,8]Q/1*KV, 2048` + vocab-TP | `4.41 GB` |
| **TP=4** | `6 / 1*` | `4 / 12` | `1×EP × 4×IT` (`e=256, ni=128`) | `256` | `4Q/1*KV, 1536` + vocab-TP head | `3.46 GB` |
| **TP=6** | `4 / 1*` | `[3,3,2,3,3,2] / 8` | `3×EP × 2×IT` (`e=85..86, ni=256`) | `[192,160,...]` | `[3,3,2,3,3,2]Q/1*KV, 1024` + vocab-TP | `2.38 GB` |
| **TP=8** | `3 / 1*` | `2 / 6` | `2×EP × 4×IT` (`e=128, ni=128`) | `128` | `2Q/1*KV, 768` + vocab-TP head | **`1.88 GB`** |

*(Every multi-box world `{2, 3, 4, 6, 8}` shards the 40-layer trunk, the 5-layer `DFlash2` body, the borrowed `DFlash2` `lm_head` via 1-RTT 896 B top-16 gather, AND the verify/decode logits tail via distributed vocab-parallel top-64 gather — eliminating the full-vocab `[248,320 × N]` BF16 all-gather!)*

### Key flags & notes

- **`--dense-dtype auto|bf16|fp8-gdn|nvfp4`:** Default **`auto`** selects `fp8-gdn` on `qwen4_moe`, giving `+48%` throughput over `bf16` at just `+0.045` PPL while keeping all QSA attention, routers, HC-4 mixers, shared experts, Vision ViT, and `lm_head` in exact BF16.
- **`--ple-offload none|auto|ssd` & automatic local-NVMe PLE cache (`--ple-local-cache auto|on|off`, `--ple-cache-dir`):** Default **`none`** keeps the `11.52 GB` NVFP4 PLE (`Asym-TFQ5`) or `20.48 GB` FP8 PLE (`RadixArk-NVFP4`) device-resident for zero-overhead lookup and full CUDA graphs. Pass `--ple-offload ssd` (or `--ple-offload auto`, which stays device-resident when it fits and offloads only if RAM is tight) to stream PLE rows from disk (saves `11.5–41.0 GB` UMA RAM; required for `113.68 GB` raw BF16 on 1× GB10; verified `LOSSLESS_OK`). **Zero-config NAS / HDD support:** `--ple-local-cache auto` (on by default across Qwen4, EXL3, and FP4L) automatically detects remote mounts (NFS, SMB/CIFS, FUSE, Ceph, 9P, Lustre) and rotational HDDs (`queue/rotational == 1`), stages the PLE table once to local NVMe under `<tp-cache>/ple_v1` (or `--ple-cache-dir`) with automatic LRU eviction (preserving `25 GiB` headroom) and `flock` active-server protection, and serves all warm boots in `< 1 ms` from local NVMe with zero NAS traffic during inference. No-op when `--model-dir` is already on local NVMe.
- **`--spec-source auto|mtp|dflash2|dflash2-rq|dflash2-auto|dwarp`:** `auto` uses `DFlash2` / `DWarp-v1` / `DWarp-v2` whenever `--draft-dir` is passed and falls back cleanly to bundled `MTP.0` otherwise. `DWarp` artifacts (`dwarp_version: "qwen4-dwarp-v1"`) are auto-detected (even if `--spec-source dflash2` is kept), run CUDA-graphed lossless Top-64 / 2-stage without-replacement Pivot-Tree Leviathan rejection sampling at `T > 0`, auto-enable `--df2-carry on`, `--df2-adapt on`, `--df2-dual-block on`, `--df2-tree-adapt on`, `--df2-tree-pass2 on` (`DWarp-v2`), and `--df2-edit auto` (`DWarp-v2`; `off` on `DWarp-v1`), with TP-aware block sizing (`B=8` on TP=1, `B=16` on TP≥2), CUDA-graphed `b=2..4` packed multi-lane verify (`B=4` tiny graphs at `c=4`), and seamless `c >= 5` burst survival (lazy Phase-B tap staging + batched flush, `0` MTP fallbacks). All flags ride `TpConfig` cleanly to zero-config `--node` workers.
- **`--prefix-pool-gb <GiB>` (default `32`) & `--prefix-pool-floor-gb <GiB>` (default `20` on TP=1) & `--qsa-scalar`:** With `--prefix-cache on`, evicted physical slots are archived into a persistent cross-slot GPU `PrefixPool` (KV + QSA raw keys + GDN + PLE + DWarp `SavedSlotRing` snapshots for both prompt-end checkpoint and verbatim frontier) and restored onto any free slot in `0.40–0.64 ms` with full `df2_carry=true` (`--prefix-pool-gb 0` disables; TP>1 enforces deterministic cap-only SPMD eviction). SM121a BF16 Tensor-Core QSA sparse prefill (`gqa_attn_sel_prefill_tc`) is enabled by default (`--qsa-scalar` forces the scalar fallback).
- **OpenAI API surface:** Full `/v1/chat/completions`, `/v1/completions`, `tools` (Qwen4 XML `<tool_call><function=...>...</function></tool_call>`), `image_url` Vision ViT, `chat_template_kwargs: {"enable_thinking": false|true}`, `reasoning_effort: "none"|"minimal"|"low"|"medium"|"high"`, `stop` sequences, and Prometheus `/metrics` (inspectable with `scripts/owner_check.py --base http://127.0.0.1:9000`).
- **No environment variables:** All configuration is passed via CLI flags and shipped automatically from the head to peer nodes.

---

## 6. Credits & References

- **Base Model:** Qwen Team (Alibaba) — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0).
- **Latest `VeloQ1` Pack & `DotH-DWarp-v2` Drafter:** DotH — [`doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw`](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw) (`25.0 GB`), uniform `Asym-TFQ5` 5-tier ladder (`2.33`–`4.00 bpw`), pre-baked NVFP4 [`doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4) (`448 MiB`), and BF16 source [`doth4580/Qwen4-35B-A3B-DotH-DWarp-v2`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2) (`765 MiB`, Apache-2.0; warm-started from `RadixArk/Qwen4-35B-A3B-Dflash2`).
- **ModelOpt NVFP4 & Stock Causal `DFlash2` Drafter:** RadixArk — [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (pre-baked NVFP4: [`doth4580/Qwen4-35B-A3B-Dflash2-NVFP4`](https://huggingface.co/doth4580/Qwen4-35B-A3B-Dflash2-NVFP4)).
- **Mixed-Readout `DFlash2` Tap Insight for Qwen4 HC-4:** `drowzeys` — [`keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark`](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark).
- **`Asym-TFQ5` Methodology & Trellis Lineage:** *SealKV* (Yang, Dao, Netravali, Saha, & Balın, [`arXiv:2612.02036`](https://arxiv.org/abs/2612.02036), 2026); *CPTC* (Balın, [`arXiv:2611.22019`](https://arxiv.org/abs/2611.22019), 2026); *QTIP* & *QuIP#* (Tseng et al., NeurIPS/ICML 2024); *QuIP* (Chee et al., NeurIPS 2023); *GPTQ* (Frantar et al., ICLR 2023); *QuaRot* (Ashkboos et al., NeurIPS 2024); Ledoit & Wolf (2004); `TFP5` v5 / `PWV5` v5 container specification (Ash Hart / `TensorFold`); Speculative Decoding (Leviathan, Kalman, & Matias, ICML 2023).
- **Companion Guides:** [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md), [ERGO_SETUP.md](ERGO_SETUP.md).
