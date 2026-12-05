# Amazon-FMR/Ergo (1.1T / 56.9B Active Asymmetric `TFQ5` + `SealKV` & MXFP4 MoE) + Ergo-DSpark Setup Guide

> [!IMPORTANT]
> **GPU Status: LIVE-VERIFIED ON ALL FULL 1.1T CHECKPOINTS — `doth4580/Ergo-Asym-TFQ5-3.0bpw` (`426.4 GiB` Asymmetric `2.5 / 3.5 bpw` Hessian-GPTQ `TFQ5` v5, PRIMARY RECOMMENDED) AND `Amazon-FMR/Ergo` (`626 GB` Native OCP MXFP4) + `Amazon-FMR/Ergo-dspark` — ACROSS `8×`, `6×`, AND `4×` NVIDIA GB10 (`sm_121a`, Velo-Fabric Dual-Rail RoCEv2).**
>
> - **`doth4580/Ergo-Asym-TFQ5-3.0bpw` (`426.4 GiB`, Primary Recommended for `TP=8` / `TP=6` / `TP=4`):**
>   - **Why Recommended over `TensorFold/Ergo-TFQ-Balanced`:** Identical `426.4 GiB` (`3.00 bpw`) footprint and kernel speed, **zero** collapsed experts (`Ergo-TFQ-Balanced` has 7 exploded `down_proj` experts down to `-94.28 dB`), **`2.10×` lower `down_proj` weight MSE (`+3.22 dB`)**, real `ReLU²` activation-Hessian GPTQ feedback (`37.80 dB` `down_proj` `H_SNR`, held-out `PPL = 2.7350`), and up to **`+25.7%`–`+26.9%` higher `Ergo-dspark` speculative decode speed** from matching the `BF16` teacher's logits faithfully.
>   - **`TP=8` + `131K` `SealKvK4V2` + Hub-Steered $C_8(1,3)$ `EP` (`m=20`):** **`35.0 tok/s`** `<ctrl1>` `T=0.7` mean (`40.1 tok/s` Math, `38.4 tok/s` Rust), **`40.75 tok/s`** at `T=0.6` with full OpenAI penalties (`acc = 73.3%`), **`51.07 tok/s`** `T=0.0` greedy (`g = 4.20`), **`725.5 pf_tok/s`** `OOB-1` cold prefill (`6.1K`), **`636.0` / `633.9 pf_tok/s`** at `23.6K` / `41.4K` with **`100%` exact Needle recall**, **`10,681.7 eff_tok/s` (`564 ms` TTFT)** warm UMA prefix-snapshot restore, and **`4.31–4.79 ms`** Tensor Core `DSpark` draft (`--max-seq-len 131072`, `4×` larger context in `3.05×` less KV RAM/tok than `bf12`).
>   - **`TP=6` (`m=16`, $C_6(1,2)$) & `TP=4` (`m=0`, 4× GB10s!):** **`34–35 tok/s`** live HTTP at `TP=6` (`64K` `SealKvK4V2`), and full 1.1T serving on just **4× 128 GiB GB10s** (`27+ tok/s` greedy, `20+ tok/s` `T=0.7`, `399+ pf_tok/s` prefill).
> - **`Amazon-FMR/Ergo` (`626 GB` Native OCP MXFP4):**
>   - **`TP=8` `inner-tp`:** `0.00000` bit-exact `M=1/9/16` parity, **`37.24 ms` (`26.86 tok/s`) raw `M=1`**, **`34.4–40.2 tok/s`** live HTTP at `T=0.7`, **`30.2–30.8 tok/s`** in 100% lossless `bf12` dense.
>   - **`TP=6` Balanced `inner-tp` (`[672×4, 704×2]`):** `0.00000` bit-exact parity, **`29.1–33.1 tok/s`** live HTTP (`nvfp4`) and **`24.9–26.3 tok/s`** in 100% lossless `bf12` dense.

---

## 1. Architecture & Recommended Packs

| Component | Hugging Face Repo | Size on Disk | Supported Topologies & Notes |
| :--- | :--- | :--- | :--- |
| **Target — Asymmetric `TFQ5` v5 (Primary Recommended)** | [`doth4580/Ergo-Asym-TFQ5-3.0bpw`](https://huggingface.co/doth4580/Ergo-Asym-TFQ5-3.0bpw) | **426.4 GiB** (`11` lossless `FP32`/`BF16` `.safetensors` + `63` `moe_L01..L63.tffp5`, `32,256` MoE tensors) | **`TP=8`, `TP=6`, AND `TP=4` (4× 128 GiB GB10!).** Sensitivity-asymmetric `2.5 bpw up_proj` (`rx2=5`) + `3.5 bpw down_proj` (`rx2=7`) `L=16` Viterbi trellis with real `ReLU²` activation-Hessian GPTQ feedback (`37.80 dB` `down_proj` `H_SNR`, `0` corrupted experts, `PPL = 2.7350`). Pair with **`--ergo-kv-dtype sealkv-k4v2`**, **`--ergo-moe-layout ep --ergo-ep-mirror 20`** (`TP=8`) / **`16`** (`TP=6`) / **`0`** (`TP=4`), and **`--ergo-spectr on --ergo-tree-budget 7`**. *(Legacy `TensorFold/Ergo-TFQ-Balanced` also remains supported.)* |
| **Target — Native OCP MXFP4** *(Stock QAT weights, fastest bare `M=1` at `TP=8`)* | [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) | **626 GB** (`584 GiB`, `65` shards, `1,275` tensors) | **`TP=8` & `TP=6`.** Stock native OCP MXFP4 (`e2m1` + `ue8m0`, block-32). Dense matrices auto-pack losslessly to **`bf12`** by default, or opt-in per-row **`4/6-MSE NVFP4`** (`--ergo-dense-dtype nvfp4`, keeping `output.weight` lossless in `bf12` via `--ergo-head-dtype auto`). |
| **Speculative Drafter** *(Works with ALL packs)* | [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) | **6.48 GB** (`62` tensors, BF16) | 5-layer Qwen3 SwiGLU block-8 DSpark drafter (`SWA=32768` w/ 8:1 GQA Tensor Core `ergo_dspark_attn_gqa8_tc`, NeoX RoPE, Markov rank `256`). Auto-quantizes at load time to **per-row `gs_row` `4/6-MSE NVFP4`** + **`MXFP8` `draft_output`** (`--ergo-draft-head auto`, **`4.3–4.8 ms`** single-DMA CUDA-graphed draft pass). |

### Key Model & Engine Facts
- **Parameters:** `1,105.6B` total / `56.91B` active per token (`64` layers: `1` dense layer-0 `ReLU²` FFN + `63` MoE layers with `256` routed experts top-8 + `1` shared expert).
- **Attention & `SealKV` Hybrid Cache:** `64 Q / 8 KV` (`HD=128`), **48 local SWA-512 layers** (L2-pinned `BF12` ring, GPT-J interleaved RoPE) + **16 global NoPE layers** (`layers 3, 7, ..., 63`, up to 1M context). With `--ergo-kv-dtype sealkv-k4v2`, global layers use `[BF16 Sink-128 | Sealed B=16 RHT-128 + 16-Tok BMS + Exact L=10 1,024-State Viterbi Trellis (3.69 bpw) | BF16 Tail-Ring-4096]`, cutting global KV memory by **`3.05×` vs `bf12`** (`4.05×` vs `bf16`) with `cos = 0.99987` numerical fidelity and `40×` lower error than 8-bit `FP8` KV.
- **Wide `OOB-1` Prefill & Hub-Steered `EP`:** `2,048`-token un-chunked MoE prefill sweeps with sequence-sharded `FP32` residual across all 64 layers (`725.5 pf_tok/s` at `6K`, `634–636 pf_tok/s` at `24K–41K`) + Frobenius-norm hub-steered Two-Chord Circulant $C_8(1,3)$ expert mirroring.
- **Chat Protocol:** SentencePiece/BPE 262,144 vocab (`add_bos_token: false`, automatic HF `tokenizers >= 0.20` pair-array merges upgrade) with `<ctrl0>`/`<ctrl100>` turn framing, `<ctrl1>`/`<ctrl2>` reasoning, `<ctrl3>`/`<ctrl4>` JSON tool calls, strict `sanitize_control_tokens` prompt-injection isolation, dual stop IDs `{1, 248}`.

---

## 2. Measured Live Benchmarks on Real 1.1T Ergo + `Ergo-dspark` (NVIDIA GB10 Cluster)

### A. `doth4580/Ergo-Asym-TFQ5-3.0bpw` (`426.4 GiB` Asymmetric `TFQ5` v5 + `131K` `SealKvK4V2`) — Live `TP=8` OpenAI HTTP `--server`

| Workload / Suite (`TP=8`, `ep_mirror=20`, `sealkv-k4v2` `131K`, `spectr=on, budget=7, tau=0.30`) | Sampling / Context | `acc %` / Mean `g` | `draft` / `verify` (`ms`) | Throughput / Result |
| :--- | :---: | :---: | :---: | :---: |
| **`<ctrl1>` 4-Workload Sampled Reasoning Suite** *(Math, Rust, JSON, `ReLU²` Prose)* | `T=0.7, top_p=0.95` | `53.2%` / `2.52` | `4.62` / `67.45 ms` | **`34.98 tok/s` mean** (**`40.06` Math**, **`38.41` Rust**, `35.55` JSON, `34.22` Prose) |
| **Round-2 4-Workload Sampled Matrix** *(384 tok: C/Rust, Python, `<ctrl1>` Phil, Story)* | `T=0.7, top_p=0.95` | `48.1%` / `2.15` | `4.63` / `64.66 ms` | **`31.04 tok/s` mean** (`34.06` C/Rust, `34.08` Py, `30.43` Phil, `25.57` Story) |
| **Sampled + Full OpenAI Penalties** *(Rust Binary Search)* | `T=0.6, rep=1.05, freq=0.20, pres=0.10` | **`73.3%` / `2.69`** | **`4.49`** / `62.27 ms` | **`40.75 tok/s`** (`+25.7%` faster than `Ergo-TFQ-Balanced`!) |
| **High-Entropy Sampled** *(Python Merge Sort / `<ctrl1>` Reasoning)* | `T=1.0, top_p=0.99` | `59.5%` / `2.56` | `4.79` / `65.85 ms` | **`36.57 tok/s`** (`29.54 tok/s` `<ctrl1>` code; `48.5 tok/s` linear `spectr=off`) |
| **Greedy `T=0.0` Code** *(Iterative C AVL Tree, 256 tok)* | `T=0.0` | **`71.5%` / `4.20`** | `4.85` / `78.61 ms` | **`51.07 tok/s`** (`+26.9%` faster than `Ergo-TFQ-Balanced`!) |
| **`6.1K`-Token Cold Prefill + `SealKvK4V2` Decode + Needle** | `6,081` prompt tok (`T=0.7`) | `60.7%` / `3.20` | `5.25` / `84.74 ms` | **`725.5 pf_tok/s`** (`8.38s` TTFT) · **`36.44 tok/s` decode** · `100%` Needle Hit |
| **`6.0K` System-Prefix Warm Hit (`SealKvK4V2` UMA Snapshot)** | `6,024` prompt tok (`T=0.7`) | `36.9%` / `2.92` | `4.50` / `87.59 ms` | **`10,681.7 eff_tok/s`** (**`564.0 ms` TTFT** = **`15.1×` faster!**) · **`34.54 tok/s`** |
| **`23.6K`-Token Cold Prefill + `SealKvK4V2` Decode + Needle** | `23,577` prompt tok (`T=0.7`) | `38.6%` / `2.61` | `6.04` / `100.40 ms` | **`636.0 pf_tok/s`** (`37.07s` TTFT) · **`25.04 tok/s` decode** · `100%` Needle Hit |
| **`41.4K`-Token Cold Prefill + `SealKvK4V2` Decode + Needle** | **`41,429` prompt tok** (`T=0.7`) | `48.8%` / `2.72` | `6.68` / `89.22 ms` | **`633.9 pf_tok/s`** (`65.36s` TTFT) · **`28.99 tok/s` decode** · `100%` Needle Hit |

### B. `Amazon-FMR/Ergo` (Stock `626 GB` Native OCP MXFP4) — Live OpenAI HTTP `--server` & Probes (`TP=8` & `TP=6`)

| Topology & Config | Live UMA Free / Parity | Raw `M=1` / `M=9` | Live HTTP `T=0.7` (cold / warm) | Live HTTP `T=1.0` / `T=0.6+Pen` / `T=0.0` | `4K` Prefill & Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TP=8` `inner-tp` · `nvfp4` (`head=bf12`) · `32K` KV** | **`40–42 GiB`** free / **`0.00000`** | **`37.24 ms`** (**`26.86 tok/s`**) / `95.90 ms` | **`40.17` / `34.41 tok/s`** | **`35.50`** / **`28.06`** / **`38.30 tok/s`** | `235.1 pf_tok/s` (`34.30 tok/s`) |
| **`TP=8` `inner-tp` · `bf12` dense · `32K` KV** *(Lossless Dense)* | **`38–40 GiB`** free / **`0.00000`** | `57.51 ms` (`17.39 tok/s`) / `110.78 ms` | **`30.80` / `30.21 tok/s`** | **`29.83`** / **`21.36`** / **`27.60 tok/s`** | `205.7 pf_tok/s` (`26.64 tok/s`) |
| **`TP=6` `inner-tp` · `nvfp4` (`head=bf12`) · `8K` KV** *(Balanced 32-ch)* | **`14–21 GiB`** free / **`0.00000`** | **`48.44 ms`** (**`20.64 tok/s`**) / `108.48 ms` | **`30.94` / `29.10 tok/s`** | **`33.08`** / **`22.61`** / **`31.63 tok/s`** | `195.3 pf_tok/s` (`25.69 tok/s`) |
| **`TP=6` `inner-tp` · `bf12` dense · `8K` KV** *(Lossless Dense)* | **`11–18 GiB`** free / **`0.00000`** | `74.40 ms` (`13.44 tok/s`) / `135.31 ms` | **`24.86` / `26.33 tok/s`** | **`21.94`** / **`17.37`** / **`25.59 tok/s`** | `173.0 pf_tok/s` (`23.35 tok/s`) |

---

## 3. Cluster Sizing & Memory Footprint on NVIDIA GB10 (128 GiB UMA/box)

| Pack & Topology | Min Boxes | Weights/Box | Recommended KV & Context | Recommended Use |
| :--- | :---: | :---: | :---: | :--- |
| **`Ergo-Asym-TFQ5-3.0bpw` `TP=8` (`Hub-EP m=20`, `nvfp4`/`bf12`)** | **8 × GB10** | **`70.7` / `72.9 GiB`** | **`sealkv-k4v2` (`131,072` ctx)** | **Primary production serving** (`35–51 tok/s`, `634–726 pf_tok/s`, `29 GiB+` free UMA/box) |
| **`Ergo-Asym-TFQ5-3.0bpw` `TP=6` (`Hub-EP m=16`, `nvfp4`/`bf12`)** | **6 × GB10** | **`83.8` / `86.2 GiB`** | **`sealkv-k4v2` (`65,536` ctx)** | Fast 6-box serving (`34–35 tok/s` `nvfp4`, `25–26.5 tok/s` `bf12`) |
| **`Ergo-Asym-TFQ5-3.0bpw` `TP=4` (`EP m=0`, `nvfp4`)** | **4 × GB10** | **`99.9 GiB`** | **`sealkv-k4v2` (`32,768` ctx)** | **Full 1.1T model on 4× desktop GB10s!** (`20–27 tok/s` live HTTP, `4×` context w/ SealKV) |
| **Stock MXFP4 `TP=8` (`inner-tp`, `nvfp4`/`bf12`)** | **8 × GB10** | `72.0` / `75.5 GiB` | `sealkv-k4v2` (`65K–131K`) or `bf12` (`32K`) | Native QAT MXFP4 serving (`34–40 tok/s` `nvfp4`, `30–31 tok/s` `bf12`, `0.00000` parity) |
| **Stock MXFP4 `TP=6` (`inner-tp`, `nvfp4`/`bf12`)** | **6 × GB10** | `96.0` / `100.2 GiB` | `sealkv-k4v2` (`32K`) or `bf12` (`8K`) | Stock MXFP4 6-box serving (`29–33 tok/s` `nvfp4`, `25–26 tok/s` `bf12`) |
| **`TP=1` (4-Layer Slice)** | 1 × GB10 | ~41 GiB (4L) | `bf12` / `sealkv-k4v2` | Single-box bring-up & real-weight parity testing via `--ergo-slice-pack` |

> [!TIP]
> **Storage check before downloading:** `doth4580/Ergo-Asym-TFQ5-3.0bpw` needs `~440 GB` free on the head box (`Amazon-FMR/Ergo` MXFP4 needs `~650 GB`). Peer nodes only receive their pre-sliced rank shard via the Velo-Fabric blob cache — subsequent launches attach in `~0.4–1 s`!

---

## 4. Download (Head Box Only)

```bash
# Option A (Primary Recommended — 426.4 GiB Asymmetric 2.5/3.5 bpw Hessian-GPTQ TFQ5, unlocks TP=4 / TP=6 / TP=8):
hf download doth4580/Ergo-Asym-TFQ5-3.0bpw --local-dir ~/models/doth4580/Ergo-Asym-TFQ5-3.0bpw

# Option B (Stock 626 GB native OCP MXFP4 — TP=6 / TP=8):
hf download Amazon-FMR/Ergo --local-dir ~/models/Amazon-FMR/Ergo

# Speculative Drafter (6.48 GB — works with ALL packs):
hf download Amazon-FMR/Ergo-dspark --local-dir ~/models/Amazon-FMR/Ergo-dspark
```

---

## 5. Launch Recipes

### Step 1: Start Peer Nodes (on ranks 1..N-1)
```bash
./gb10_inference --node --port 29500
```

### Step 2A (`Ergo-Asym-TFQ5-3.0bpw`, Primary Recommended): 8-Box `131K`-Context Peak Serving (`TP=8`, `SealKvK4V2`, `Hub-EP m=20`, `35–51 tok/s`, `634–726 pf_tok/s`)
```bash
./gb10_inference --server --port 9000 \
  --model-dir ~/models/doth4580/Ergo-Asym-TFQ5-3.0bpw \
  --ergo-draft ~/models/Amazon-FMR/Ergo-dspark \
  --ergo-moe-layout ep --ergo-ep-mirror 20 \
  --ergo-dense-dtype nvfp4 --ergo-head-dtype auto \
  --ergo-kv-dtype sealkv-k4v2 \
  --ergo-spectr on --ergo-tree-budget 7 \
  --ergo-draft-dtype nvfp4 --ergo-draft-head auto --ergo-draft-tau 0.30 --ergo-markov-top-s 256 \
  --max-seq-len 131072 --tp 8 \
  --nodes 192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard on
```
*(For **100% lossless dense precision** at `TP=8`, swap `--ergo-dense-dtype nvfp4 --ergo-head-dtype auto` to `--ergo-dense-dtype bf12`. For even tighter global KV footprint at `256K+` context, pass `--ergo-kv-dtype sealkv-k2v2` (`2.69 bpw`).)*

### Step 2B (`Ergo-Asym-TFQ5-3.0bpw`): 6-Box Serve (`TP=6`, `SealKvK4V2` `64K`, `Hub-EP m=16`, `34–35 tok/s` @ `T=0.7`)
```bash
./gb10_inference --server --port 9000 \
  --model-dir ~/models/doth4580/Ergo-Asym-TFQ5-3.0bpw \
  --ergo-draft ~/models/Amazon-FMR/Ergo-dspark \
  --ergo-moe-layout ep --ergo-ep-mirror 16 \
  --ergo-dense-dtype nvfp4 --ergo-head-dtype auto \
  --ergo-kv-dtype sealkv-k4v2 \
  --ergo-spectr on --ergo-tree-budget 7 \
  --ergo-draft-dtype nvfp4 --ergo-draft-head auto --ergo-draft-tau 0.30 --ergo-markov-top-s 256 \
  --max-seq-len 65536 --tp 6 \
  --nodes 192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.16:29500 \
  --thermal-guard on
```

### Step 2C (`Ergo-Asym-TFQ5-3.0bpw`): 4-Box Serve — Full 1.1T Model on 4× GB10 (`TP=4`, `EP m=0`, `SealKvK4V2` `32K`, `20–27 tok/s` / `399+ pf_tok/s`)
```bash
./gb10_inference --server --port 9000 \
  --model-dir ~/models/doth4580/Ergo-Asym-TFQ5-3.0bpw \
  --ergo-draft ~/models/Amazon-FMR/Ergo-dspark \
  --ergo-moe-layout ep --ergo-ep-mirror 0 \
  --ergo-dense-dtype nvfp4 --ergo-head-dtype auto \
  --ergo-kv-dtype sealkv-k4v2 --ergo-spectr on --ergo-tree-budget 7 \
  --ergo-draft-dtype nvfp4 --ergo-draft-head auto --ergo-draft-tau 0.30 --ergo-markov-top-s 256 \
  --max-seq-len 32768 --tp 4 \
  --nodes 192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard on
```

### Step 2D (Stock MXFP4): 8-Box & 6-Box Serve (`TP=8` `34–40 tok/s` / `TP=6` `29–33 tok/s`)
```bash
# TP=8
./gb10_inference --server --port 9000 \
  --model-dir ~/models/Amazon-FMR/Ergo \
  --ergo-draft ~/models/Amazon-FMR/Ergo-dspark \
  --ergo-moe-layout inner-tp \
  --ergo-dense-dtype nvfp4 --ergo-head-dtype auto \
  --ergo-kv-dtype sealkv-k4v2 --ergo-spectr off --ergo-draft-tau 0.30 \
  --ergo-draft-dtype nvfp4 --ergo-markov-top-s 256 \
  --max-seq-len 65536 --tp 8 \
  --nodes 192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard on

# TP=6
./gb10_inference --server --port 9000 \
  --model-dir ~/models/Amazon-FMR/Ergo \
  --ergo-draft ~/models/Amazon-FMR/Ergo-dspark \
  --ergo-moe-layout inner-tp \
  --ergo-dense-dtype nvfp4 --ergo-head-dtype auto \
  --ergo-kv-dtype sealkv-k4v2 --ergo-spectr off --ergo-draft-tau 0.30 \
  --ergo-draft-dtype nvfp4 --ergo-markov-top-s 256 \
  --max-seq-len 32768 --tp 6 \
  --nodes 192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.16:29500 \
  --thermal-guard on
```

---

## 6. CLI Flags Reference

| Flag | Values / Default | Purpose |
| :--- | :--- | :--- |
| `--ergo-moe-layout` | `inner-tp` (default) \| `ep` | Inner-channel MoE sharding (default for stock MXFP4) vs expert-parallel (`ep`, recommended with `--ergo-ep-mirror` on `doth4580/Ergo-Asym-TFQ5-3.0bpw`) |
| `--ergo-ep-mirror` | `0` (default) \| `<N>` | Hub-steered Two-Chord Circulant `EP` mirrored expert count per rank per layer (`20` @ `TP=8` $C_8(1,3)$, `16` @ `TP=6` $C_6(1,2)$, `0` @ `TP=4`): degree-4 diameter-2 graph + `<1 µs` exact min-max augmenting-path flow |
| `--ergo-kv-dtype` | `bf12` (default) \| `sealkv` \| `sealkv-k4v2` \| `sealkv-k2v2` \| `bf16` \| `fp8` | Hybrid KV cache storage (`48×SWA-512` `BF12` + `16×Global`). **`sealkv-k4v2` (`3.69 bpw`, recommended for `64K–131K+`)** & **`sealkv-k2v2` (`2.69 bpw`)** seal 16-token global KV blocks via RHT-128 + 16-tok BMS + exact 1,024-state `L=10` Viterbi trellis |
| `--ergo-tfq5-prefill` | `fp8` (default) \| `fp16` | `TFQ5` wide-prefill (`2,048`-row `OOB-1`) Tensor Core path (`fp8` hits **`634–725.5 pf_tok/s`** at `TP=8`; `fp16` gives `cos=0.999982`) |
| `--ergo-spectr` | `off` (default) \| `on` | Fixed-budget shallow 3-branch duplicate-free SpecTr lossless tree verification (`on` + `--ergo-tree-budget 7` hits **`51.1 tok/s` greedy, `40.8 tok/s` `T=0.6+pen`, `35–40 tok/s` `T=0.7`**) |
| `--ergo-tree-budget` | `7` (default) \| `0` \| `5..=12` | Hard verify row budget `1 + L_A + L_B + L_C <= B_max` when `--ergo-spectr on` (`7` or `8` keeps verification inside a single `8`-row MMA tile) |
| `--ergo-dense-dtype` | `bf12` (default) \| `bf16` \| `mxfp8` \| `nvfp4` | Dense linear storage format (`bf12` is 100% 0-ULP lossless with last-CTA Split-K; `nvfp4` is per-row `gs_row` fragment-native B32 `4/6-MSE` for peak speed) |
| `--ergo-head-dtype` | `auto` (default) \| `bf12` \| `bf16` \| `mxfp8` \| `nvfp4` | Target `output.weight` (`lm_head`) format: `auto` protects `output.weight` in lossless `bf12` even when `--ergo-dense-dtype nvfp4` is active |
| `--ergo-draft` / `--draft-dir` | `<PATH>` | Path to `Amazon-FMR/Ergo-dspark` checkpoint directory |
| `--ergo-draft-dtype` | `nvfp4` (default) \| `bf12` \| `bf16` | Load-time weight format for `Ergo-dspark` layers (per-row `gs_row` B32 `4/6-MSE NVFP4` default + 8:1 GQA Tensor Core `SWA-32768` attention, **`4.3–4.8 ms` draft**) |
| `--ergo-draft-head` | `auto` (default) \| `bf12` \| `mxfp8` \| `nvfp4` | Dedicated `Ergo-dspark` `output.weight` format (`auto` selects fragment-native B32 `mxfp8`) |
| `--ergo-draft-tau` | `0.20` (float) | Confidence-head cumulative survival threshold (`0.30` recommended for production serving; `0` disables truncation) |
| `--ergo-markov-top-s` | `256` (int) | Per-rank zero-underfill shortlist size (`256`/rank = `2,048` global candidates @ `TP=8`) |
| `--ergo-ulysses-min` | `512` (int) | Minimum prompt tokens to activate Sequence-Parallel / Ulysses prefill (`OOB-1` sharded residual) |
| `--ergo-tail-skip` | `0.0` (float) | Opt-in router tail-expert pruning ratio (`0.0` = exact top-8 default) |
| `--ergo-stage-cache` | `auto` (default) \| `on` \| `off` | Zero-extra-RAM streaming flat binary NVMe cache (`ERGOSTG6`, `~/.cache/gb10_tp/ergo_stage_v1/`) |
| `--ergo-gen-synth` | `--out <DIR> [--draft-dir <D>]` | Generate tiny deterministic synthetic Ergo + DSpark safetensors (CPU-only) |
| `--ergo-slice-pack` | `--model-dir <SRC> --out <DST> [--layers 4]` | Build an N-layer bring-up slice pack with `<5 GB` peak RAM (fits 1× GB10) |
| `--probe-ergo-cpu` | `--model-dir <DIR> [--draft-dir <D>]` | Run deterministic CPU FP32 reference oracle verification (0 GPU) |
| `--probe-ergo-gpu` | `--model-dir <DIR> [--draft-dir <D>] [--tp N]` | GPU parity vs CPU FP32 oracle, `M=1` vs `M=9` batch invariance, and 1-command A/B timing |

---

## 7. Quick Verification & Health Checks

```bash
# Health & model metadata (max_model_len = 131072)
curl -s http://127.0.0.1:9000/health
curl -s http://127.0.0.1:9000/v1/models

# Sampled streaming chat completion (T=0.70, top_p=0.95 — lossless SpecTr + SealKvK4V2 active)
curl -N http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Ergo-Asym-TFQ5-3.0bpw","messages":[{"role":"user","content":"Write a lock-free SPSC ring buffer in Rust."}],"temperature":0.7,"top_p":0.95,"max_tokens":512,"stream":true}'
```
