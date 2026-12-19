# RecursiveSI Flint 1.1 (`Asym-TFQ5-3.0bpw`, `NVFP4`, & Lossless `Bf12`) + `Flint-DFlash2` — step-by-step setup

This guide walks through bringing up **[RecursiveSI/flint-v1.1](https://huggingface.co/RecursiveSI/flint-v1.1)** (`39.8B` total / `2.5B` active MoE coding-agent model, `49` hybrid layers: `35` SWA-513 + `14` NoPE full-attention, `256` routed SwiGLU experts top-6 + ungated shared expert, learned attention sinks, `150,144` vocab) on **VeloEngine** (`gb10_inference`) across **all 6 Velo-Fabric topologies — TP=1, TP=2, TP=3, TP=4, TP=6, and TP=8**.

> **100% Lossless Sampled (`T > 0`) Speculation:** All three checkpoint formats (`Asym-TFQ5-3.0bpw`, official `flint-v1.1-nvfp4`, and lossless stock `flint-v1.1` `Bf12`) run CUDA-graphed **`incoai/Flint-DFlash2`** with **exact Real-Q Leviathan rejection sampling** at `temperature > 0` (`T = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p`, full OpenAI penalties, and `<think>`-aware `json_schema` FSM masking) plus hybrid `COPYPF` replay — with **zero greedy-only gating**, **63/63 PDL (`griddepcontrol.wait`) SM121a kernels**, **`0` PTX `.local` spills**, and **`26/26` `family_caps`** parity.

### Checkpoint Options (Quality vs. Footprint & Speed)

| Checkpoint / Hugging Face Repo | Format & Non-MoE Trunk | GPU Footprint (TP=1) | `KL(T=1.0)` ↓ | TP=1 `T=1.0` Plain (`M=1`) | TP=1 `T=1.0` + `DF2` Math `<think>` | TP=1 `T=1.0` `B=4` / `COPYPF` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **[`doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw`](https://huggingface.co/doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw)** + `--flint-stock-weights nvfp4` *(Fastest High-Quality Sweet Spot)* | `Asym-TFQ5` (`2.5/3.0/3.5 bpw`) MoE + `NVFP4` trunk (`BF16` embed/routers/norms/sinks) | **`15.95 GB`** | — *(fast hybrid)* | `113.4 tok/s` | **`160.8`** (`169.5` pk) tok/s | **`255.8`** / **`581.2`** tok/s |
| **[`doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw`](https://huggingface.co/doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw)** *(Exact Spec Default)* | `Asym-TFQ5` (`2.5/3.0/3.5 bpw`) MoE + 0-ULP lossless `Bf12` non-MoE trunk | **`17.47 GB`** | **`0.399781`** *(`-36.7%` vs NVFP4)* | `52.7 tok/s` | `94.0` (`111.3` pk) tok/s | `145.9` / `400.3` tok/s |
| **[`RecursiveSI/flint-v1.1-nvfp4`](https://huggingface.co/RecursiveSI/flint-v1.1-nvfp4)** *(Official ModelOpt NVFP4)* | ModelOpt `W4A16_NVFP4` (`3.7 s` warm `O_DIRECT` stage-cache load) | `22.86 GB` | `0.631404` | **`116.1 tok/s`** | **`165.1`** (**`184.9` pk**) tok/s | `246.3` / `545.5` tok/s |
| **[`RecursiveSI/flint-v1.1`](https://huggingface.co/RecursiveSI/flint-v1.1)** *(Lossless Gold Reference)* | Raw `BF16` (`79.6 GB` disk) → **0-ULP lossless `Bf12` B32** (`-25%` DRAM) | `59.99 GB` | **`0`** *(exact)* | `43.2 tok/s` | `67.0` (`74.4` pk) tok/s | `91.4` / `225.7` tok/s |

- **Why `Flint-v1.1-Asym-TFQ5-3.0bpw` wins:** Delivers **`36.7%` lower held-out Forward-KL** than official `RecursiveSI/flint-v1.1-nvfp4` (`0.399781` vs `0.631404`, and **`-51.5%` on `<think>` math**) while being **`20.2%` smaller** (`18.25 GB` vs `22.89 GB`). Adding `--flint-stock-weights nvfp4` shrinks GPU memory to **`15.95 GB`** (`~1.23 GB` active/tok) and hits **`160.8 tok/s` math**, **`255.8 tok/s` `B=4`**, and **`581.2 tok/s` Hybrid `COPYPF+DF2`** on a single GB10!
- **Architecture:** `49` layers (`2` dense SwiGLU layers `L00–L01` + `47` routed MoE layers `L02–L48` with `256` experts top-6 + ungated shared expert), `35` SWA-513 + `14` NoPE full-attention layers (`32` Q / `4` KV heads, `8:1` GQA, per-head `q_norm`/`k_norm`, learned attention sinks), hidden `2048`, vocab `150,144`. **Text-only** (multimodal content parts return clean HTTP `400`).

> **The head ships only the shards each node needs — you do not copy the model or `Flint-DFlash2` to peer nodes.**
> The head plans every rank's shard and streams weights + `Flint-DFlash2` automatically over Velo-Fabric into `~/.cache/gb10_tp` on each peer.

---

## 1. The files you need

### Binary (every machine)

Copy the exact same static `gb10_inference` binary (with embedded `gpu_flint.ptx`) to the head and every peer node.

### Target checkpoint (head only)

Download **one** checkpoint onto the **head** machine:

```bash
# Option A (Recommended — 18.25 GB Asym-TFQ5 3.0 bpw: -36.7% lower KL & 20% smaller than NVFP4)
hf download doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw --local-dir ./Flint-v1.1-Asym-TFQ5-3.0bpw

# Option B (Official ModelOpt NVFP4 — 22.89 GB, 3.7s warm stage-cache boot)
# hf download RecursiveSI/flint-v1.1-nvfp4 --local-dir ./flint-v1.1-nvfp4

# Option C (Lossless Gold BF16 — 79.6 GB disk -> 59.99 GB 0-ULP Bf12 GPU)
# hf download RecursiveSI/flint-v1.1 --local-dir ./flint-v1.1
```

### Strongly Recommended Drafter: [`incoai/Flint-DFlash2`](https://huggingface.co/incoai/Flint-DFlash2)

5-layer block-diffusion neural drafter (`block = 8`, hidden taps `[5, 15, 26, 36, 46]`, survival-MLE MoE-bandwidth-aware adaptive window `cap ∈ {3, 5, 7}`, CUDA-graphed across `T >= 0` with KV-ring prefix-cache snapshot/restore):

```bash
hf download incoai/Flint-DFlash2 --local-dir ./Flint-DFlash2
```

*(Supports both lossless `bf12` (`643.8 MiB`, default) and fast **`--flint-df2-weights nvfp4`** (`332.9 MiB`, cuts `~2 ms/round` while keeping a **100% mathematically lossless** target output distribution under Real-Q Leviathan rejection sampling).)*

---

## 2. Start the nodes (multi-node TP=2 / TP=3 / TP=4 / TP=6 / TP=8 only)

> **Single machine (TP=1) needs no node process.** Skip directly to §3.

On **each peer machine**, start one zero-config worker node:

```bash
./gb10_inference --node --port 29500
```

Replace the RFC 5737 `192.0.2.x` example IPs below with your peer node addresses.

---

## 3. Bring up the server on the head

### Single machine (TP=1) — Fastest High-Quality Sweet Spot (`Asym-TFQ5-3.0bpw` + `nvfp4` trunk + `Flint-DFlash2 nvfp4`: `15.95 + 0.33 GB`, `160.8` math / `255.8` `B=4` / `581.2` `COPYPF`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Flint-v1.1-Asym-TFQ5-3.0bpw \
  --flint-stock-weights nvfp4 \
  --draft-dir ./Flint-DFlash2 \
  --flint-df2-weights nvfp4 \
  --max-batch 8 --max-seq-len 32768 --max-tokens 16384 \
  --prefix-cache on --json-schema-enforce on --thermal-guard off
```

### Single machine (TP=1) — Exact `0.399781`-KL `Asym-TFQ5` Spec (0-ULP `Bf12` non-MoE trunk, `17.47 + 0.64 GB`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Flint-v1.1-Asym-TFQ5-3.0bpw \
  --draft-dir ./Flint-DFlash2 \
  --max-batch 8 --max-seq-len 32768 --max-tokens 16384 \
  --prefix-cache on --json-schema-enforce on --thermal-guard off
```

### Single machine (TP=1) — Official `RecursiveSI/flint-v1.1-nvfp4` (`22.86 + 0.33 GB`, `165.1` med / `184.9` pk math `T=1.0`, `3.7 s` warm boot)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./flint-v1.1-nvfp4 \
  --draft-dir ./Flint-DFlash2 \
  --flint-df2-weights nvfp4 \
  --max-batch 8 --max-seq-len 32768 --max-tokens 16384 \
  --prefix-cache on --json-schema-enforce on --thermal-guard off
```

### Single machine (TP=1) — Lossless Gold `RecursiveSI/flint-v1.1` (`59.99 GB` 0-ULP `Bf12`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./flint-v1.1 \
  --draft-dir ./Flint-DFlash2 \
  --max-batch 4 --max-seq-len 16384 --stage-cache off \
  --prefix-cache on --json-schema-enforce on --thermal-guard off
```

*(Pass `--stage-cache off` on raw BF16 if your `/` partition has less than `~65 GB` free for the flat `Bf12` stage cache; warm `O_DIRECT` stage-cache loads are automatic when headroom allows.)*

### Multi-Node TP=4 / TP=8 (works identically on TP=2, TP=3, TP=4, TP=6, TP=8)

```bash
# TP=4 example (head + 3 peers; add 4 more peers and --tp 8 for 8-box TP=8)
./gb10_inference --server --port 9000 \
  --model-dir ./Flint-v1.1-Asym-TFQ5-3.0bpw \
  --flint-stock-weights nvfp4 \
  --draft-dir ./Flint-DFlash2 \
  --flint-df2-weights nvfp4 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --max-batch 8 --max-seq-len 65536 --kv-cache bf12 --max-tokens 32768 \
  --prefix-cache on --json-schema-enforce on --thermal-guard off
```

---

## 4. Live GB10 `T = 1.0` Benchmarks & Verification Receipts

Measured live over HTTP/SSE (`--prefix-cache on --json-schema-enforce on --max-seq-len 8192`, `T = 1.0, top_p = 0.95, top_k = 20`, medians of 3 reps, TP=1 on GB10):

| Request Class | `flint-v1.1-nvfp4` + `DF2 nvfp4` | `Asym-TFQ5` (`nvfp4` trunk) + `DF2 nvfp4` | `Asym-TFQ5` (`bf12` trunk) + `DF2 bf12` | Stock `flint-v1.1` (`bf12`) + `DF2 bf12` |
| :--- | :---: | :---: | :---: | :---: |
| **Plain `M=1` (`--mtp off`)** | **`116.05 tok/s`** | `113.43 tok/s` | `52.66 tok/s` | `43.16 tok/s` |
| **TTFT Median** | `42.2 ms` | **`35.2 ms`** | `48.8 ms` | `100.1 ms` |
| **Prose (`T=1.0`, non-think)** | **`126.82`** (`134.8` pk) | `118.84` (`134.1` pk) | `71.02` | `43.43` |
| **Math `<think>` (`T=1.0`)** | **`165.11`** (**`184.9` pk**) | `160.76` (`169.5` pk) | `93.97` (`111.3` pk) | `67.01` (`74.4` pk) |
| **Code `<think>` (`T=1.0`)** | **`149.10`** (`154.1` pk) | `137.26` (`149.2` pk) | `83.02` | `55.46` |
| **Hybrid `COPYPF+DF2` (`T=1.0`)** | `541.61` (`543.6` pk) | **`581.21`** (**`582.1` pk**) | `400.33` | `225.66` |
| **Concurrent `B=4` (`T=1.0`)** | `246.34` (`248.6` pk) | **`255.82`** (**`256.8` pk**) | `145.89` | `91.42` |
| **`T=0` Greedy Determinism** | **PASS 2/2** (`161.6` / `709.0`) | **PASS 2/2** (`208.0` / `574.0`) | **PASS 2/2** (`118.7` / `299.2`) | **PASS 2/2** (`80.1` / `266.1`) |

- **Verified Hardware Gates:** `--probe-flint-binv` (`M = 1` vs `2, 4, 8, 16`) = **`0.000000e0`** (canonical per-row split-KV batch invariance); `--probe-flint-dflash2` = oracle cosine `0.999918`, `T=0` bit-exact, `T=1.0` Real-Q Leviathan `yield = 5.60 tok/step`; `--probe-flint-tp-loopback` (`TP=2/3/4`) = PASS; `gpu_flint.ptx` = **`63/63` PDL, `0` `.local` spills**; unedited `scripts/owner_check.py` = **exit `0`** across all 5 checkpoint/drafter combinations.

---

## 5. Key Flags & Notes

- **`--flint-stock-weights bf12|bf16|nvfp4`:** Controls non-MoE trunk weights on `Asym-TFQ5-3.0bpw` and stock `flint-v1.1` (`bf12` = 0-ULP lossless `-25%` DRAM default; `nvfp4` = fast hybrid `15.95 GB` trunk on `Asym-TFQ5`; `bf16` = raw BF16 reference).
- **`--flint-df2-weights bf12|nvfp4`:** Controls `Flint-DFlash2` drafter weight precision (`bf12` `643.8 MiB` default; `nvfp4` `332.9 MiB` cuts `~2 ms/r`, 100% lossless target distribution).
- **`--kv-cache bf16|bf12|fp8`:** KV cache format (`bf12` saves `-25%` KV DRAM losslessly).
- **`--json-schema-enforce on|off`:** Opt-in `<think>`-aware FSM masking for `response_format: {"type": "json_schema", ...}` (`x-json-schema-enforced: full`).
- **`--stage-cache auto|on|off`:** Cross-family `O_DIRECT` flat binary NVMe stage cache (`3.67 s` warm boot on `flint-v1.1-nvfp4`).
- **OpenAI API surface:** Full `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/tokenize`, `/v1/detokenize`, `/health`, `/metrics`, `<think>...</think>` SSE separation + `enable_thinking` + `thinking_token_budget`, `<tool_call>` parsing, and Prometheus telemetry (`scripts/owner_check.py`).

---

## 6. Credits & References

- **Base Model & Official NVFP4:** RecursiveSI — [`RecursiveSI/flint-v1.1`](https://huggingface.co/RecursiveSI/flint-v1.1) and [`RecursiveSI/flint-v1.1-nvfp4`](https://huggingface.co/RecursiveSI/flint-v1.1-nvfp4) (Apache-2.0).
- **Speculative Drafter:** IncoAI — [`incoai/Flint-DFlash2`](https://huggingface.co/incoai/Flint-DFlash2).
- **`Asym-TFQ5` Pack:** DotH — [`doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw`](https://huggingface.co/doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw).
- **Companion Guides:** [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [QWEN4_35B_SETUP.md](QWEN4_35B_SETUP.md), [MINICPM5_SETUP.md](MINICPM5_SETUP.md), [KIMI_K31_PRO_SETUP.md](KIMI_K31_PRO_SETUP.md).
