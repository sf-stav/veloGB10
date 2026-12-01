# DeepSeek-V4.1-Flash (EXL3 + Engram & Stock Native FP8/MXFP4) — step-by-step setup

This guide walks through bringing up **DeepSeek-V4.1-Flash-1017** — in **both** the **EXL3 2.9 bpw + Engram** pack (`TP=2, 3, 4, 6, 8`) and the **Stock Native FP8/MXFP4 + Engram** checkpoint (`TP=3, 4, 6, 8`) — on **veloGB10** over **Velo-Fabric** (dual-rail 200GbE RoCEv2 Ethernet, no NCCL, no MPI).

- **Supported model packs:**
  - **Option A — EXL3 2.9 bpw + Engram *(recommended for fastest decode & TP=2 support)*:** **[doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram](https://huggingface.co/doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram)** — self-contained bundle (~386 GiB total on disk) combining:
    - **EXL3 2.9 bpw EAQ weights** quantized by **Mia-AiLab** ([`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw)): 39 shards (~197 GiB; `lm_head` 6-bit, 3-stage DSpark drafter 4-bit).
    - **Native FP8 Engram tables** (`engram_source/model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`, ~190 GiB) from [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), auto-detected with no extra flags.
    - **Precomputed manifests & SHA-256 digests** (`shard_hashes.json` + `engram_source/engram_head0..7.manifest.json`) to avoid hashing hundreds of GB on first boot.
    - **Supported topologies:** **TP=2, TP=3, TP=4, TP=6, and TP=8**.
  - **Option B — Stock Native FP8/MXFP4 + Engram *(official upstream weights, unmodified)*:** **[deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** — `510.3 GB` (`475.3 GiB`, 48 shards including Engram tables; `4.34 bpw` effective linear weights).
    - **Supported topologies:** **TP=3, TP=4, TP=6, and TP=8**. *(Exceeds TP=2 256 GB aggregate box memory; minimum is **TP=3** with `--max-batch 2 --engram-row-cache-mib 256`.)*
- **Architecture:** 40 trunk layers + **3 bundled DSpark speculative stages** (block 5, Markov rank 256), hidden `5120`, `64` Q heads / `8` output groups (`head_dim 512`), `384` routed experts top-6 + `1` shared expert (`moe_inter 2304`), `8`-head Engram tables on layers `[1, 14]`, vocab `129,280`, 32-layer BF16 ViT + `3×3` vision aligner on rank 0.
- **Full context:** trained up to **1,048,576 tokens (1M)** (`--max-seq-len 1048576` on TP=3/4/6/8 EXL3 & TP=4/6/8 Native; `--max-seq-len 65536`–`524288` recommended on tight-RAM TP=2 EXL3 / TP=3 Native).

> **The head ships only the shards each node needs — you do not copy the 386–510 GB pack to the node machines.**
> The head plans every rank's weight segments and owned Engram heads and streams only missing blobs over RoCEv2 bulk RDMA into each node's content-addressed cache (`~/.cache/gb10_tp`). Warm restarts transfer nothing.

> **Multimodal vision is supported.** The bundled BF16 ViT 32L + `3×3` aligner runs on rank 0 (max 1,024 tokens/image) and splices image features across all TP ranks automatically.

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels (`gpu_dsv41`, native FP8/MXFP4 + EXL3) embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node. Head and nodes **must** run the same build.

### Model pack (head only)

Download **one** of the two packs onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

#### Option A — EXL3 2.9 bpw + Bundled Engram (`~386 GiB`, TP=2/3/4/6/8 — recommended)

```bash
hf download doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --local-dir ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram
```

> **Alternative (separate EXL3 + upstream Engram directories):** If you downloaded `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` without the bundled `engram_source/` folder, also download `deepseek-ai/DeepSeek-V4.1-Flash-1017` and pass `--engram-source ./DeepSeek-V4.1-Flash-1017` on the head command line.

#### Option B — Stock Native FP8/MXFP4 + Engram (`510.3 GB`, TP=3/4/6/8)

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --local-dir ./DeepSeek-V4.1-Flash-1017
```

There is no separate drafter to download: the **3-stage DSpark speculative drafter** is built into both checkpoints and enabled automatically (`--mtp auto`).

---

## 2. Start the nodes

Start one worker node process on **each peer machine** before starting the head:

```bash
./gb10_inference --node --port 29500
```

Expected output:

```text
[node-resident] 2026-11-30 12:00:00 supervisor up on port 29500 — one process per head session; kill this process to stop the node
[node] 2026-11-30 12:00:00 <hostname> ready: discovery on UDP 29499, control on TCP 29500, cache ~/.cache/gb10_tp
```

Nodes require **no model path and no other flags** — the head ships each rank's weights, Engram heads, and run options automatically. Replace the example RFC 5737 `192.0.2.x` peer addresses below with your own node IPs.

---

## 3. Bring up the server on the head

All multi-node topologies automatically enable dual-rail RoCEv2 (when both ConnectX-7 ports are up), P7SP sequence-parallel prefill, LAGA attention All-to-All, and 3-stage DSpark speculation.

### Part A — EXL3 2.9 bpw + Engram (`TP=2, 3, 4, 6, 8`)

#### TP=8 (7 nodes + head — peak decode `141–149 tok/s` & `6,864 tok/s` prefill)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --max-batch 8 --max-seq-len 1048576 --max-tokens 131072 \
  --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

#### TP=6 (5 nodes + head — exact `[3 × 6]` MoE split)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --max-batch 8 --max-seq-len 1048576 --max-tokens 131072 \
  --prefix-cache on --tp 6 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500 \
  --thermal-guard off
```

#### TP=4 (3 nodes + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --max-batch 4 --max-seq-len 1048576 --max-tokens 131072 \
  --prefix-cache on --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --thermal-guard off
```

#### TP=3 (2 nodes + head — 3-node sweet spot, exact `[6, 6, 6]` MoE split)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --max-batch 4 --max-seq-len 524288 --max-tokens 131072 \
  --prefix-cache on --tp 3 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500 \
  --thermal-guard off
```

#### TP=2 (1 node + head — minimum footprint for EXL3)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram \
  --max-batch 2 --max-seq-len 65536 --max-tokens 32768 \
  --engram-row-cache-mib 256 --prefix-cache on --tp 2 \
  --nodes 192.0.2.12:29500 \
  --thermal-guard off
```

> **TP=2 EXL3 memory note:** At TP=2, each rank holds ~105 GiB of EXL3 weights out of 128 GB unified memory (`~8.7 GiB` free after boot with `--max-batch 2 --engram-row-cache-mib 256 --max-seq-len 65536`). For full 1M context or heavy concurrency, **TP=3** or higher is recommended.

---

### Part B — Stock Native FP8/MXFP4 + Engram (`TP=3, 4, 6, 8`)

Simply point `--model-dir` at `./DeepSeek-V4.1-Flash-1017` — the engine auto-detects the native FP8/MXFP4 format:

#### TP=8 / TP=6 / TP=4 (example: TP=8)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./DeepSeek-V4.1-Flash-1017 \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

*(For TP=4 or TP=6, change `--tp` and pass 3 or 5 node addresses.)*

#### TP=3 (2 nodes + head — minimum footprint for Stock Native `510.3 GB`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./DeepSeek-V4.1-Flash-1017 \
  --max-batch 2 --max-seq-len 65536 --max-tokens 32768 \
  --engram-row-cache-mib 256 --prefix-cache on --tp 3 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500 \
  --thermal-guard off
```

> **TP=3 Native memory note:** At TP=3, Stock Native holds ~`103 GB` of weights per rank (`~9.2 GiB` free after boot with `--max-batch 2 --engram-row-cache-mib 256`). First-ever cold boot ships packed per-rank shards over RDMA once (~17–30 min depending on disk speed); subsequent warm boots read directly from `~/.cache/gb10_tp`.

### What you should see

```text
gb10_inference v0.8.1 (veloGB10) — ...
configuration:
  mode           server (OpenAI-compatible HTTP API)
  model          ./DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram
  model params   deepseek_v41, 40 layers, hidden 5120, 384 experts (6 per token), vocab 129280, trained context 1048576
  weights        EXL3 2.9 bpw (lm_head 6 bits, DSpark drafter 4 bits)
  engram         layers [1, 14], 8 heads x n-gram orders 2..=4 (24 rows per token per layer), tables: DeepSeek's FP8 tables (native shards), owned by head per rank
  topology       TP=8, this box is the head; nodes: 192.0.2.12:29500, ...
  ...
SERVING family=dsv41 model=DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram tp=8 ctx=1048576 batch=8 kv=bf16 prefix=on mtp=auto spec=dspark port=9000 url=http://0.0.0.0:9000 boot=54.1s
```

Verify with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Performance

Measured live on NVIDIA GB10 nodes over dual-port 200GbE ConnectX-7 RoCEv2 (`ctx=65536`, `DSpark` on, `--prefix-cache on`, `--thermal-guard off`, 4-user concurrent mixed workload, `24.3K` needle-in-a-haystack):

### EXL3 2.9 bpw + Engram (`TP=2, 3, 4, 6, 8`)

| Topology | Free RAM (Head) | Code Greedy (`T=0`) | Code Sampled (`T=0.85`) | Story (`T=0.85`) | `c=4` Agg Sust / E2E | `24K` LongCtx PF / Decode |
| :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **TP=2** | `8.7 GiB` | `61.6 tok/s` | `91.4 tok/s` | `54.1 tok/s` | `176.7 / 69.7 tok/s` | `2,316` / `6.9 tok/s` |
| **TP=3** | `35.3 GiB` | `90.9 tok/s` | `89.9 tok/s` | `67.7 tok/s` | `149.2 / 126.5 tok/s` | `3,532` / `52.3 tok/s` |
| **TP=4** | `43.5 GiB` | `109.2 tok/s` | `112.8 tok/s` | `74.6 tok/s` | `194.2 / 165.5 tok/s` | `5,201` / **`59.4 tok/s`** |
| **TP=6** | `59.8 GiB` | `125.7 tok/s` | `123.9 tok/s` | `91.4 tok/s` | `210.3 / 187.7 tok/s` | `5,847` / `44.7 tok/s` |
| **TP=8** | `67.7 GiB` | **`141.5 tok/s`** | **`149.3 tok/s`** | **`101.0 tok/s`** | **`241.7 / 214.2 tok/s`** | **`6,864`** / `51.4 tok/s` |

*At `c=8` (`--max-batch 8`, TP=8), EXL3 reaches **`313.4 tok/s`** sustained (`253.9 tok/s` e2e) and `5,485 tok/s` / `81.6 tok/s` at 128K context.*

### Stock Native FP8/MXFP4 + Engram (`TP=3, 4, 6, 8`)

| Topology | Free RAM (Head) | Code Greedy (`T=0`) | Code Sampled (`T=0.85`) | Story (`T=0.85`) | Prefix Hit TTFT (`~3.8K` tok) | `c=4` Agg Sust / E2E | `24K` LongCtx PF / Decode |
| :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **TP=3** | `9.2 GiB` | `66.1 tok/s` | `83.1 tok/s` | `50.0 tok/s` | `1,445 → 167 ms` | `185.3 / 76.6 tok/s` | `3,293` / `8.6 tok/s` |
| **TP=4** | `19.6 GiB` | `75.5 tok/s` | `77.8 tok/s` | `59.9 tok/s` | `1,145 → 152 ms` | `141.8 / 120.5 tok/s` | **`4,677`** / `41.8 tok/s` |
| **TP=6** | `43.2 GiB` | `92.5 tok/s` | `104.4 tok/s` | `69.0 tok/s` | **`939 → 140 ms`** | **`187.6 / 146.6 tok/s`** | `3,976` / `46.3 tok/s` |
| **TP=8** | `54.8 GiB` | **`98.9 tok/s`** | **`125.1 tok/s`** | **`71.2 tok/s`** | `1,492 → 157 ms` | `174.1 / 142.0 tok/s` | `3,181` / **`52.1 tok/s`** |

*Stock Native greedy output is verified **byte-for-byte identical** across TP=3, TP=4, TP=6, and TP=8, with exact `24K` needle recall on all 4 topologies.*

---

## 5. Topology Sharding & Operational Notes

### Sharding geometry

| Topology | Q Heads / Output Groups per Rank | MoE 128-Blocks per Rank | Engram Heads per Rank | Weights / Rank (EXL3 / Native) |
| --- | --- | --- | --- | --- |
| **TP=2** *(EXL3 only)* | `[32, 32]` / `[4, 4]` | `[9, 9]` (exact) | `[0..4, 4..8]` | `~105 GiB` / *(needs TP≥3)* |
| **TP=3** | `[24, 24, 16]` / `[3, 3, 2]` | `[6, 6, 6]` (exact) | `[0..2, 2..5, 5..8]` | `~70 GiB` / `~103 GiB` |
| **TP=4** | `[16 × 4]` / `[2 × 4]` | `[5, 4, 5, 4]` | `[0..2, 2..4, 4..6, 6..8]` | `~53 GiB` / `~80 GiB` |
| **TP=6** | `[16, 16, 8, 8, 8, 8]` / `[2, 2, 1, 1, 1, 1]` | `[3 × 6]` (exact) | `[0..1, 1..2, 2..4, 4..5, 5..6, 6..8]` | `~38 GiB` / `~55 GiB` |
| **TP=8** | `[8 × 8]` / `[1 × 8]` | `[3, 2, 2, 2, 3, 2, 2, 2]` | `[0..1, 1..2, ..., 7..8]` | `~30 GiB` / `~42 GiB` |

### Key flags & notes

- **Optional BF16 decode wire (`--dsv41-wire-bf16 on`):** Default is `off` (full FP32 wire, exact canonical numerics). Turning it `on` halves decode/verify collective bytes (still bit-identical across ranks) for +5–6% single-user decode speed on TP=3/4.
- **LAGA BF16 attention All-to-All (`--dsv41-sp-laga auto`):** Enabled automatically on **TP=3, TP=4, TP=6, and TP=8**, cutting total forward-pass collective bytes by ~19%.
- **Engram row cache (`--engram-row-cache-mib`):** Auto-sized by memory fit; explicitly set `256` on tight-RAM TP=2 EXL3 or TP=3 Native setups.
- **DSpark speculation:** Enabled automatically (lossless greedy, distribution-exact sampled). Pass `--mtp off` to force plain decoding.
- **Concurrency (`--max-batch`):** Supports `1..=8` concurrent lanes (default `4`). Includes WP08 `--loop-detect on`, live `stop` sequences, `POST /v1/completions` (with `echo: true`), and `usage.completion_tokens_details.reasoning_tokens`.
- **Live telemetry (`/metrics`):**
  ```bash
  curl -s http://127.0.0.1:9000/metrics | grep -E "velo_fabric|dsv41_sp|dsv41_tp_aborts|fatal_total"
  ```
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 6. Credits & References

- **Model & Engram Tables:** DeepSeek-AI ([`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **EXL3 2.9 bpw Quantization:** **Mia-AiLab** ([`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw)); self-contained bundle at [`doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram`](https://huggingface.co/doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram).
- **See also:** [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [VELO_FABRIC.md](../../VELO_FABRIC.md).
