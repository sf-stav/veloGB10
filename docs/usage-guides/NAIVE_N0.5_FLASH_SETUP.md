# Naive N0.5 Flash EXL3 (+ FP8 Drafter) — step-by-step setup

> **Preview:** Naive-N0.5-Flash support across **TP=2, TP=3, TP=4, TP=6, and TP=8** over **Velo-Fabric** is in **preview** state in veloGB10.

This guide walks through bringing up **Naive-N0.5-Flash** (309B MoE, EXL3 trellis pack) paired with its official **FP8 block-7 speculative drafter** (`NaiveAI/Naive-N0.5-Flash-FP8-Draft`) on **veloGB10** across **TP=2, TP=3, TP=4, TP=6, and TP=8**.

- **Target model (choose either precision — identical launch commands):**
  - **[doth4580/Naive-N0.5-Flash-EXL3-3.5bpw](https://huggingface.co/doth4580/Naive-N0.5-Flash-EXL3-3.5bpw)** *(recommended)* — `140.6 GB` (`130.9 GiB`). Best speed and fits cleanly from TP=2 up to TP=8.
  - **[doth4580/Naive-N0.5-Flash-EXL3-4bpw](https://huggingface.co/doth4580/Naive-N0.5-Flash-EXL3-4bpw)** — `157.4 GB` (`146.6 GiB`). Higher fidelity; slightly larger on disk.
- **Speculative drafter (strongly recommended, passed with `--draft-dir`):**
  - **[NaiveAI/Naive-N0.5-Flash-FP8-Draft](https://huggingface.co/NaiveAI/Naive-N0.5-Flash-FP8-Draft)** — `1.31 GB` (`1.22 GiB`, 5-layer S8 block-7 FP8 drafter). Ships automatically from head to every peer node — you never copy it by hand.
- **Architecture:** 48 layers (39 SWA + 9 sparse DSA with top-2048 indexer; 1 dense + 47 MoE layers), `64` Q heads, vocab `152,576`, 5-layer S8 block-7 drafter (8 target taps `[1, 7, 14, 20, 26, 32, 39, 45]`).
- **Supported topologies:** **TP=2, TP=3, TP=4, TP=6, and TP=8** (exceeds a single 128 GB box).
- **Full context:** trained up to **262,144 tokens (256K)** (`--max-seq-len 262144`).

> **The head ships only the shards each node needs — you do not copy the 140 GB pack or drafter to the node machines.**
> The head plans every rank's shard and ships it through the TP blob cache (`~/.cache/gb10_tp`), so a node receives only its own rank's share (e.g. ~`34.4 GiB` at TP=4, ~`23 GiB` at TP=6, ~`18 GiB` at TP=8). A staged decode cache under `~/.cache/gb10_tp/naive-load/` makes subsequent boots warm.

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels (`gpu_naive`, `gpu_naive_draft`) embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node. Head and nodes **must** run the same build.

### Target pack & FP8 drafter (head only)

Download both the EXL3 target pack and the official FP8 drafter onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

```bash
# Target model (3.5 bpw, ~140.6 GB — or substitute doth4580/Naive-N0.5-Flash-EXL3-4bpw)
hf download doth4580/Naive-N0.5-Flash-EXL3-3.5bpw \
  --local-dir ./Naive-N0.5-Flash-EXL3-3.5bpw

# Official 5-layer FP8 block-7 drafter (~1.31 GB)
hf download NaiveAI/Naive-N0.5-Flash-FP8-Draft \
  --local-dir ./Naive-N0.5-Flash-FP8-Draft
```

---

## 2. Start the nodes

On **each peer machine**, start one worker node process before starting the head:

```bash
./gb10_inference --node --port 29500
```

Expected output:

```text
[node-resident] 2026-11-30 12:00:00 supervisor up on port 29500 — one process per head session; kill this process to stop the node
[node] 2026-11-30 12:00:00 <hostname> ready: discovery on UDP 29499, control on TCP 29500, cache ~/.cache/gb10_tp
```

Nodes require **no model path and no other flags**. Replace the example RFC 5737 `192.0.2.x` peer addresses below with your own node IPs.

---

## 3. Bring up the server on the head

### TP=8 (7 nodes + head — fastest decode `80 tok/s` & `135 tok/s` c=4)

```bash
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Naive-N0.5-Flash-EXL3-3.5bpw \
  --draft-dir ./Naive-N0.5-Flash-FP8-Draft \
  --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --max-seq-len 262144 --max-batch 4 --max-tokens 65536 \
  --prefix-cache on --thermal-guard off
```

### TP=6 (5 nodes + head — uneven 128-aligned sharding)

```bash
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Naive-N0.5-Flash-EXL3-3.5bpw \
  --draft-dir ./Naive-N0.5-Flash-FP8-Draft \
  --tp 6 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500 \
  --max-seq-len 262144 --max-batch 4 --max-tokens 65536 \
  --prefix-cache on --thermal-guard off
```

### TP=4 (3 nodes + head — 4-node sweet spot)

```bash
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Naive-N0.5-Flash-EXL3-3.5bpw \
  --draft-dir ./Naive-N0.5-Flash-FP8-Draft \
  --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --max-seq-len 262144 --max-batch 4 --max-tokens 65536 \
  --prefix-cache on --thermal-guard off
```

### TP=3 (2 nodes + head)

```bash
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Naive-N0.5-Flash-EXL3-3.5bpw \
  --draft-dir ./Naive-N0.5-Flash-FP8-Draft \
  --tp 3 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500 \
  --max-seq-len 262144 --max-batch 4 --max-tokens 65536 \
  --prefix-cache on --thermal-guard off
```

### TP=2 (1 node + head — minimum footprint)

```bash
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Naive-N0.5-Flash-EXL3-3.5bpw \
  --draft-dir ./Naive-N0.5-Flash-FP8-Draft \
  --tp 2 \
  --nodes 192.0.2.12:29500 \
  --max-seq-len 262144 --max-batch 4 --max-tokens 65536 \
  --prefix-cache on --thermal-guard off
```

### What you should see

```text
[head] all 7 node(s) synced.
[tp] rank 0/8 — link UP
[tp] rank 0/8 — data-plane all-reduce link SANE
[naive-load] 48/48 layers staged in 52.0 s (warm 48 / built 0)
[naive-serve] S8 drafter loaded from ./Naive-N0.5-Flash-FP8-Draft: 5 layers, taps [1, 7, 14, 20, 26, 32, 39, 45], block 7, SHARDED
SERVING family=naive model=Naive-N0.5-Flash-EXL3-3.5bpw tp=8 ctx=262144 batch=4 kv=f16 prefix=on spec=dspark:block7 port=9000 url=http://0.0.0.0:9000 boot=58.0s
[naive-serve] decode graph captured in 0.04 s
```

> **First cold boot vs warm boot:** The first boot on a new topology ships per-rank shards over RDMA and decodes all 48 EXL3 layers once into `~/.cache/gb10_tp/naive-load/` (~6–20 min total on first run). Subsequent warm boots read the staged cache directly in **~50–106 seconds** (TP=8 to TP=4) or **~210 seconds** (TP=2). Make sure `~/.cache/gb10_tp/naive-load` points to a writable local NVMe path with ~20–65 GiB free.

Verify with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Naive-N0.5-Flash-EXL3-3.5bpw","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Performance

Measured live on NVIDIA GB10 nodes over dual-rail 200GbE ConnectX-7 RoCEv2 (`doth4580/Naive-N0.5-Flash-EXL3-3.5bpw` + `NaiveAI/Naive-N0.5-Flash-FP8-Draft`, `spec=dspark:block7`, `--max-seq-len 262144`):

### TP=8 Full Multi-Regime Certification (`c=1` & `c=4`, `8K–120K` context)

| Metric (`TP=8`, `256K` ctx) | Measured Result |
| --- | ---: |
| **Code Greedy (`T=0`) / Sampled (`T=0.85`)** | **`80.2`** / **`80.8 tok/s`** |
| **Story Greedy (`T=0`) / Sampled (`T=0.85`)** | **`78.4`** / **`71.2 tok/s`** |
| **`8K` / `32K` / `64K` / `120K` Prefill (`tok/s`)** | **`1,345`** / **`1,347`** / **`1,260`** / **`1,082`** |
| **`8K` / `32K` / `64K` / `120K` Decode (`tok/s`)** | **`91.7`** / **`71.0`** / **`56.5`** / **`71.6`** |
| **4-Concurrent (`c=4`) Agg Sustained / E2E** | **`134.6`** / **`125.9 tok/s`** |

### Scaling Across TP=2, TP=4, TP=6, and TP=8

| Topology | Warm Boot | Short-Prompt Decode (Greedy / Sampled) | Pure-Code Median (`VeloBenchmark`) | `8K` Prefill (`tok/s`) |
| :---: | ---: | :---: | ---: | ---: |
| **TP=2** | `~210 s` | — | `51.9 tok/s` | `501 tok/s` |
| **TP=4** | `~106 s` | `53.6` / `49.1 tok/s` *(200t mixed)* | **`81.2 tok/s`** | `739 tok/s` |
| **TP=6** | `~75 s` | **`57.1`** / **`57.1 tok/s`** *(200t mixed)* | — | — |
| **TP=8** | **`~50 s`** | **`72.9`** / **`66.9 tok/s`** *(200t mixed)* | **`80.2–80.8 tok/s`** *(512t code)* | **`1,345 tok/s`** |

---

## 5. Topology Sharding & Operational Notes

### Sharding geometry

| Topology | Target Q Heads (`64`) | Drafter Q Heads (`32`) | Expert Sharding (`--naive-moe-shard`) | Approx. Ship / Rank |
| --- | --- | --- | --- | ---: |
| **TP=2** | `[32, 32]` | `[16, 16]` | Expert-parallel (auto) | `~65 GiB` |
| **TP=3** | `[32, 16, 16]` | `[16, 8, 8]` | 128-aligned balanced TP | `~47 GiB` |
| **TP=4** | `[16 × 4]` | `[8 × 4]` | Tensor-parallel (auto) | `~34 GiB` |
| **TP=6** | `[16, 16, 8, 8, 8, 8]` | `[8, 8, 4, 4, 4, 4]` | 128-aligned balanced TP | `~24 GiB` |
| **TP=8** | `[8 × 8]` | `[4 × 8]` | Tensor-parallel (auto) | `~18 GiB` |

### Key flags & notes

- **Per-lane block-7 speculation:** Enabled automatically when `--draft-dir` points to `Naive-N0.5-Flash-FP8-Draft` (`--spec-block 7`, `--naive-lane-ctx on`). All decode/verify widths `m = 1..7` are CUDA-graph captured at boot with 0-ULP rank lockstep.
- **Prefix cache (`--prefix-cache on`):** Resumes repeated prompts at the last chunk boundary across active KV slots.
- **Safety & OpenAI API:** Includes WP08 `--loop-detect on`, live `stop` sequences, top-level `thinking` / `enable_thinking`, and `/metrics` Prometheus telemetry.
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 6. Credits & References

- **Base Model & FP8 Drafter:** NaiveAI ([`NaiveAI/Naive-N0.5-Flash-FP8-Draft`](https://huggingface.co/NaiveAI/Naive-N0.5-Flash-FP8-Draft)).
- **EXL3 Quantized Packs:** [`doth4580/Naive-N0.5-Flash-EXL3-3.5bpw`](https://huggingface.co/doth4580/Naive-N0.5-Flash-EXL3-3.5bpw) and [`doth4580/Naive-N0.5-Flash-EXL3-4bpw`](https://huggingface.co/doth4580/Naive-N0.5-Flash-EXL3-4bpw).
- **See also:** [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [VELO_FABRIC.md](../../VELO_FABRIC.md).
