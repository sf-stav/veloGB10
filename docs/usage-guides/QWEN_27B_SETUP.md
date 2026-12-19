# Qwen 3.8 27B (NVFP4, FP8 & EXL3 + DFlash 2) — step-by-step setup

This guide walks through bringing up **Qwen3.8-27B** (NVFP4, stock FP8, or EXL3) paired with **DFlash 2** speculative decoding on **VeloEngine** across **single node (TP=1)**, **TP=2**, and **TP=4**.

- **Target model packs (choose one — all verified on Hugging Face):**
  - **[doth4580/Qwen3.8-27B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.8-27B-NVFP4-FULL)** *(recommended)* — `16.3 GB` (`15.2 GiB`, 2 shards). Built and tuned specifically for VeloEngine's Blackwell NVFP4 kernels.
  - **[Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)** — `30.9 GB` (`28.8 GiB`). Official upstream FP8 checkpoint.
  - **[doth4580/Qwen3.8-27B-exl3-3.05bpw](https://huggingface.co/doth4580/Qwen3.8-27B-exl3-3.05bpw)** — `13.6 GB` (`12.7 GiB`, also available in `1.5bpw`, `2.0bpw`, `3.5bpw` under `doth4580`). Served via the EXL3 backend.
- **Speculative drafter (strongly recommended for NVFP4 & FP8, passed with `--spec-source dflash2 --draft-dir`):**
  - **[doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED)** *(recommended)* — `1.63 GB` (`1.52 GiB`). Baked NVFP4 DFlash 2 drafter; faster than BF16 and block-agnostic (`--df2-block 16` or `8`).
  - **[doth4580/Qwen3.8-27B-DFlash2](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2)** — `3.85 GB` (`3.58 GiB`). Original BF16 DFlash 2 drafter (point `--draft-dir` at it if preferred).
- **Supported topologies:** **TP=1** (single 128 GB DGX Spark), **TP=2**, and **TP=4**.
- **Full context:** trained up to **262,144 tokens (256K)** (`--max-seq-len 262144`).

> **The head ships both target shards and drafter weights automatically — you do not copy models to the node machines.**
> Only the head needs the downloaded model and drafter directories. Each peer node receives only its needed shards into `~/.cache/gb10_tp`.

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node. Head and nodes **must** run the same build.

### Model pack & DFlash 2 drafter (head only)

Download the target model and DFlash 2 drafter onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

#### Option A — Qwen3.8-27B NVFP4 + NVFP4 DFlash 2 *(recommended)*

```bash
hf download doth4580/Qwen3.8-27B-NVFP4-FULL \
  --local-dir ./Qwen3.8-27B-NVFP4-FULL

hf download doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED \
  --local-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED
```

#### Option B — Official Qwen3.8-27B FP8 + NVFP4 DFlash 2

```bash
hf download Qwen/Qwen3.8-27B-FP8 \
  --local-dir ./Qwen3.8-27B-FP8

hf download doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED \
  --local-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED
```

#### Option C — Qwen3.8-27B EXL3 3.05 bpw

```bash
hf download doth4580/Qwen3.8-27B-exl3-3.05bpw \
  --local-dir ./Qwen3.8-27B-exl3-3.05bpw
```

---

## 2. Start the nodes (multi-node TP=2 / TP=4 only)

> **Single machine (TP=1) needs no node process.** Skip directly to §3 and use the TP=1 command.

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

### Part A — Qwen3.8-27B NVFP4 + DFlash 2 (single user, peak speed)

#### Single machine (TP=1)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-27B-NVFP4-FULL \
  --kv-cache k8v8 --max-seq-len 262144 --max-batch 1 --max-tokens 65536 \
  --prefix-cache on --default-presence-penalty 0.0 \
  --mtp auto --fp8-prefill on --reasoning-effort low \
  --df2-block 16 --df2-round-shard on \
  --spec-source dflash2 --draft-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED
```

#### TP=2 (1 node + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-27B-NVFP4-FULL \
  --tp 2 --nodes 192.0.2.12:29500 \
  --kv-cache k8v8 --max-seq-len 262144 --max-batch 1 --max-tokens 65536 \
  --prefix-cache on --default-presence-penalty 0.0 \
  --mtp auto --fp8-prefill on --reasoning-effort low \
  --df2-block 16 --df2-round-shard on \
  --spec-source dflash2 --draft-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED
```

#### TP=4 (3 nodes + head)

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

### Part B — Multi-user concurrency (`--max-batch 4` or `8`)

Raise `--max-batch` to serve multiple concurrent clients simultaneously (`--kv-cache k8v8` works with any batch size; note that on the NVFP4 trunk, when more than 1 request is active simultaneously, active lanes run as a plain batch without per-request DFlash2 speculation):

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-27B-NVFP4-FULL \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache k8v8 --max-seq-len 262144 --max-batch 8 --max-tokens 65536 \
  --prefix-cache on --default-presence-penalty 0.0 \
  --mtp auto --fp8-prefill on --reasoning-effort low \
  --df2-block 16 --df2-round-shard on \
  --spec-source dflash2 --draft-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED
```

### Part C — Official Qwen3.8-27B FP8 + DFlash 2

Identical to Part A, except point `--model-dir` at `./Qwen3.8-27B-FP8` and set **`--df2-round-shard off`**:

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-27B-FP8 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache k8v8 --max-seq-len 262144 --max-batch 1 --max-tokens 65536 \
  --prefix-cache on --default-presence-penalty 0.0 \
  --mtp auto --fp8-prefill on --reasoning-effort low \
  --df2-block 16 --df2-round-shard off \
  --spec-source dflash2 --draft-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED
```

### Part D — Qwen3.8-27B EXL3 3.05 bpw

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-27B-exl3-3.05bpw \
  --max-seq-len 262144 --max-batch 4 --max-tokens 65536 \
  --prefix-cache on
```

*(Add `--tp 2 --nodes 192.0.2.12:29500` or `--tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500` for multi-node.)*

### What you should see

```text
[head] 3 node(s) synced; all control streams RETAINED for the serving session
[tp] rank 0/4 — link UP
[tp] rank 0/4 — data-plane all-reduce link SANE
[df2] DFlash2 round RESIDENT (spec-source=dflash2) — serving via the S4F integrated round (b==1 lanes); MTP remains the fallback
TP -- all 3 node(s) READY; binding HTTP
OpenAI-compatible server running on http://0.0.0.0:9000
Serving model: Qwen3.8-27B-NVFP4-FULL  (GET /v1/models)
```

Verify with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B-NVFP4-FULL","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Performance

Measured live on 4× NVIDIA GB10 (`TP=4`, `doth4580/Qwen3.8-27B-NVFP4-FULL` + MTP, `--max-batch 8`, `--max-seq-len 262144`, `--prefix-cache on`):

| Metric (`TP=4`, `Qwen3.8-27B-NVFP4-FULL`) | Measured Result |
| --- | ---: |
| **Warm Boot** | `56.1 s` |
| **Code Greedy (`T=0`) / Sampled (`T=0.85`)** | **`56.0`** / `40.3 tok/s` *(bundled MTP; higher with DFlash2 `b=1`)* |
| **Story Greedy / Sampled** | **`50.4`** / `42.9 tok/s` |
| **`8K` / `32K` / `64K` / `128K` Prefill (`tok/s`)** | **`2,053`** / **`1,931`** / **`1,518`** / **`1,493`** |
| **`8K` / `32K` / `64K` / `128K` Decode (`tok/s`)** | **`40.0`** / **`35.2`** / **`27.8`** / **`30.6`** |
| **8-Concurrent (`c=8`) Agg Sustained / E2E** | **`228.0`** / **`214.0 tok/s`** |

---

## 5. Key Flags & Notes

- **DFlash 2 block size (`--df2-block 16|8`):** `16` drafts 16 tokens per round (`8` is the other supported width). The NVFP4 DFlash 2 artifact works with both widths unchanged.
- **FP8 prefill (`--fp8-prefill on`):** Accelerates dense prompt prefill on Blackwell FP8 tensor cores.
- **Presence penalty (`--default-presence-penalty 0.0`):** Overrides the trunk's `1.5` default when you want neutral sampling.
- **Reasoning effort (`--reasoning-effort no_think|low|medium|high|xhigh`):** Sets the server default; clients can also override per request via `thinking` or `enable_thinking`.
- **OpenAI API & prefix cache:** Supports `/v1/chat/completions`, `/v1/completions` (including `echo: true`), `tools`, `stop`, and two-tier prefix caching (`--prefix-cache on`).
- **Cache management:** Peer nodes cache transferred shards at `~/.cache/gb10_tp`; see [MANAGING_CACHE.md](MANAGING_CACHE.md).
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 6. Credits & References

- **Base Model & Official FP8:** Qwen Team (Alibaba) ([`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)).
- **NVFP4, EXL3 & DFlash 2 Packs:** [`doth4580/Qwen3.8-27B-NVFP4-FULL`](https://huggingface.co/doth4580/Qwen3.8-27B-NVFP4-FULL), [`doth4580/Qwen3.8-27B-exl3-3.05bpw`](https://huggingface.co/doth4580/Qwen3.8-27B-exl3-3.05bpw), [`doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED`](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED), and [`doth4580/Qwen3.8-27B-DFlash2`](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2).
- **Companion Guides:** [QWEN_35_36_FAMILY_SETUP.md](QWEN_35_36_FAMILY_SETUP.md), [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md).
