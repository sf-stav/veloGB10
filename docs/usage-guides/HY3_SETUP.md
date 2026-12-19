# Tencent Hy3 (295B-A21B MoE NVFP4) — step-by-step setup (TP=2)

> **Preview:** Hy3 support is functional in **preview** state in VeloEngine. This guide covers the verified two-node **TP=2** configuration.

This guide walks through bringing up **Tencent Hy3 (295B-A21B MoE)** on **VeloEngine** in a **two-node TP=2** deployment.

- **Target model:** **[doth4580/Tencent-Hy3-295B-A21B-NVFP4](https://huggingface.co/doth4580/Tencent-Hy3-295B-A21B-NVFP4)** — `169.6 GB` (`157.9 GiB`, 12 shards).
- **Supported topology:** **TP=2** (head + 1 node; ~`80.2 GB` weights per rank).
- **Full context:** up to **262,144 tokens (256K)** (`--max-seq-len 262144` with `--kv-cache q4`; lower `--max-seq-len` if memory is tight).
- **Quantization:** `--mxfp4 on` (`sm_121a` OMMA path) with `--kv-cache q4`.

> **The head ships the required shards automatically — you do not copy the 170 GB model to the node machine.**
> First sync transfers ~170 GB of blobs into the peer node's `~/.cache/gb10_tp` cache; subsequent warm starts skip the transfer.

---

## 1. The files you need

### Binary (both machines)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels (`gpu_mxfp4`, `gpu_mxfp4_moe`, etc.) embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to both machines. Head and node **must** run the same build.

### The target model (head only)

Download the NVFP4 checkpoint onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

```bash
hf download doth4580/Tencent-Hy3-295B-A21B-NVFP4 \
  --local-dir ./Tencent-Hy3-295B-A21B-NVFP4
```

---

## 2. Start the node

On the **peer machine**, start the worker node process before starting the head:

```bash
./gb10_inference --node --port 29500
```

Expected output:

```text
[node-resident] 2026-11-30 12:00:00 supervisor up on port 29500 — one process per head session; kill this process to stop the node
[node] 2026-11-30 12:00:00 <hostname> ready: discovery on UDP 29499, control on TCP 29500, cache ~/.cache/gb10_tp
```

Replace the example RFC 5737 peer IP `192.0.2.12` below with your own node address.

---

## 3. Bring up the server on the head (TP=2)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Tencent-Hy3-295B-A21B-NVFP4 \
  --tp 2 --nodes 192.0.2.12:29500 \
  --max-seq-len 262144 --max-batch 1 --max-tokens 32768 \
  --kv-cache q4 --mxfp4 on --mtp off \
  --prefix-cache off --moe-no-fold
```

*(CUDA graphs stay ON by default; add `--no-decode-graphs --no-verify-graph` if you need the eager path for debugging.)*

This verified TP=2 configuration runs at **~25 tok/s** single-user decode.

### What you should see

```text
[head] 1 node(s) synced; all control streams RETAINED for the serving session
[tp] rank 0/2 — link UP
[tp] rank 0/2 — data-plane all-reduce link SANE
mxfp4-native mode ON: fp4 decode/verify GEMMs will run the sm_121a OMMA path (lossless load-time repack; bf16 chain preserved)
HEAD (rank 0/2) — TP LINK UP (serving mode)
TP -- node rank 1 READY (mirror scheduler armed)
TP -- all 1 node(s) READY; binding HTTP
OpenAI-compatible server running on http://0.0.0.0:9000
Serving model: Tencent-Hy3-295B-A21B-NVFP4  (GET /v1/models)
```

Verify with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Tencent-Hy3-295B-A21B-NVFP4","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Operational & Memory Notes

### Key flags

| Flag | Value | Why |
| :--- | :--- | :--- |
| `--tp 2 --nodes <ip>:29500` | `2` | Two-node TP=2 serving (`~80.2 GB` weights/rank) |
| `--kv-cache q4` | `q4` | 4-bit KV cache (Hy3 is full-GQA with large KV; `q4` is required to fit 256K) |
| `--mxfp4 on` | `on` | Executes FP4 decode/verify GEMMs on the `sm_121a` OMMA path |
| `--mtp off` | `off` | Leaves Hy3 MTP off on the verified baseline |
| `--prefix-cache off` | `off` | Prefills every prompt cleanly (set `--prefix-cache on` if your workload benefits from prefix reuse) |
| `--moe-no-fold` | `on` | Disables MoE fold on Hy3 |

### Memory headroom on 128 GB boxes

At `--max-seq-len 262144` with `--kv-cache q4`, each rank uses ~`80.2 GB` weights + ~`30.0 GB` KV (`~118.2 GB` steady-state out of `~121.6 GB` usable RAM on a 128 GB GB10 box). If `earlyoom` or memory pressure occurs, lower `--max-seq-len` (for example `131072` or `65536`), keep `--kv-cache q4`, and close other large processes on both boxes before starting.

- **Cache management:** Peer node caches live at `~/.cache/gb10_tp` (see [MANAGING_CACHE.md](MANAGING_CACHE.md)).
- **No environment variables:** All options are passed via CLI flags; legacy `GB10_*` environment variables are not used.

---

## 5. Credits & References

- **Model Quantization:** [`doth4580/Tencent-Hy3-295B-A21B-NVFP4`](https://huggingface.co/doth4580/Tencent-Hy3-295B-A21B-NVFP4).
- **See also:** [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [MANAGING_CACHE.md](MANAGING_CACHE.md).
