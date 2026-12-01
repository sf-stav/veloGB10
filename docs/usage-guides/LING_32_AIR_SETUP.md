# Ling-3.2-Air (NVFP4 & Stock FP8) — step-by-step setup

> **Preview:** Ling-3.2-Air support (ModelOpt NVFP4/MXFP8 and Stock FP8-b128, bundled Layer-42 NextN/MTP v2 speculation, Helix sequence-sharded MLA KV, Hydragen shared-prefix attention, vision, and Velo-Fabric multi-node execution) is in **preview** state in veloGB10.

This guide walks through bringing up **Ling-3.2-Air** (`inclusionAI` hybrid KDA + MLA MoE with bundled Layer-42 NextN/MTP speculative drafter and ViT vision tower) on **veloGB10** across **TP=1, TP=2, TP=3, TP=4, TP=6, and TP=8** over **Velo-Fabric** (dual-rail 200GbE RoCEv2 Ethernet, no NCCL, no MPI).

- **Supported model packs:**
  - **[timbuksu/Ling-3.2-Air-NVFP4](https://huggingface.co/timbuksu/Ling-3.2-Air-NVFP4)** *(recommended)* — `75.3 GB` (`70.1 GiB`, 19 shards). ModelOpt `MIXED_PRECISION` checkpoint: MXFP8 dense/KDA/MLA/shared layers + stacked 3D NVFP4 routed experts + BF16 norms/head/vision + bundled Layer-42 NextN/MTP. Fits on a **single 128 GB DGX Spark (TP=1)** and scales across **TP=2, TP=3, TP=4, TP=6, and TP=8**.
  - **[inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air)** — `129.3 GB` (`120.4 GiB`, 13 shards). Stock upstream block-128×128 E4M3 FP8 checkpoint (note lowercase `air` in the repo ID). Exceeds single-box 128 GB unified memory; requires **TP=2, TP=3, TP=4, TP=6, or TP=8**.
- **Architecture:** 42 trunk layers (**35** linear KDA attention + **7** Multi-Head Latent Attention MLA with `kv_lora_rank=512`, `qk_rope_head_dim=64`; 2 dense + 40 MoE layers with `512` routed experts top-8 `moe_inter=768` + 1 shared expert), hidden `2560`, `32` Q/KV heads (`head_dim 128`), vocab `157,184`, bundled **Layer-42 NextN/MTP** speculative drafter, 27-layer ViT vision tower (`hidden 1152`).
- **No separate drafter required:** The **Layer-42 NextN/MTP** drafter is bundled inside both checkpoints and enabled automatically (`--mtp auto`).
- **Full context:** trained up to **262,144 tokens (256K)** (`--max-seq-len 262144`).

> **The head ships only the shards each node needs — you do not copy the pack to the node machines.**
> On multi-node runs (`--tp 2|3|4|6|8`), the head plans every rank's shard and streams only missing blobs over RoCEv2 bulk RDMA into each node's `~/.cache/gb10_tp` cache. Warm restarts transfer nothing.

> **Multimodal vision is supported.** The bundled 27-layer ViT + projector runs on GPU with exact M-RoPE centering and splices across all TP ranks automatically. Cap per-image tokens with `--image-max-tokens`.

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels (`gpu_ling32`, `gpu_dsv41`, etc.) embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node. Head and nodes **must** run the same build.

### Model pack (head only)

Download **one** of the two packs onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

#### Option A — ModelOpt NVFP4 + MXFP8 (`75.3 GB`, TP=1..8, recommended)

```bash
hf download timbuksu/Ling-3.2-Air-NVFP4 \
  --local-dir ./Ling-3.2-Air-NVFP4
```

#### Option B — Stock Upstream FP8-b128 (`129.3 GB`, TP=2..8)

```bash
hf download inclusionAI/Ling-3.2-air \
  --local-dir ./Ling-3.2-air
```

Expected directory layout (Option A, ~75.3 GB):

```text
Ling-3.2-Air-NVFP4/
├── config.json
├── generation_config.json
├── chat_template.jinja
├── tokenizer.json, tokenizer_config.json
├── model.safetensors.index.json
└── model-00001-of-00019.safetensors ... model-00019-of-00019.safetensors
```

---

## 2. Start the nodes (multi-node TP=2/3/4/6/8 only)

> **Single machine (TP=1, NVFP4 only) needs no node process.** Skip directly to §3 and use the TP=1 command.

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

All commands below work identically with `./Ling-3.2-Air-NVFP4` (TP=1..8) or `./Ling-3.2-air` (TP=2..8). On `TP >= 2` with `--max-seq-len >= 65536`, **Helix sequence-sharded MLA KV** (`--kv-parallel auto`) activates automatically to cut per-box MLA KV RAM and KV DRAM reads by `W×`.

### Single machine (TP=1 — NVFP4 pack only)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Ling-3.2-Air-NVFP4 \
  --max-batch 4 --max-seq-len 65536 --max-tokens 32768 \
  --kv-cache bf12 --prefix-cache on --thermal-guard off
```

### TP=2 (1 node + head — NVFP4 or Stock FP8)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Ling-3.2-Air-NVFP4 \
  --max-batch 8 --max-seq-len 131072 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 2 \
  --nodes 192.0.2.12:29500 \
  --thermal-guard off
```

### TP=3 (2 nodes + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Ling-3.2-Air-NVFP4 \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 3 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500 \
  --thermal-guard off
```

### TP=4 (3 nodes + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Ling-3.2-Air-NVFP4 \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --thermal-guard off
```

### TP=6 (5 nodes + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Ling-3.2-Air-NVFP4 \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 6 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500 \
  --thermal-guard off
```

### TP=8 (7 nodes + head — peak single-user speed & full 256K Helix KV)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Ling-3.2-Air-NVFP4 \
  --max-batch 16 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

### Multi-user Elastic Pool (`DP2 × TP4` on 8 nodes — highest `c8–c32` throughput & 10.5× lower TTFT)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Ling-3.2-Air-NVFP4 \
  --exec-mode elastic-pool --pool-tp 4 \
  --max-batch 16 --max-seq-len 65536 --max-tokens 32768 \
  --kv-cache bf12 --prefix-cache on \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

### What you should see

```text
gb10_inference v0.8.1 (veloGB10) — ...
configuration:
  mode           server (OpenAI-compatible HTTP API)
  model          ./Ling-3.2-Air-NVFP4
  topology       TP=8, this box is the head; nodes: 192.0.2.12:29500, ...
  ...
SERVING family=ling32 model=Ling-3.2-Air-NVFP4 tp=8 ctx=262144 batch=16 kv=bf12 prefix=on mtp=on spec=mtp-l42 port=9000 url=http://0.0.0.0:9000 boot=...
```

Verify with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Ling-3.2-Air-NVFP4","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Performance

Measured live on NVIDIA GB10 nodes over dual-rail 200GbE ConnectX-7 RoCEv2 (`timbuksu/Ling-3.2-Air-NVFP4`, `--kv-cache bf12`):

### Single-user & long-context decode (`TP=1` & `TP=8`, NextN/MTP v2 + TC Split-K + Sparse-KV MTP)

| Topology & Mode | Short Prompt Decode (`tok/s`) | `33K` Context Decode (`tok/s`) | `58K` Context Decode (`tok/s`) | Notes |
| --- | ---: | ---: | ---: | --- |
| **TP=1** (`--mtp off`, BF16 KV baseline) | `42.2` | `18.9` | `~14` | Unoptimized BF16 baseline |
| **TP=1** (`--mtp off`, `bf12` + TC Split-K) | `41.8` | **`34.7`** (`1.84×`) | **`30.7`** (`~2.2×`) | 100% bit-exact lossless |
| **TP=1** (`--mtp on`, `bf12` + Sparse-KV MTP) | **`57.3 – 58.7`** | **`44.5`** (`2.36×`) | **`42.6`** (`~3.0×`) | Exact target verify (`5/5` exact) |
| **TP=8** (`--mtp off`, `bf12` + fused collect) | **`103.3`** (`TTFT 42 ms`) | — | — | 85 collectives/step fused |
| **TP=8** (`--mtp on`, `bf12` + NextN v2) | **`175.7`** (`TTFT 43 ms`) | — | — | Consumer-fused collect + NVFP4 draft LM head |

### Multi-user concurrency (`TP=8` Symmetric vs `DP2 × TP4` Elastic Pool, `16K` ctx, `256` out tok)

| Topology | `c=8` E2E / Sust (`TTFT`) | `c=16` E2E / Sust (`TTFT`) | `c=32` E2E / Sust (`TTFT`) |
| --- | ---: | ---: | ---: |
| **Symmetric `TP=8`** | `443.9 / 459.0` | `600.3 / 632.1` | `604.2 / 1,234.0` (`3,511 ms`) |
| **`elastic-pool` `DP2 × TP4`** | **`479.1 / 512.3`** (`97 ms`) | **`701.2 / 755.5`** (`168 ms`) | **`919.8 / 1,015.1`** (`334 ms` = **`10.5×` lower TTFT**) |

*With shared system prompts at `c=16` (`--hydragen-attn on`, default), Hydragen shared-prefix batched MLA lifts `TP=1` `c=16` sustained throughput by **`+31.4%`** (to `146.6 tok/s`) with 100% exact FP32 LSE merging.*

### 256K MLA kernel latency (`TP=8`, `bf12` vs `fp8` vs `nvfp4` KV, Heads vs Helix)

| MLA Mode (`ctx = 256K`, `TP=8`) | `bf12` (lossless, `866 B/tok`) | `fp8` (`580 B/tok`) | `nvfp4` (`392 B/tok`) |
| --- | ---: | ---: | ---: |
| **Heads (`M=1`)** | `1,053 µs` (`215.7 GB/s`) | — | `493 µs` |
| **Helix (`M=1`, 16-tok striped `1/W` KV)** | **`182 µs`** | **`145 µs`** | **`120 µs`** |
| **Helix (`M=5` MTP verify)** | **`451 µs`** | **`427 µs`** | **`409 µs`** |

---

## 5. Topology Sharding & Operational Notes

### Sharding geometry

| Topology | Attention Heads (`32` KDA / MLA) | MoE Split (`512` routed, `768` inter) | MLA KV Layout (`--kv-parallel auto`) | Approx. Weights / Rank (`NVFP4` / `FP8`) |
| --- | --- | --- | --- | --- |
| **TP=1** | `32` | `512` (`768`) | Local (`heads`) | `~70 GiB` / *(needs TP≥2)* |
| **TP=2** | `[16, 16]` | Balanced 128-ch blocks | Helix (`1/2` KV @ `ctx ≥ 64K`) | `~36 GiB` / `~62 GiB` |
| **TP=3** | `[11, 11, 10]` | Balanced 128-ch blocks | Helix (`1/3` KV @ `ctx ≥ 64K`) | `~25 GiB` / `~42 GiB` |
| **TP=4** | `[8 × 4]` | Balanced 128-ch blocks | Helix (`1/4` KV @ `ctx ≥ 64K`) | `~19 GiB` / `~32 GiB` |
| **TP=6** | `[6, 6, 5, 5, 5, 5]` | Balanced 128-ch blocks | Helix (`1/6` KV @ `ctx ≥ 64K`) | `~13 GiB` / `~22 GiB` |
| **TP=8** | `[4 × 8]` | Balanced 128-ch blocks | Helix (`1/8` KV @ `ctx ≥ 64K`) | `~10 GiB` / `~17 GiB` |

### Key flags & notes

- **KV cache precision (`--kv-cache bf12|fp8|nvfp4|bf16`):** Default is **`bf12`** (lossless `866 B/tok/layer`, `-24.8%` vs BF16). Use **`--kv-cache fp8`** (`580 B/tok/layer`) or **`--kv-cache nvfp4`** (`392 B/tok/layer`, `2.94×` smaller than BF16, keeping `k_pe` in lossless BF12) for ultra-dense multi-lane 256K serving.
- **Helix sequence-sharded MLA KV (`--kv-parallel auto|heads|helix`):** Default **`auto`** automatically enables 16-token striped Helix KV when `TP >= 2` and `--max-seq-len >= 65536`, dividing MLA KV RAM, prefix snapshots, and KV DRAM reads by `W×` with 100% exact online-softmax merge.
- **NextN/MTP v2 (`--mtp auto|on|off`, `--mtp-depth 1..8`):** Enabled automatically using the bundled Layer-42 NextN weights. `--self-spec-sparse-kv auto` (default) uses a `Sink(64) + Recent(1024)` sparse window only for MTP drafting when `ctx > 1088` while verifying against **100% exact full KV** (`--self-spec-sparse-kv off` disables).
- **Hydragen shared-prefix attention (`--hydragen-attn on|off`):** Default **`on`**. Automatically fuses shared-prefix (`>= 256` tokens) KV reads across concurrent lanes with exact FP32 LSE merging.
- **Low-jitter mixed serving (`--chunked-prefill sarathi`):** Default `auto` (`1024`-token chunks) maximizes bulk prefill throughput; pass `--chunked-prefill sarathi` (`256`-token chunks) to cut p99 decode ITL stutter by **`2.75×`** during concurrent 16K+ prefills.
- **Zero-VRAM speculation & scheduling (ON by default):** `--suffix-drafter on`, `--history-drafts on`, `--scheduler kelly-stall`, and WP08 `--loop-detect on` are active out of the box.
- **Live telemetry (`/metrics`):**
  ```bash
  curl -s http://127.0.0.1:9000/metrics | grep -E "velo_fabric|ling32|spec_"
  ```
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 6. Credits & References

- **Base Model:** InclusionAI ([`inclusionAI/Ling-3.2-air`](https://huggingface.co/inclusionAI/Ling-3.2-air)).
- **ModelOpt NVFP4 + MXFP8 Quantization:** `timbuksu` ([`timbuksu/Ling-3.2-Air-NVFP4`](https://huggingface.co/timbuksu/Ling-3.2-Air-NVFP4)).
- **Hydragen Shared-Prefix Attention:** Jordan Juravsky et al. (2024), *"Hydragen: High-Throughput LLM Inference with Shared Prefixes"*, [arXiv:2402.05099](https://arxiv.org/abs/2402.05099).
- **See also:** [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [VELO_FABRIC.md](../../VELO_FABRIC.md).
