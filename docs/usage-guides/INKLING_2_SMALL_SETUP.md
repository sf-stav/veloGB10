# Inkling-2-Small (`VeloQ1 2.00 bpw`) — step-by-step setup

This guide walks through bringing up **Inkling-2-Small** using the **`VeloQ1 2.00 bpw`** hybrid pack ([`doth4580/Inkling-2-Small-VeloQ1-2.00bpw`](https://huggingface.co/doth4580/Inkling-2-Small-VeloQ1-2.00bpw), **`154 GiB`**) on **VeloEngine** over **Velo-Fabric** (dual-rail 200GbE RoCEv2 Ethernet, no NCCL, no MPI) across **TP=2, TP=3, TP=4, TP=6, and TP=8**.

- **Model pack:** **[`doth4580/Inkling-2-Small-VeloQ1-2.00bpw`](https://huggingface.co/doth4580/Inkling-2-Small-VeloQ1-2.00bpw)** — `154 GiB` (`137.39 GiB` variable-rate `TFP5 v5` routed MoE experts at `1.9988 bpw` + `13.97 GB` exact Gold BF16/F32 attention, AttnRes, SConv, router, embed, LM head & 23L vision tower + verbatim `3.2 GB` 5L/8-tap `mtp.safetensors`). Fits on as few as **2× GB10 (`TP=2`)** at `256K` context (unlocking `DP4×TP2` on an 8-box cluster) and scales cleanly to **8× GB10 (`TP=8`)** with full `FP16` KV cache and `70–81 GiB` free RAM per box.
- **Architecture:** Unlooped **48 layers**, hidden `4608`, `48` Q heads / `8` KV heads (`GQA-6`, `head_dim 128`), `384` routed experts top-8 (`moe_inter 2304`, `SiTU-GLU(4.0, 25.0)`), vocab `201,024`, bundled **5-layer / 8-tap MTP** speculative drafter (`mtp.safetensors`), 23-layer BF16 vision tower (`hidden 1024`, `4096 → 4608` merger).
- **Full context:** trained up to **1,048,576 tokens (1M)** (`--max-seq-len 1048576`; default server launches use `262144`–`327680` with `--max-tokens 65536`). On `TP=8`, `n_kv_heads = 8 == W` gives **zero KV-head replication** across all 8 boxes.

> **The head ships only the shards each node needs — you do not copy the 154 GiB pack to peer machines.**
> The head slices each rank's 128-block inner-TP (`tfq5_tp`) expert shard on the fly with zero temp disk copy and streams only missing blobs over RoCEv2 bulk RDMA into each peer's `~/.cache/gb10_tp` cache (`~31–42 GB/rank` at `TP=8`, `~85 GiB/rank` at `TP=2`). Subsequent warm restarts sync in `< 1 s` and boot `TP=8` in **`~43–45 s`**.

> **Multimodal vision is supported.** The bundled 23-layer BF16 vision tower runs natively on GPU (`~6.6–7.7 ms` per image) and accepts standard OpenAI `image_url` inputs at every topology. Cap per-image tokens with `--image-max-tokens`.

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node. Head and nodes **must** run the same build.

### Model pack (head only)

Download **`doth4580/Inkling-2-Small-VeloQ1-2.00bpw`** onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

```bash
hf download doth4580/Inkling-2-Small-VeloQ1-2.00bpw \
  --local-dir ./Inkling-2-Small-VeloQ1-2.00bpw
```

Expected directory layout (`~154 GiB`):

```text
Inkling-2-Small-VeloQ1-2.00bpw/
├── config.json, generation_config.json, chat_template.jinja
├── tokenizer.json, tokenizer_config.json, special_tokens_map.json
├── tiktoken/tokenizer.model
├── pw_v5_tables.bin                                                          (shared PWV5-2048 LUT)
├── moe_L00.tffp5 ... moe_L47.tffp5                                           (137.39 GiB, 48 TFQ5 layers)
├── model.safetensors.index.json
├── nonmoe-00001-of-00024.safetensors ... nonmoe-00024-of-00024.safetensors   (13.97 GB Gold BF16/F32 + 23L ViT)
├── mtp.safetensors                                                           (3.2 GB bundled 5L/8-tap MTP)
└── quant_manifest.json, rtaq_allocation.json, expert_routing_profile.json
```

There is no separate drafter to download: the **5-layer / 8-tap MTP speculative drafter** (`mtp.safetensors`) is bundled in the pack and enabled automatically (`--mtp auto`).

---

## 2. Start the nodes

On **each peer machine**, start one worker node process before starting the head:

```bash
./gb10_inference --node --port 29500
```

Expected output:

```text
[node-resident] supervisor up on port 29500 — one process per head session; kill this process to stop the node
[node] <hostname> ready: discovery on UDP 29499, control on TCP 29500, cache ~/.cache/gb10_tp
```

Nodes require **no model path and no other flags**. Replace the example RFC 5737 `192.0.2.x` peer addresses below with your own node IPs.

---

## 3. Bring up the server on the head

### TP=8 (7 nodes + head — peak speed, full FP16 KV & 320K–1M context)

```bash
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Inkling-2-Small-VeloQ1-2.00bpw \
  --max-batch 8 --max-seq-len 327680 --max-tokens 65536 \
  --mtp auto --prefix-cache on \
  --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

*(Uses `40–50 GiB` total RAM/box with `70–81 GiB` free at `327,680` full FP16 KV × `batch=8`, holding a full 256K prompt + 64K output simultaneously. Raise `--max-seq-len` up to `1048576` for full 1M context.)*

### TP=2 (1 node + head — minimum 2-box footprint / `DP4×TP2`)

```bash
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Inkling-2-Small-VeloQ1-2.00bpw \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --mtp auto --prefix-cache on \
  --tp 2 \
  --nodes 192.0.2.12:29500 \
  --thermal-guard off
```

> **TP=2 memory note:** `--kv-cache auto` automatically selects FP8 E4M3 KV (`~8.9 GB/rank`) at `256K` context × `batch=4`, keeping total RAM usage at `102–110 GiB/box` (`14.7–22.4 GiB` free) with bundled 5L/8-tap MTP and the 23L vision tower active. On an 8-box cluster you can run 4 independent `TP=2` replicas (`DP4×TP2`).

### TP=4 (3 nodes + head — balanced 4-box cluster)

```bash
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Inkling-2-Small-VeloQ1-2.00bpw \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --mtp auto --prefix-cache on \
  --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --thermal-guard off
```

### TP=6 (5 nodes + head) & TP=3 (2 nodes + head)

```bash
# TP=6 (5 peers)
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Inkling-2-Small-VeloQ1-2.00bpw \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --mtp auto --prefix-cache on \
  --tp 6 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500 \
  --thermal-guard off

# TP=3 (2 peers)
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Inkling-2-Small-VeloQ1-2.00bpw \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --mtp auto --prefix-cache on \
  --tp 3 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500 \
  --thermal-guard off
```

### What you should see

```text
gb10_inference v0.8.2 (veloGB10) — ...
configuration:
  mode           server (OpenAI-compatible HTTP API)
  model          ./Inkling-2-Small-VeloQ1-2.00bpw
  weights        asym_tfq5_chalice_v1
  topology       TP=8, this box is the head; nodes: 192.0.2.12:29500, ...
  ...
SERVING family=inkling2 model=Inkling-2-Small-VeloQ1-2.00bpw tp=8 ctx=327680 batch=8 kv=fp16 prefix=on mtp=on spec=dspark (bundled FP8 drafter) port=9000 url=http://0.0.0.0:9000 boot=44.8s
```

Verify with a quick sampled chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Inkling-2-Small-VeloQ1-2.00bpw","temperature":0.85,"top_p":0.95,"max_tokens":128,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Live Cluster Performance (`VeloQ1 2.00 bpw`)

Measured live on NVIDIA GB10 nodes over dual-rail 200GbE ConnectX-7 RoCEv2 (`Velo-Fabric`), lossless `bf12` attention + `bf12` LM head, bundled 5L/8-tap MTP (exact Leviathan rejection sampling for `T > 0`), distinct prompts per run (no cross-request CopyRecord inflation):

| Benchmark | **TP=2 (`2× GB10`, `256K` FP8 KV)** | **TP=8 (`8× GB10`, `256K` FP16 KV)** | Notes |
| --- | ---: | ---: | --- |
| **Warm Boot (`ctx=262144` / `327680`)** | `94.7–101.1 s` | **`42.7–44.8 s`** | `< 1 s` peer sync + `head-shard-cache` HIT |
| **Per-Box Total RAM Used (Free)** | `102–110 GiB` (`15–22 GiB` free) | **`40–50 GiB`** (`70–81 GiB` free) | Includes `256K` KV, 5L/8-tap MTP, 23L ViT |
| **Plain Decode (`--mtp off`, `T=0` / `T=0.85`)** | `28.5` / `27.9 tok/s` | **`52.2` / `51.1 tok/s`** | Pure FP16 TC TFQ5 MoE + `bf12` attn/head |
| **1-User Code Greedy (`T=0`, MTP)** | **`48.5 tok/s`** *(peak `51.6`)* | **`94.6 tok/s`** *(peak `99.5`)* | `+70%` (TP=2) / `+81%` (TP=8) over plain |
| **1-User Code Sampled (`T=0.85, top_p=0.95`, MTP)** | **`35.7 tok/s`** *(peak `36.8`)* | **`88.3 tok/s`** *(peak `95.8`)* | Exact Leviathan sampling (`0` CPU fallback) |
| **1-User Code Stock-Temp (`T=1.0, top_p=0.95`, MTP)** | `32.4 tok/s` *(peak `33.6`)* | **`75.8 tok/s`** *(peak `77.4`)* | `tau = 2.48–2.49` |
| **1-User Math / Reasoning (`T=0.85, top_p=0.95`, MTP)** | **`47.7 tok/s`** | **`115.7 tok/s`** | `tau = 3.84` (TP=2) / `4.28` (TP=8) |
| **1-User Prose (`T=0` / `T=0.85`, MTP)** | `34.3` / `30.4 tok/s` | **`72.3` / `69.9 tok/s`** | Clean `<\|content_thinking\|>` & `<\|end_message\|>` |
| **`m=4` Concurrent Sustained (`T=0.85` / `T=0`)** | `63.5` / `80.9 tok/s` | **`150.9` / `190.9 tok/s`** | E2E: `55.8/67.4` (TP=2), `133.5/156.1` (TP=8) |
| **`m=8` Concurrent Sustained (`T=0.85` / `T=0`)** | — | **`206.1` / `266.0 tok/s`** | E2E: `181.3` / `208.9 tok/s` (`--max-batch 8`) |
| **8K / 32K Cold Prefill (`tok/s`)** | `1,178` / `903 tok/s` *(94.6K: `656`)* | **`2,413` / `2,440 tok/s`** | Super-batched FP8 TC + Q15.16 MoE |
| **Multi-Turn Prefix-Cache Hit (`TTFT`)** | **`13.1×`** (`4.2K`: `3.51s → 0.27s`) | **`19.7×`** (`8.2K`: `3.42s → 0.17s`) | `100%` prefix-end snapshot reuse |

---

## 5. Topology Sharding & Operational Notes

### `128`-Block `tfq5_tp` Sharding Geometry (`inter = 2304 = 18 × 128`)

| Topology | Q / KV Heads per Rank (`GQA-6`) | `tfq5_tp` Inner Channels / Rank | Rank Shard Size | Attention SP Mode |
| --- | --- | --- | ---: | --- |
| **TP=2** | `[24, 24]` / `[4, 4]` | `[1152, 1152]` *(exact `1.000×`)* | **`84.6 GiB`** | BF16/FP16 SP AG |
| **TP=3** | `[18, 18, 12]` / `[3, 3, 2]` | `[768 × 3]` *(exact `1.000×`)* | **`~56 GiB`** | DeepSpeed-Ulysses 1-RTT A2A |
| **TP=4** | `[12 × 4]` / `[2 × 4]` | `[512, 512, 640, 640]` *(LightHead)* | **`46.5–54.1 GiB`** | DeepSpeed-Ulysses 1-RTT A2A |
| **TP=6** | `[12, 12, 6, 6, 6, 6]` / `[2, 2, 1, 1, 1, 1]` | `[384 × 6]` *(exact `1.000×`)* | **`~33 GiB`** | DeepSpeed-Ulysses 1-RTT A2A |
| **TP=8** | `[6 × 8]` / `[1 × 8]` *(0× KV replication)* | `[256 × 6, 384 × 2]` *(LightHead)* | **`~31–42 GB`** | DeepSpeed-Ulysses 1-RTT A2A |

### Key flags & notes

- **Zero-copy `tfq5_tp` shard shipping:** Automatically engaged whenever `pw_v5_tables.bin` and `moe_L{00..47}.tffp5` are present. Uses 128-block inner-channel TP (`0` dynamic EP straggler variance), caches presliced Rank-0 segments in `~/.cache/gb10_tp/head-rank0`, and streams peer slices directly over RoCEv2 into `~/.cache/gb10_tp`.
- **KV cache (`--kv-cache auto|f16|fp8`):** Default **`auto`** keeps exact FP16 KV when `weights + KV <= 88 GB/rank` (e.g., `TP=8` at `320K` × `batch=8`) and automatically promotes to FP8 E4M3 KV (`~52%` VRAM) when tighter (e.g., `TP=2` at `256K` × `batch=4`).
- **Lossless default optimizations (ON automatically):** `--lm-head-dtype bf12`, `--inkling2-attn-dtype bf12`, `--inkling2-mr-tc auto` (Blackwell TC `6Q` verify), `--mtp-graph on`, `--ragged-spec-budget on`, `--suffix-drafter on`, `--history-drafts on`, `--scheduler kelly-stall`, and WP08 `--loop-detect on`.
- **Opt-in speed levers (default OFF):**
  - `--inkling2-tail-skip <0.0..0.25>`: skips MoE top-8 tail experts (ranks 6–8) whose normalized weight `<= thresh` (e.g. `0.08`, keeping top-5 always).
  - `--inkling2-ulysses-wire bf16`: compresses Ulysses A2A Q/K/V wire by 47% for faster prefill on `TP=3/4/6/8`.
- **Reasoning effort & prefix cache:** Supports per-request `reasoning_effort` (`0`/`"none"`, `"low"`, `"medium"`, `"high"`), OpenAI tool calling (`tools`), multimodal vision (`image_url`), and `usage.prompt_tokens_details.cached_tokens`.
- **Live telemetry (`/metrics`):**
  ```bash
  curl -s http://127.0.0.1:9000/metrics | grep -E "velo_fabric|inkling2_"
  ```
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 6. Credits & References

- **Base Model:** Thinking Machines Lab ([`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small)).
- **VeloQ1 2.00 bpw Pack:** [`doth4580/Inkling-2-Small-VeloQ1-2.00bpw`](https://huggingface.co/doth4580/Inkling-2-Small-VeloQ1-2.00bpw) (`velo_quant` RTAQ + CMPQ + JointQ Asym-TFQ5 + Gold BF16 spine/vision + bundled 5L/8-tap MTP).
- **Companion Guides:** [INKLING_2_MINI_SETUP.md](INKLING_2_MINI_SETUP.md) (26.4B looped MoE + `DotH-DWarp-v1`), [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [VELO_FABRIC.md](VELO_FABRIC.md).
