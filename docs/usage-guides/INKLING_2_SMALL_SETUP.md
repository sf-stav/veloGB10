# Inkling-2-Small (Native NVFP4/MXFP8 & EXL3) — step-by-step setup

> **Preview:** Inkling-2-Small support (Stock Native NVFP4/MXFP8, EXL3 `mul1`, 5-layer/8-tap MTP speculation, 1M context, vision, `O_DIRECT` stage cache, and Velo-Fabric multi-node execution) is in **preview** state in veloGB10.

This guide walks through bringing up **Inkling-2-Small** — both the **stock native NVFP4/MXFP8** checkpoint (`393.5 GB`) and **EXL3 `mul1`** packs (`273.8 GB`) — on **veloGB10** over **Velo-Fabric** (dual-rail 200GbE RoCEv2 Ethernet, no NCCL, no MPI).

- **Supported model packs:**
  - **[thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)** *(recommended for 4–8 nodes)* — `393.5 GB` (`366.5 GiB`, 24 trunk shards + bundled `mtp.safetensors`). Stock native NVFP4 (L0–39) + MXFP8 (L40–47) MoE experts + BF16 vision tower + 5-layer/8-tap MTP drafter. Requires **TP=4, TP=6, or TP=8** on 128 GB DGX Spark boxes.
  - **[0xSero/Inkling-2-Small-EXL3-3.48bpw](https://huggingface.co/0xSero/Inkling-2-Small-EXL3-3.48bpw)** *(for 3–8 nodes)* — `273.8 GB` (`255.0 GiB`, 217 shards, includes `mtp.safetensors`). Unfused per-expert EXL3 **`mul1`** (`3.48 bpw` routed experts; all other tensors preserved from source). Fits on **TP=3, TP=4, TP=6, and TP=8**.
- **Architecture:** Unlooped **48 layers**, hidden `4608`, `48` Q heads / `8` KV heads (`GQA-6`, `head_dim 128`), `384` routed experts top-8 (`moe_inter 2304`), vocab `201,024`, bundled **5-layer / 8-tap MTP** speculative drafter (`mtp.safetensors`), 23-layer BF16 vision tower (`hidden 1024`, `4096 → 4608` merger).
- **Full context:** trained up to **1,048,576 tokens (1M)** (`--max-seq-len 1048576`; defaults to `262144` when omitted). On TP=8, `n_kv_heads = 8 == W` gives **zero KV-head replication** across all 8 boxes.

> **EXL3 codebook note (`mul1` only):** For EXL3 Inkling-2-Small packs, veloGB10 requires the **`mul1`** codebook (`experts.{e}.{gate_proj,up_proj,down_proj}.{trellis,suh,svh,mul1}`), such as `0xSero/Inkling-2-Small-EXL3-3.48bpw`. Third-party **`mcg`**-codebook EXL3 packs (such as `0xSero/Inkling-2-Small-EXL3-4bpw` or `0xSero/Inkling-Small-EXL3-2.5bpw`) are **not** compatible and are rejected cleanly at startup.

> **The head ships only the shards each node needs — you do not copy the 393.5 GB pack to the node machines.**
> The head plans each rank's contiguous expert/attention shard and streams only missing blobs over RoCEv2 bulk RDMA into each node's `~/.cache/gb10_tp` cache. Once built, the `O_DIRECT` stage cache (`--inkling2-stage-cache auto`, default ON) boots an 8-box **393.5 GB** cluster warm in **~14.4–16.0 seconds**!

> **Multimodal vision is supported.** The bundled 23-layer BF16 vision tower runs natively on GPU and accepts images at every topology. Cap per-image tokens with `--image-max-tokens`.

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node. Head and nodes **must** run the same build.

### Model pack (head only)

Download **one** of the two supported packs onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

#### Option A — Stock Native NVFP4/MXFP8 (`393.5 GB`, TP=4/6/8 — recommended)

```bash
hf download thinkingmachines/Inkling-2-Small \
  --local-dir ./Inkling-2-Small
```

#### Option B — Community EXL3 `mul1` 3.48 bpw (`273.8 GB`, TP=3/4/6/8)

```bash
hf download 0xSero/Inkling-2-Small-EXL3-3.48bpw \
  --local-dir ./Inkling-2-Small-EXL3-3.48bpw
```

Expected directory layout (Option A, ~393.5 GB):

```text
Inkling-2-Small/
├── config.json
├── generation_config.json
├── hf_quant_config.json
├── processor_config.json
├── chat_template.jinja
├── tokenizer.json, tokenizer_config.json, special_tokens_map.json
├── tiktoken/
├── model.safetensors.index.json
├── model-00001-of-00024.safetensors ... model-00024-of-00024.safetensors  (~391 GB)
└── mtp.safetensors                                                         (bundled 5L/8-tap MTP)
```

There is no separate drafter to download: the **5-layer / 8-tap MTP speculative drafter** (`mtp.safetensors`) is bundled in both packs and enabled automatically (`--mtp auto`).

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

### TP=8 (7 nodes + head — Stock Native NVFP4/MXFP8, peak speed & up to 1M context)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Small \
  --max-batch 8 --max-seq-len 524288 --max-tokens 65536 \
  --mtp auto --inkling2-expert-act native --prefix-cache on \
  --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

*(Raise `--max-seq-len` up to `1048576` for full 1M context; `--kv-cache auto` automatically switches to FP8 E4M3 KV if `weights + FP16 KV > 88 GB/rank`, or pass `--kv-cache fp8` explicitly.)*

### TP=6 (5 nodes + head — Stock Native or EXL3)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Small \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --mtp auto --inkling2-expert-act native --prefix-cache on \
  --tp 6 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500 \
  --thermal-guard off
```

### TP=4 (3 nodes + head — minimum topology for Stock Native 393.5 GB)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Small \
  --max-batch 2 --max-seq-len 65536 --max-tokens 32768 \
  --mtp auto --kv-cache fp8 --inkling2-expert-act native \
  --inkling2-mxfp8-to-nvfp4 --prefix-cache on \
  --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --thermal-guard off
```

> **TP=4 Stock Native memory note:** At TP=4, Stock Native holds ~`98 GB` of weights per 128 GB box (`~103 GB` with head buffers). Adding `--kv-cache fp8` and `--inkling2-mxfp8-to-nvfp4` (which transcodes MXFP8 layers L40–47 to NVFP4 `4/6-MSE` at load time, reclaiming ~`9.5 GiB`/box at TP=4) gives comfortable headroom. Alternatively, run the `EXL3 3.48 bpw` pack (`~69 GB`/rank at TP=4).

### TP=3 (2 nodes + head — EXL3 3.48 bpw pack only)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Small-EXL3-3.48bpw \
  --max-batch 4 --max-seq-len 131072 --max-tokens 65536 \
  --mtp auto --kv-cache fp8 --prefix-cache on \
  --tp 3 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500 \
  --thermal-guard off
```

### What you should see

```text
gb10_inference v0.8.1 (veloGB10) — ...
configuration:
  mode           server (OpenAI-compatible HTTP API)
  model          ./Inkling-2-Small
  topology       TP=8, this box is the head; nodes: 192.0.2.12:29500, ...
  ...
SERVING family=inkling2 model=Inkling-2-Small tp=8 ctx=524288 batch=8 kv=f16 prefix=on mtp=auto spec=mtp port=9000 url=http://0.0.0.0:9000 boot=16.0s
```

Verify with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Inkling-2-Small","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Performance

Measured live on 8× NVIDIA GB10 (`TP=8`, dual-rail 200GbE ConnectX-7 RoCEv2, `thinkingmachines/Inkling-2-Small` Stock Native NVFP4/MXFP8, full FP16 KV, lossless `bf12` attention + `bf12` LM head, 5L/8-tap MTP):

### 100% Lossless Default Performance (`TP=8`, 8× GB10)

| Benchmark | Measured Result (`veloGB10` TP=8) | Notes |
| --- | ---: | --- |
| **Warm 8-Box Boot (`65K` / `524K` ctx)** | **`14.4 s` / `15.7–16.0 s`** | `O_DIRECT` stage cache (`5.99 GB/s` NVMe) |
| **1-User Code Greedy (`Rust 1536t` / `512t`)** | **`112.2` / `108.0 tok/s`** | 100% lossless (`0-ULP` SHA parity) |
| **1-User Code Sampled (`T=0.85`)** | **`95.4 tok/s`** | Exact target distribution |
| **1-User Prose (`T=0` / `T=0.85`)** | **`79.6` / `71.2 tok/s`** | `80.9 tok/s` peak |
| **8K / 32K / 64K / 128K Prefill (`tok/s`)** | **`3,282` / `3,416` / `3,287` / `2,996`** | Ulysses SP + Pre-Quant SP MoE AG |
| **8K / 32K / 64K / 128K Decode (`tok/s`)** | **`72.1` / `69.9` / `67.5` / `61.4`** | Full FP16 KV |
| **`495K` Long-Context Prefill / Decode** | **`1,512.4` / `89.9 tok/s`** | Full FP16 KV, 0 sparsity, TC `6Q` verify |
| **8-Concurrent (`c=8`) Sustained / E2E** | **`246.2` / `208.5 tok/s`** | `--max-batch 8` |
| **16-Concurrent (`c=16`) Sustained / E2E** | **`342.4` / `273.4 tok/s`** | `--max-batch 16`, graphed `draft_multi` |

### Opt-In Speed / VRAM Levers (`TP=8`, default OFF — changes outputs slightly)

| Configuration (`TP=8`) | Rank-0 VRAM | Code Greedy | Copy-Edit Sampled | Tool Calling |
| --- | ---: | ---: | ---: | :---: |
| **Default (100% Lossless)** | `51.4 GiB` | `70.3 tok/s` | `157.1 tok/s` | `3/3 PASS` |
| **`--inkling2-mxfp8-to-nvfp4`** (L40–47 `4/6-MSE`) | **`46.5 GiB` (`-38 GiB` cluster)** | **`90.3 tok/s` (`+28.6%`)** | **`185.7 tok/s` (`+18.2%`)** | `3/3 PASS` |
| **`--inkling2-tail-skip 0.08`** (prune weak ranks 6–8) | `51.4 GiB` | **`98.5 tok/s` (`+40.2%`)** | **`197.9 tok/s` (`+26.0%`)** | `3/3 PASS` |

*(Measured on the Inkling-2 Strata Wave-3 A/B benchmark harness with `--history-drafts off`.)*

---

## 5. Topology Sharding & Operational Notes

### Sharding geometry

| Topology | Q / KV Heads per Rank (`GQA-6`) | Native Pack Weights / Rank | EXL3 3.48 bpw Weights / Rank | Attention SP Mode |
| --- | --- | ---: | ---: | --- |
| **TP=3** *(EXL3 only)* | `[18, 18, 12]` / `[3, 3, 2]` | *(exceeds 128 GB)* | `~91 GiB` | DeepSpeed-Ulysses 1-RTT A2A |
| **TP=4** | `[12 × 4]` / `[2 × 4]` | `~98 GiB` *(use `--kv-cache fp8`)* | `~69 GiB` | DeepSpeed-Ulysses 1-RTT A2A |
| **TP=6** | `[12, 12, 6, 6, 6, 6]` / `[2, 2, 1, 1, 1, 1]` | `~66 GiB` | `~46 GiB` | DeepSpeed-Ulysses 1-RTT A2A |
| **TP=8** | `[6 × 8]` / `[1 × 8]` *(0× KV replication)* | **`~49 GiB`** | **`~35 GiB`** | DeepSpeed-Ulysses 1-RTT A2A |

### Key flags & notes

- **Expert activation precision (`--inkling2-expert-act native|a16`):** Recommended **`native`** on Stock Native packs to execute Blackwell FP4/FP8 Tensor Core MoE GEMMs (`a16` matches the 16-bit PyTorch reference). Ignored on EXL3 packs.
- **`O_DIRECT` stage cache (`--inkling2-stage-cache auto|on|off`):** Default **`auto`** caches per-rank repacked weights locally after first boot, cutting warm 8-box boot from `~125 s` down to **`14.4–16.0 s`**.
- **KV cache (`--kv-cache auto|f16|fp8`):** Default **`auto`** keeps exact FP16 KV when `weights + KV <= 88 GB/rank` and automatically promotes to FP8 E4M3 KV (`~52%` VRAM) when tighter.
- **Lossless default optimizations (ON automatically):** `--lm-head-dtype bf12`, `--inkling2-attn-dtype bf12`, `--inkling2-mr-tc auto` (Blackwell TC `6Q` verify), `--mtp-graph on`, `--ragged-spec-budget on`, `--suffix-drafter on`, `--history-drafts on`, `--scheduler kelly-stall`, and WP08 `--loop-detect on`.
- **Opt-in speed/VRAM levers (default OFF):**
  - `--inkling2-mxfp8-to-nvfp4`: transcodes MXFP8 layers L40–47 to Four-Over-Six NVFP4 at load time (`-4.75 GiB/box`, `-38 GiB` across TP=8, faster decode/prefill).
  - `--inkling2-tail-skip <0.0..0.25>`: skips MoE top-8 tail experts (ranks 6–8) whose normalized weight `<= thresh` (e.g. `0.08`, keeping top-5 always).
  - `--inkling2-ulysses-wire bf16`: compresses Ulysses A2A Q/K/V wire by 47% for faster prefill on TP=3/4/6/8.
- **Reasoning effort & prefix cache:** Supports per-request `reasoning_effort` (`0`/`"none"`, `"low"`, `"medium"`, `"high"`) and OpenAI `usage.prompt_tokens_details.cached_tokens`.
- **Live telemetry (`/metrics`):**
  ```bash
  curl -s http://127.0.0.1:9000/metrics | grep -E "velo_fabric|inkling2_"
  ```
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 6. Credits & References

- **Model:** Thinking Machines Lab ([`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small)).
- **EXL3 `mul1` Quantization:** `0xSero` ([`0xSero/Inkling-2-Small-EXL3-3.48bpw`](https://huggingface.co/0xSero/Inkling-2-Small-EXL3-3.48bpw)).
- **Companion Guide:** [INKLING_2_MINI_SETUP.md](INKLING_2_MINI_SETUP.md) (26.4B looped MoE + `DotH-DWarp-v1`), [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [VELO_FABRIC.md](../../VELO_FABRIC.md).
