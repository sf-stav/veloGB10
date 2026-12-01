# Google Gemma 4 (31B Dense & 26B-A4B MoE) — step-by-step setup

> **Preview:** Gemma 4 support (31B-it Dense NVFP4/EXL3, 26B-A4B-it MoE NVFP4, DFlash / DFlash2 speculative decoding, multimodal vision, and Velo-Fabric multi-node execution) is in **preview** state in veloGB10.

This guide walks through bringing up **Gemma 4 31B-it** (Dense, NVFP4 or EXL3 `mul1`) and **Gemma 4 26B-A4B-it** (MoE, NVFP4) — both standalone and paired with **DFlash / DFlash2** speculative drafters — on **veloGB10** across **TP=1, TP=2, TP=3, TP=4, TP=6, and TP=8** over **Velo-Fabric** (dual-rail 200GbE RoCEv2 Ethernet, no NCCL, no MPI).

- **Gemma 4 31B-it (Dense) target packs:**
  - **[RedHatAI/gemma-4-31B-it-NVFP4](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4)** *(recommended)* — `23.3 GB` (`21.7 GiB`, 1 safetensors file). Native Blackwell OMMA; fastest long-context prefill (`1.55×` faster at 128K than EXL3) and highest multi-user concurrency.
  - **[nvidia/gemma-4-31B-it-NVFP4](https://huggingface.co/nvidia/gemma-4-31B-it-NVFP4)** — `32.7 GB` (`30.4 GiB`, 4 shards). NVIDIA ModelOpt NVFP4 pack.
  - **[igor255/gemma-4-31b-it-exl3-sc](https://huggingface.co/igor255/gemma-4-31b-it-exl3-sc)** *(branch `SC_4.00bpw_H5_V6`, `18.9 GB`)* — sensitivity-calibrated EXL3 `mul1` pack (non-uniform 2–7 bit text linears, 5-bit LM head, 6-bit vision tower; `SC_5.00bpw_H6_V6` and `SC_6.00bpw_H6_V8` branches also use `mul1`).
  - **[turboderp/gemma-4-31b-it-exl3](https://huggingface.co/turboderp/gemma-4-31b-it-exl3)** *(use `*_mul1` branches only, e.g. `4.00bpw_mul1`)* — uniform EXL3 `mul1` quants (`2.00bpw_mul1` through `6.00bpw_mul1`).
- **Gemma 4 26B-A4B-it (MoE) target packs:**
  - **[RedHatAI/gemma-4-26B-A4B-it-NVFP4](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)** *(recommended)* — `16.5 GB` (`15.3 GiB`, 1 safetensors file).
  - **[nvidia/Gemma-4-26B-A4B-NVFP4](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4)** — `18.8 GB` (`17.5 GiB`, 2 shards).
- **Optional speculative drafters (passed with `--draft-dir`, 100% lossless verification):**
  - For **31B-it**: **[z-lab/gemma-4-31B-it-DFlash](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash)** (`3.07 GB`, `DFlashDraftModel`, `block_size=16` → up to 15 parallel draft tokens/pass, recommended), **[RedHatAI/gemma-4-31B-it-speculator.dflash2](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash2)** (`5.49 GB`, `DFlash2DraftModel`, `block_size=8` with dynamic depthwise conv), or **[RedHatAI/gemma-4-31B-it-speculator.dflash](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash)** (`10.16 GB`, `DFlashDraftModel`, `block_size=8`).
  - For **26B-A4B-it**: **[z-lab/gemma-4-26B-A4B-it-DFlash](https://huggingface.co/z-lab/gemma-4-26B-A4B-it-DFlash)** (`0.86 GB`, `DFlashDraftModel`, `block_size=16`).
- **Architectures:**
  - **31B-it Dense:** 60 layers (`50` sliding `W=1024`, `10` full global), hidden `5376`, intermediate `21504`, `32` Q heads / `16` sliding KV heads (`head_dim 256`) / `4` global KV heads (`global_head_dim 512`), vocab `262,144`, 27-layer 550M ViT vision tower (`hidden 1152`, `3×3` pooling).
  - **26B-A4B-it MoE:** 30 layers (`25` sliding `W=1024`, `5` full global), hidden `2816`, parallel dense branch (`2112`) + `128` routed experts top-8 (`moe_inter 704`), `16` Q heads / `8` sliding KV heads (`head_dim 256`) / `2` global KV heads (`global_head_dim 512`), vocab `262,144`, 27-layer 550M ViT vision tower.
- **Supported topologies:** **TP=1** (single 128 GB DGX Spark — both 31B and 26B-A4B fit easily!) and multi-node **TP=2, TP=3, TP=4, TP=6, and TP=8**.
- **Full context:** trained up to **262,144 tokens (256K)** (`--max-seq-len 262144`; defaults to `65536` on TP=1 and `262144` on TP≥2).

> **EXL3 codebook note (`mul1` only):** When running an EXL3 Gemma 4 pack, veloGB10 requires the **`mul1`** codebook (`igor255/gemma-4-31b-it-exl3-sc` `SC_*` branches or `turboderp/gemma-4-31b-it-exl3` `*_mul1` branches). Non-`mul1` (`mcg`) EXL3 repos — including `turboderp/gemma-4-26B-A4B-it-exl3` — are rejected cleanly at load time so the engine never mis-decodes weights. Use one of the verified NVFP4 packs for Gemma 4 26B-A4B-it.

> **The head ships only the shards each node needs — you do not copy the model or drafter to the node machines.**
> On multi-node runs (`--tp 2|3|4|6|8`), the head plans every rank's target and drafter shards and streams only missing blobs over RoCEv2 bulk RDMA into each node's `~/.cache/gb10_tp` cache.

> **Multimodal vision is supported.** The bundled 27-layer ViT vision tower runs on rank 0 (with bidirectional vision-span attention) and splices image features across all TP ranks automatically. Cap per-image tokens with `--image-max-tokens` (default `280`).

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node. Head and nodes **must** run the same build.

### Model pack & optional drafter (head only)

Download the target model (and optional DFlash/DFlash2 drafter) onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

#### Option A — Gemma 4 31B-it NVFP4 + DFlash *(recommended for 31B)*

```bash
hf download RedHatAI/gemma-4-31B-it-NVFP4 \
  --local-dir ./gemma-4-31B-it-NVFP4

hf download z-lab/gemma-4-31B-it-DFlash \
  --local-dir ./gemma-4-31B-it-DFlash
```

*(Alternative 31B drafter: `hf download RedHatAI/gemma-4-31B-it-speculator.dflash2 --local-dir ./gemma-4-31B-it-speculator.dflash2` — auto-detected from `config.json` with the exact same `--draft-dir` flag.)*

#### Option B — Gemma 4 31B-it EXL3 `mul1` + DFlash

```bash
hf download igor255/gemma-4-31b-it-exl3-sc \
  --revision SC_4.00bpw_H5_V6 \
  --local-dir ./gemma-4-31b-it-exl3-SC_4.00bpw_H5_V6

hf download z-lab/gemma-4-31B-it-DFlash \
  --local-dir ./gemma-4-31B-it-DFlash
```

*(Or `hf download turboderp/gemma-4-31b-it-exl3 --revision 4.00bpw_mul1 --local-dir ./gemma-4-31b-it-exl3-4.00bpw_mul1`.)*

#### Option C — Gemma 4 26B-A4B-it MoE NVFP4 + DFlash

```bash
hf download RedHatAI/gemma-4-26B-A4B-it-NVFP4 \
  --local-dir ./gemma-4-26B-A4B-it-NVFP4

hf download z-lab/gemma-4-26B-A4B-it-DFlash \
  --local-dir ./gemma-4-26B-A4B-it-DFlash
```

Expected directory layout (example for Option A):

```text
gemma-4-31B-it-NVFP4/
├── config.json
├── generation_config.json
├── processor_config.json
├── chat_template.jinja
├── tokenizer.json, tokenizer_config.json
└── model.safetensors                       (~23.3 GB)

gemma-4-31B-it-DFlash/
├── config.json                             (block_size=16, 6 target taps)
└── model.safetensors                       (~3.07 GB)
```

---

## 2. Start the nodes (multi-node TP=2/3/4/6/8 only)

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

The launch commands are identical for **31B-it NVFP4**, **31B-it EXL3**, and **26B-A4B-it MoE NVFP4** — just point `--model-dir` and `--draft-dir` at the pair you downloaded. Omit `--draft-dir` to run plain non-speculative decoding (or pass `--mtp off`).

### Single machine (TP=1) — 31B-it NVFP4 + DFlash

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./gemma-4-31B-it-NVFP4 \
  --draft-dir ./gemma-4-31B-it-DFlash \
  --max-batch 4 --max-seq-len 65536 --max-tokens 32768 \
  --kv-cache bf12 --prefix-cache on --thermal-guard off
```

### Single machine (TP=1) — 26B-A4B-it MoE NVFP4 + DFlash

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./gemma-4-26B-A4B-it-NVFP4 \
  --draft-dir ./gemma-4-26B-A4B-it-DFlash \
  --max-batch 8 --max-seq-len 131072 --max-tokens 32768 \
  --kv-cache bf12 --prefix-cache on --thermal-guard off
```

### TP=2 (1 node + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./gemma-4-31B-it-NVFP4 \
  --draft-dir ./gemma-4-31B-it-DFlash \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 2 \
  --nodes 192.0.2.12:29500 \
  --thermal-guard off
```

### TP=3 (2 nodes + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./gemma-4-31B-it-NVFP4 \
  --draft-dir ./gemma-4-31B-it-DFlash \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 3 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500 \
  --thermal-guard off
```

### TP=4 (3 nodes + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./gemma-4-31B-it-NVFP4 \
  --draft-dir ./gemma-4-31B-it-DFlash \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --thermal-guard off
```

### TP=6 (5 nodes + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./gemma-4-31B-it-NVFP4 \
  --draft-dir ./gemma-4-31B-it-DFlash \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 6 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500 \
  --thermal-guard off
```

### TP=8 (7 nodes + head — peak throughput & 256K headroom)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./gemma-4-31B-it-NVFP4 \
  --draft-dir ./gemma-4-31B-it-DFlash \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --kv-cache bf12 --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

*(For **26B-A4B-it MoE** or **31B-it EXL3** on any multi-node topology above, swap `--model-dir` and `--draft-dir` accordingly.)*

### What you should see

```text
gb10_inference v0.8.1 (veloGB10) — ...
configuration:
  mode           server (OpenAI-compatible HTTP API)
  model          ./gemma-4-31B-it-NVFP4
  topology       TP=8, this box is the head; nodes: 192.0.2.12:29500, ...
  ...
SERVING family=gemma4 model=gemma-4-31B-it-NVFP4 tp=8 ctx=262144 batch=8 kv=bf12 prefix=on mtp=auto spec=dflash port=9000 url=http://0.0.0.0:9000 boot=55.0s
```

Verify the server with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-31B-it-NVFP4","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Performance

Measured live on 8× NVIDIA GB10 (`TP=8`, dual-rail 200GbE ConnectX-7 RoCEv2, `--max-batch 8 --max-seq-len 262144 --kv-cache bf12 --prefix-cache on --thermal-guard off`, Phase-1B Blackwell Tensor-Core attention kernels):

### 31B-it Dense (`NVFP4` vs `EXL3 4.0bpw`) & 26B-A4B-it MoE (`NVFP4`), all with `DFlash` (TP=8)

| Metric (`TP=8`, `256K` ctx, `DFlash`) | **31B-it NVFP4** (`RedHatAI`) | **31B-it EXL3 4.0bpw** (`igor255 SC`) | **26B-A4B-it MoE NVFP4** (`RedHatAI`) |
| --- | ---: | ---: | ---: |
| **Warm Boot** | `~55 s` | `65.1 s` | `45.5 s` |
| **Code Greedy (`T=0`)** | **`120.9 tok/s`** | **`124.0 tok/s`** | **`240.1 tok/s`** |
| **Code Sampled (`T=1.0, p=0.95, k=64`)** | **`99.6 tok/s`** | `96.0 tok/s` | **`178.2 tok/s`** |
| **Story Greedy (`T=0`)** | **`95.0 tok/s`** | `94.7 tok/s` | **`208.5 tok/s`** |
| **Story Sampled** | `77.7 tok/s` | **`80.1 tok/s`** | **`163.0 tok/s`** |
| **8K Context (`7.2K` tok) PF / Decode** | — / **`90.1 tok/s`** | `3,137` / `83.5 tok/s` | **`12,308`** / **`193.7 tok/s`** |
| **32K Context (`28.7K` tok) PF / Decode** | — / **`87.9 tok/s`** | `2,887` / `73.6 tok/s` | **`12,021`** / **`147.9 tok/s`** |
| **64K Context (`57.4K` tok) PF / Decode** | — / `65.8 tok/s` | `2,524` / **`71.3 tok/s`** | **`10,469`** / **`154.0 tok/s`** |
| **128K Context (`114.7K` tok) PF / Decode** | **`2,803` (`40.9 s`) / `58.9 tok/s`** | `1,807` (`63.5 s`) / `58.4 tok/s` | **`8,256`** / **`151.8 tok/s`** |
| **160K Context (`143.3K` tok) PF / Decode** | **`2,157` (`66.4 s`) / `58.5 tok/s`** | — | — |
| **8-Concurrent (`c=8`) Agg Sustained / E2E** | **`579.7` / `517.9 tok/s`** | `508.2` / `465.8 tok/s` | **`1,106.5` / `1,007.1 tok/s`** |

**Pack recommendation:** For **31B-it**, `RedHatAI/gemma-4-31B-it-NVFP4` is the default recommendation — native Blackwell OMMA delivers **1.55× faster 128K prefill** (`40.9 s` vs `63.5 s`), **+14.1% higher 8-user concurrency** (`579.7` vs `508.2 tok/s`), and faster 8K–32K decode. `igor255/gemma-4-31b-it-exl3-sc` (`SC_4.00bpw_H5_V6`) is a great alternative if you prefer EXL3 quantization on short-to-mid context.

---

## 5. Topology Sharding & Operational Notes

### Sharding geometry

| Model | Topology | Sliding Q / KV per Rank (`HD=256`) | Global Q / KV per Rank (`HD=512`) | MLP / MoE Split |
| --- | --- | --- | --- | --- |
| **31B-it Dense** | **TP=1** | `32` / `16` | `32` / `4` | `21504` |
| | **TP=2 / 4 / 8** | `[16/8]` / `[8/4]` / `[4/2]` | `[16/2]` / `[8/1]` / `[4/1*]` | 64-ch aligned balanced |
| | **TP=3 / 6** | Balanced whole-KV groups | Balanced whole-KV groups | 64-ch aligned balanced |
| **26B-A4B-it MoE** | **TP=1** | `16` / `8` | `16` / `2` | `128` experts (`704`) + dense (`2112`) |
| | **TP=2 / 3 / 4 / 6 / 8** | Whole-KV groups across ranks | Whole-KV groups (`n_kv=2` rep. at `W>2`) | EP + 64-ch aligned dense |

*\*On 31B-it at TP=8 (`W > 4` global KV heads) and 26B-A4B-it at `W > 2`, global KV heads replicate cleanly across paired ranks with zero accuracy loss.*

### Key flags & notes

- **KV cache precision (`--kv-cache bf12|fp8|bf16`):** Default is **`bf12`** (0-ULP lossless 12-bit packing: `-25%` KV VRAM and faster memory-bound decode). Pass **`--kv-cache fp8`** for **`1.98×` KV VRAM reduction** (`cos = 0.9994` vs BF16, zero-spill Blackwell TC kernels) when running high concurrency at full 256K context.
- **DFlash / DFlash2 drafter (`--draft-dir <dir>`):** Auto-detects `DFlashDraftModel` (`z-lab`, `RedHatAI .dflash`) vs `DFlash2DraftModel` (`RedHatAI .dflash2`) from `config.json`. Both reuse the target model's `embed_tokens` and vocab-parallel `lm_head`. Optionally cap block width with `--df2-block <2..16>`.
- **Zero-VRAM speculation helpers (ON by default):** `--suffix-drafter on` (Grace-CPU suffix drafter) and `--history-drafts on` (`CopyRecord`) plus `--copy-span on` work automatically alongside DFlash or plain decoding.
- **Thinking control:** Gemma 4 instruct models support per-request `thinking` (`true`/`false` or `{"type":"enabled"|"disabled"}`), `enable_thinking`, and server default `--thinking auto|on|off`.
- **Concurrency & scheduling (`--max-batch`, `--scheduler`, `--chunked-prefill`):** Supports `1..=16` concurrent lanes (default `4` on TP=1, `8` on TP≥2). Uses `--scheduler kelly-stall` by default so short requests never stall behind 128K prefills, and supports `--chunked-prefill sarathi` for lower p99 ITL jitter under heavy mixed traffic.
- **Multi-user scaling (`--exec-mode elastic-pool`):** On 4–8 nodes serving 8–32 simultaneous users, consider `--exec-mode elastic-pool --pool-tp 2` or `--pool-tp 4` to split the cluster into independent TP sub-clusters behind a prefix-affinity HTTP router.
- **Live telemetry (`/metrics`):**
  ```bash
  curl -s http://127.0.0.1:9000/metrics | grep -E "velo_fabric|gemma4|spec_"
  ```
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 6. Credits & References

- **Base Models:** Google DeepMind (Gemma 4 31B-it & Gemma 4 26B-A4B-it).
- **NVFP4 Packs:** RedHatAI ([`RedHatAI/gemma-4-31B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4), [`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) and NVIDIA ([`nvidia/gemma-4-31B-it-NVFP4`](https://huggingface.co/nvidia/gemma-4-31B-it-NVFP4), [`nvidia/Gemma-4-26B-A4B-NVFP4`](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4)).
- **EXL3 `mul1` Packs:** `igor255` ([`igor255/gemma-4-31b-it-exl3-sc`](https://huggingface.co/igor255/gemma-4-31b-it-exl3-sc)) and `turboderp` ([`turboderp/gemma-4-31b-it-exl3`](https://huggingface.co/turboderp/gemma-4-31b-it-exl3)).
- **DFlash / DFlash2 Drafters:** `z-lab` ([`z-lab/gemma-4-31B-it-DFlash`](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash), [`z-lab/gemma-4-26B-A4B-it-DFlash`](https://huggingface.co/z-lab/gemma-4-26B-A4B-it-DFlash)) and RedHatAI ([`RedHatAI/gemma-4-31B-it-speculator.dflash2`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash2), [`RedHatAI/gemma-4-31B-it-speculator.dflash`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dflash)).
- **See also:** [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [VELO_FABRIC.md](../../VELO_FABRIC.md).
