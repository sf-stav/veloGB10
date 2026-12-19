# Qwen 3.8 Flash-Next FP4-Local — step-by-step setup

This guide walks through bringing up **Qwen3.8-Flash-Next** from a **ModelOpt FP4-Local** checkpoint (`NVFP4` routed experts + `MXFP8` dense/attention + `BF16` head & optional bundled EXL3 MTP sidecar) on **VeloEngine** across **TP=1, TP=2, TP=4, TP=6, and TP=8**.

*(Looking for the EXL3 trellis packs instead? See [QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md).)*

- **Supported model packs:**
  - **[doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP)** *(recommended)* — `103.1 GB` (`96.0 GiB`, 21 shards + bundled `mtp-doth-2.6bpw.safetensors` sidecar for faster speculative acceptance).
  - **[doth4580/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-FP4-Local)** — `103.1 GB` (`96.0 GiB`, 21 shards + bundled `mtp-2.6bpw.safetensors` stock MTP sidecar).
  - **[nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)** — `102.3 GB` (`95.2 GiB`, 21 shards). Upstream NVIDIA ModelOpt checkpoint (no MTP sidecar bundled; runs plain decode unless an EXL3 MTP sidecar is placed in the folder).
- **Architecture:** 48 layers (**36** linear Gated DeltaNet `GDN` + **12** full sparse QSA attention), hidden `2560`, `24` Q heads / `2` KV heads (`head_dim 256`), `16` GDN K-heads / `48` GDN V-heads, `512` routed experts top-10 (`moe_inter 640`), vocab `248,320`, 27-layer ViT vision tower (`hidden 1152`).
- **Supported topologies:** **TP=1** (single 128 GB DGX Spark), **TP=2, TP=4, TP=6, and TP=8**. *(Note: **TP=3** is not supported by Qwen3.8-Flash-Next's 2-KV-head `kv_span` sharding.)*
- **Full context:** trained up to **262,144 tokens (256K)** (`--max-seq-len 262144`).

> **The head ships only the shards each node needs — you do not copy the 103 GB pack to the node machines.**
> On multi-node runs (`--tp 2|4|6|8`), the head plans every rank's shard (including the bundled MTP sidecar if present) and streams only missing blobs over RoCEv2 bulk RDMA into each node's `~/.cache/gb10_tp` cache.

> **Byte-for-byte cross-TP greedy parity:** Greedy decoding (`T=0`) is verified byte-for-byte identical across **all 5 topologies** (`TP=1, TP=2, TP=4, TP=6, and TP=8`), including odd-`N=9` GDN `in_proj_a/b` sharding at TP=6.

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels (`gpu_fp4l`, `gpu_exl3`, etc.) embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node. Head and nodes **must** run the same build.

### Model pack (head only)

Download **one** of the FP4-Local packs onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

#### Option A — With DotH-MTP sidecar *(recommended)*

```bash
hf download doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP \
  --local-dir ./Qwen3.8-Flash-Next-FP4-Local-DotH-MTP
```

#### Option B — With stock MTP sidecar

```bash
hf download doth4580/Qwen3.8-Flash-Next-FP4-Local \
  --local-dir ./Qwen3.8-Flash-Next-FP4-Local
```

#### Option C — Upstream NVIDIA stock pack (no MTP sidecar)

```bash
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local \
  --local-dir ./Qwen3.8-Flash-Next-FP4-Local-NVIDIA
```

Expected directory layout (Option A, ~103.1 GB):

```text
Qwen3.8-Flash-Next-FP4-Local-DotH-MTP/
├── config.json
├── generation_config.json
├── hf_quant_config.json
├── chat_template.jinja
├── tokenizer.json, tokenizer_config.json, vocab.json, merges.txt
├── model.safetensors.index.json
├── model-00001-of-00021.safetensors ... model-00021-of-00021.safetensors  (~102 GB)
└── mtp-doth-2.6bpw.safetensors                                             (~850 MB, auto-detected)
```

---

## 2. Start the nodes (multi-node TP=2/4/6/8 only)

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

### Single machine (TP=1)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-Flash-Next-FP4-Local-DotH-MTP \
  --max-batch 3 --max-seq-len 65536 --max-tokens 32768 \
  --prefix-cache on --thermal-guard off
```

> **TP=1 memory note:** The `96 GiB` FP4-Local pack leaves ~`25 GiB` of unified memory on a 128 GB box; the engine automatically fits `--max-batch` (e.g. `batch=3` at `65536` ctx, or `batch=1` at `262144` ctx). For higher concurrency at full 256K context, use TP=2 or higher.

### TP=2 (1 node + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-Flash-Next-FP4-Local-DotH-MTP \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 2 \
  --nodes 192.0.2.12:29500 \
  --thermal-guard off
```

### TP=4 (3 nodes + head — peak single-user decode)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-Flash-Next-FP4-Local-DotH-MTP \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --thermal-guard off
```

### TP=6 (5 nodes + head — peak sampled/story decode & 4-user batch)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-Flash-Next-FP4-Local-DotH-MTP \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 6 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500 \
  --thermal-guard off
```

### TP=8 (7 nodes + head — fastest long-context prefill)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-Flash-Next-FP4-Local-DotH-MTP \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

### What you should see

```text
gb10_inference v0.8.1 (veloGB10) — ...
[exl3-serve] <host>: loading FP4-Local pack ./Qwen3.8-Flash-Next-FP4-Local-DotH-MTP ...
[exl3-serve] MTP chain-verify ON (sidecar: mtp-doth-2.6bpw.safetensors)
[exl3-serve] listening on 0.0.0.0:9000 (model id: Qwen3.8-Flash-Next-FP4-Local-DotH-MTP)
```

Verify with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next-FP4-Local-DotH-MTP","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Performance

Measured live on NVIDIA GB10 nodes over dual-rail 200GbE ConnectX-7 RoCEv2 (`ctx=65536`, `MTP` enabled, `--prefix-cache on`, `c=4` mixed workload, `24.3K` haystack with needle recall):

| Topology | Free RAM (Head) | Code Greedy (`T=0`) | Code Sampled (`T=0.85`) | Story (`T=0.85`) | Prefix Hit TTFT (`~3.8K` tok) | `c=4` Agg Sust / E2E | `24K` LongCtx PF / Decode |
| :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **TP=1** | `24.7 GiB` | `40.7 tok/s` | `37.0 tok/s` | `35.0 tok/s` | `3,298 → 224 ms` | `88.4 / 51.4 tok/s` | `1,843` / `62.4 tok/s` |
| **TP=2** | `28.5 GiB` | `78.7 tok/s` | `76.5 tok/s` | `60.4 tok/s` | `1,393 → 168 ms` | `131.9 / 102.0 tok/s` | `3,042` / `99.3 tok/s` |
| **TP=4** | `45.7 GiB` | **`95.3 tok/s`** | `73.0 tok/s` | `78.2 tok/s` | `1,080 → 154 ms` | `134.2 / 100.9 tok/s` | `3,734` / `107.5 tok/s` |
| **TP=6** | `53.4 GiB` | `90.9 tok/s` | **`79.2 tok/s`** | **`84.6 tok/s`** | `1,088 → 141 ms` | **`136.3 / 105.6 tok/s`** | `3,724` / **`137.7 tok/s`** |
| **TP=8** | `53.6 GiB` | `87.8 tok/s` | `73.2 tok/s` | `83.0 tok/s` | **`956 → 151 ms`** | `106.0 / 93.3 tok/s` | **`4,300`** / `116.1 tok/s` |

*All 5 topologies (`TP=1, 2, 4, 6, 8`) produced **100% byte-for-byte identical** greedy code output and passed exact `24K` needle recall, prefix-cache LRU hits, `stop` sequences, `/v1/completions` (with `echo: true`), and OpenAI tool calling.*

---

## 5. Topology Sharding & Operational Notes

### Sharding geometry

| Topology | Q / KV Heads per Rank (`24Q / 2KV`) | GDN K / V Heads per Rank (`16K / 48V`) | MoE Routing / Sharding |
| --- | --- | --- | --- |
| **TP=1** | `24` / `2` | `16` / `48` | Local (`512` NVFP4 experts) |
| **TP=2** | `[12, 12]` / `[1, 1]` | `[8, 8]` / `[24, 24]` | Interleaved / EP across 2 ranks |
| **TP=4** | `[6 × 4]` / `[1* × 4]` | `[4 × 4]` / `[12 × 4]` | Sharded across 4 ranks |
| **TP=6** | `[4 × 6]` / `[1* × 6]` | `[3, 3, 3, 3, 2, 2]` / `[9, 9, 9, 9, 6, 6]` | Sharded across 6 ranks *(odd `N=9` natively supported)* |
| **TP=8** | `[3 × 8]` / `[1* × 8]` | `[2 × 8]` / `[6 × 8]` | Sharded across 8 ranks |

*\*At `W >= 4`, the 2 attention KV heads replicate cleanly across groups of ranks while the 36 GDN linear-attention layers remain 100% disjoint (`1/W` state per rank).*

### Key flags & notes

- **Bundled MTP sidecar (`--fp4l-mtp-sidecar auto|off`):** Default **`auto`** automatically detects and loads `mtp-doth-2.6bpw.safetensors` or `mtp-2.6bpw.safetensors` when present in `--model-dir` (100% lossless target verification). Pass `--fp4l-mtp-sidecar off` (or `--mtp off`) to disable sidecar drafting.
- **Verify `lm_head` precision (`--fp4l-lm-head bf16|f16|mxfp8`):** Default **`bf16`** (exact stored BF16 bits). Opt-in `--fp4l-lm-head mxfp8` halves `lm_head` bandwidth per step at the cost of slight logit perturbation.
- **FP4-Local vs EXL3 3.05 bpw:** Prefer **EXL3 3.05 bpw** ([QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md)) for maximum decode speed (`125.8` vs `95.3 tok/s` at TP=4) and smaller RAM footprint (`80 GiB` vs `96 GiB`); prefer **FP4-Local** when you want NVIDIA's official ModelOpt NVFP4/MXFP8 quantization fidelity.
- **Vision & context:** Image inputs are supported (`--image-max-edge`, default `1024`); video and audio return `400`. Max context is `262,144` tokens.
- **Live telemetry (`/metrics`):**
  ```bash
  curl -s http://127.0.0.1:9000/metrics | grep -E "velo_fabric|exl3|spec_"
  ```
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 6. Credits & References

- **Base Model:** Qwen Team (Alibaba) — Qwen3.8-Flash-Next.
- **ModelOpt FP4-Local Quantization:** NVIDIA ([`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)).
- **FP4-Local + MTP Sidecar Bundles:** [`doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP`](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP) and [`doth4580/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-FP4-Local).
- **Companion Guide:** [QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md) (EXL3 1.66–6.05 bpw & Lygodactylus), [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md).
