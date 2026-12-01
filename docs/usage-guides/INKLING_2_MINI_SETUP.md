# Inkling-2-Mini NVFP4 (+ DotH-DWarp-v1 Drafter) — step-by-step setup

> **Preview:** Inkling-2-Mini support (including the `DotH-DWarp-v1` speculative drafter and Velo-Fabric multi-node execution) is in **preview** state in veloGB10.

This guide walks through bringing up **Inkling-2-Mini** (stock `NVFP4 / MXFP8` looped MoE) with either its **bundled 3-layer stock `DSpark` (`mtp.safetensors`)** drafter or our **custom [`DotH-DWarp-v1`](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1)** speculative drafter on **veloGB10** over **Velo-Fabric** (dual-rail 200GbE RoCEv2 Ethernet, no NCCL, no MPI), at **TP=1, TP=2, TP=3, TP=4, TP=6, and TP=8**.

*(Looking for the larger 48-layer Inkling-2-Small? See [INKLING_2_SMALL_SETUP.md](INKLING_2_SMALL_SETUP.md).)*

- **Target model:** **[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** — stock NVFP4 / MXFP8 checkpoint (~19 GB total on disk: `model-00001-of-00001.safetensors` ~19 GB + bundled `mtp.safetensors` 607 MB).
- **Optional custom drafter (recommended for +30–38% higher median decode):** **[doth4580/Inkling-2-Mini-DotH-DWarp-v1](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1)** — ~1.1 GB repo containing both canonical BF16 (`dwarp.safetensors`, 800 MiB) and pre-quantized Four-Over-Six NVFP4 (`dwarp_nvfp4.safetensors`, 321 MiB), activated with `--spec-source dwarp --draft-dir <dir>`.
- **Architecture:** 24 physical layers executed as 48 looped visits, `128` routed experts top-8 (`moe_inter 1152`), hidden `2304`, `24` Q heads / `8` KV heads (`head_dim 128`), vocab `201,024` (`200,058` unpadded), bundled 3-layer MTP speculative drafter, 23-layer BF16 vision tower (`0.64 GB`).
- **Supported topologies:** **TP=1** (single 128 GB DGX Spark) and multi-node **TP=2, TP=3, TP=4, TP=6, and TP=8** (plus `--exec-mode elastic-pool` for multi-user `DP2×TP4` / `DP4×TP2`).
- **Full context:** trained up to **1,048,576 tokens (1M)** (`--max-seq-len 1048576`; defaults to `262144` when omitted).

### About `DotH-DWarp-v1` (our custom draft model)

[`doth4580/Inkling-2-Mini-DotH-DWarp-v1`](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1) is our own open-weights, hardware-co-designed 419M-parameter speculative drafter trained specifically for `thinkingmachines/Inkling-2-Mini` on the **DWarp** framework (162M on-policy tokens across code, math, prose, tool calls, and long context). Unlike the stock 3-layer `mtp.safetensors` drafter — which collapses to `1–12%` acceptance on creative prose and scans the full 103 MB vocabulary projection per draft step — `DWarp-v1` uses a 4-layer hybrid SWA+Global block-diffusion backbone (`B = 16`, up to 15 parallel draft tokens per pass) wrapped in grouped dynamic convolutions (`DynConv2`), a **32 KB L1-resident Top-64 Markov shortlist**, plausibility-gated Carry-Over Edit (`q >= 0.05`), and an asymmetric `4/6-MSE` NVFP4 backbone. Every drafted token undergoes exact target verification (`100%` mathematically lossless for both greedy `T=0` and sampled `T>0`), delivering **+29.6% to +37.7% higher median decode** across TP=1/2/4 and eliminating high-entropy prose collapse. Full architecture details, offline ablations, and PyTorch reference code are published on the [**DWarp-v1 Hugging Face model card**](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1).

> **The head ships only the shards each node needs — you do not copy the model or DWarp drafter to the node machines.**
> On multi-node runs (`--tp 2|3|4|6|8`), the head plans every rank's shard (including `dwarp_nvfp4.safetensors` / `dwarp.safetensors` when `--spec-source dwarp` is enabled) and streams missing blobs over RoCEv2 bulk RDMA into each node's `~/.cache/gb10_tp` cache. Warm restarts boot in **~13–15 seconds**.

> **Multimodal vision is supported.** The bundled 23-layer BF16 vision tower runs natively on GPU and accepts image inputs at every topology. Cap per-image LM tokens with `--image-max-tokens`.

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels (`gpu_inkling2`, including all 38 `ink7_*` DWarp kernels) embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node. Head and nodes **must** run the same build.

### Model pack & optional `DWarp-v1` drafter (head only)

Download the stock checkpoint — and optionally `DotH-DWarp-v1` — onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

```bash
hf download thinkingmachines/Inkling-2-Mini \
  --local-dir ./Inkling-2-Mini

# Optional (recommended): download our custom DWarp-v1 drafter
hf download doth4580/Inkling-2-Mini-DotH-DWarp-v1 \
  --local-dir ./Inkling-2-Mini-DotH-DWarp-v1
```

Expected directory layout:

```text
Inkling-2-Mini/                            (~19 GB)
├── config.json
├── generation_config.json
├── hf_quant_config.json
├── processor_config.json
├── chat_template.jinja
├── tokenizer.json, tokenizer_config.json, special_tokens_map.json
├── tiktoken/
├── model.safetensors.index.json
├── model-00001-of-00001.safetensors       (~19 GB — NVFP4/MXFP8 trunk + BF16 vision tower)
└── mtp.safetensors                        (607 MB — bundled stock 3-layer DSpark drafter)

Inkling-2-Mini-DotH-DWarp-v1/              (~1.1 GB, optional)
├── dwarp_config.json                      (architecture & 5-tap config)
├── dwarp_nvfp4.safetensors                (321 MiB — pre-quantized 4/6-MSE NVFP4, auto-selected!)
└── dwarp.safetensors                      (800 MiB — canonical BF16 weights)
```

> **Automatic NVFP4 selection:** When both `dwarp_nvfp4.safetensors` and `dwarp.safetensors` are present in `--draft-dir`, `--inkling2-dwarp-dtype auto` (the default) automatically loads the faster 321 MiB `dwarp_nvfp4.safetensors` checkpoint (`0.5 s` load on TP=4). Override with `--inkling2-dwarp-dtype fp8` or `bf16` if you want to run directly from `dwarp.safetensors`.

---

## 2. Start the nodes (multi-node TP=2/3/4/6/8 only)

> **Single machine (TP=1) needs no node process.** Skip directly to §3 and use a TP=1 command.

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

### Option A — Recommended: `Inkling-2-Mini` + `DotH-DWarp-v1` (`--spec-source dwarp --draft-dir`)

#### Single machine (TP=1 + DWarp-v1)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Mini \
  --spec-source dwarp --draft-dir ./Inkling-2-Mini-DotH-DWarp-v1 \
  --max-batch 8 --max-seq-len 65536 --max-tokens 32768 \
  --inkling2-expert-act native --prefix-cache on --thermal-guard off
```

#### TP=2 (1 node + head + DWarp-v1 — ~111 tok/s median, approaches TP=4 Stock!)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Mini \
  --spec-source dwarp --draft-dir ./Inkling-2-Mini-DotH-DWarp-v1 \
  --max-batch 8 --max-seq-len 65536 --max-tokens 32768 \
  --inkling2-expert-act native --prefix-cache on --tp 2 \
  --nodes 192.0.2.12:29500 \
  --thermal-guard off
```

#### TP=4 (3 nodes + head + DWarp-v1 — 168 tok/s median, 233 tok/s c=4)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Mini \
  --spec-source dwarp --draft-dir ./Inkling-2-Mini-DotH-DWarp-v1 \
  --max-batch 8 --max-seq-len 65536 --max-tokens 32768 \
  --inkling2-expert-act native --prefix-cache on --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --thermal-guard off
```

#### TP=3 / TP=6 / TP=8 (+ DWarp-v1)

Use the same `--spec-source dwarp --draft-dir ./Inkling-2-Mini-DotH-DWarp-v1` flags with `--tp 3` (2 nodes), `--tp 6` (5 nodes), or `--tp 8` (7 nodes):

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Mini \
  --spec-source dwarp --draft-dir ./Inkling-2-Mini-DotH-DWarp-v1 \
  --max-batch 8 --max-seq-len 131072 --max-tokens 65536 \
  --inkling2-expert-act native --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

---

### Option B — Stock `Inkling-2-Mini` with bundled `mtp.safetensors` (`DSpark`)

Omit `--spec-source dwarp --draft-dir ...` (default `--mtp auto` activates the bundled `mtp.safetensors` drafter automatically):

#### Single machine (TP=1)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Mini \
  --max-batch 8 --max-seq-len 65536 --mtp on \
  --inkling2-expert-act native --prefix-cache on --thermal-guard off
```

#### TP=2 / TP=3 / TP=4 / TP=6 / TP=8 (example: TP=8)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Mini \
  --max-batch 8 --max-seq-len 262144 --mtp on \
  --inkling2-expert-act native --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

#### Multi-user Elastic Pool (`DP2 × TP4` or `DP4 × TP2` on 8 nodes — up to `1,128 tok/s` e2e at `c=32`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Inkling-2-Mini \
  --spec-source dwarp --draft-dir ./Inkling-2-Mini-DotH-DWarp-v1 \
  --exec-mode elastic-pool --pool-tp 4 \
  --max-batch 16 --max-seq-len 32768 --inkling2-expert-act native \
  --prefix-cache on \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

### What you should see

```text
gb10_inference v0.8.1 (veloGB10) — ...
configuration:
  mode           server (OpenAI-compatible HTTP API)
  model          ./Inkling-2-Mini
  topology       TP=4, this box is the head; nodes: 192.0.2.12:29500, 192.0.2.13:29500, 192.0.2.14:29500
  ...
[boot] 2026-11-30 12:00:02 notice: --spec-source dwarp --draft-dir ./Inkling-2-Mini-DotH-DWarp-v1: DWarp-v1 drafter active (max_drafts=15, shortlist=64, edit=on, dtype=Auto, tree=Off; 100% lossless target verify)
SERVING family=inkling2 model=Inkling-2-Mini tp=4 ctx=65536 batch=8 kv=f16 prefix=on mtp=auto spec=dwarp port=9000 url=http://0.0.0.0:9000 boot=37.0s
```

Verify with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Inkling-2-Mini","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Performance

### Stock `DSpark` (`mtp.safetensors`) vs. `DotH-DWarp-v1` (`VeloBenchmark 0.4.2 · 1_DECODE_TEST`)

Measured live on NVIDIA DGX Spark / GB10 (`sm_121a`, 4-turn mixed session: Ansi C, Python, Philosophy, Story):

| Topology | Drafter | Median Decode | TPOT | Ansi C (Med) | Python (Med) | Philosophy (Med) | Story (Med / Acc) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TP=1** | Stock `DSpark` | `56.8 tok/s` | `19.9 ms` | `64.3 tok/s` | `88.1 tok/s` | `51.8 tok/s` | `41.7 tok/s` (`12%`) |
| **TP=1** | **`DWarp-v1`** | **`73.6 tok/s (+29.6%)`** | **`18.2 ms (-8.5%)`** | **`94.2 tok/s (+46.5%)`** | **`91.7 tok/s (+4.1%)`** | **`56.4 tok/s (+8.9%)`** | **`43.5 tok/s (+4.3%) / 22%`** |
| **TP=2** | Stock `DSpark` | `80.6 tok/s` | `14.8 ms` | `131 tok/s` | `137 tok/s` | `65.3 tok/s` | `65.6 tok/s` (`1%`) |
| **TP=2** | **`DWarp-v1`** | **`111 tok/s (+37.7%)`** | **`11.8 ms (-20.3%)`** | **`135 tok/s (+3.1%)`** | **`151 tok/s (+10.2%)`** | **`88.9 tok/s (+36.1%)`** | **`78.6 tok/s (+19.8%) / 44%`** |
| **TP=4** | Stock `DSpark` | `122 tok/s` | `10.5 ms` | **`198 tok/s`** | **`208 tok/s`** | `103 tok/s` | `90.0 tok/s` (`2%`) |
| **TP=4** | **`DWarp-v1`** | **`168 tok/s (+37.7%)`** | **`8.7 ms (-17.1%)`** | `195 tok/s` (`-1.5%`) | `201 tok/s` (`-3.4%`) | **`119 tok/s (+15.5%)`** | **`104 tok/s (+15.6%) / 38%`** |

*On 4-concurrent serving (`TP=4`, `c=4`), `DWarp-v1`'s batched `draft_multi` reaches **`233.2 tok/s`** (`+9.7%` over Stock `DSpark` `212.5 tok/s`), with `100%` character-for-character greedy exactness verified against Stock `DSpark` and plain decoding.*

### TP=8 Long-Context & Multi-User Scaling (`Stock DSpark` + Elastic Pool)

| Benchmark (`Inkling-2-Mini`, `8× GB10`) | Measured Result | Notes |
| --- | ---: | --- |
| **TP=8 Code Greedy / Sampled** | **`208.9` / `162.7 tok/s`** | `35.5 s` boot |
| **TP=8 Story Greedy / Sampled** | **`142.0` / `118.6 tok/s`** | — |
| **TP=8 `8K` / `32K` / `64K` / `128K` Prefill** | **`7,869` / `7,862` / `7,366` / `6,667 tok/s`** | Ulysses SP |
| **TP=8 `8K` / `32K` / `64K` / `128K` Decode** | **`157.2` / `166.0` / `105.1` / `106.8 tok/s`** | Exact 2-pass TC multi-row verify |
| **TP=8 `c=8` Agg Sustained / E2E** | **`647.2` / `534.7 tok/s`** | `--max-batch 8` |
| **Elastic Pool `DP2×TP4` (`c=32` E2E / TTFT)** | **`1,128.0 tok/s` / `935 ms`** | `+43%` e2e & **`5.7×` lower TTFT** vs sym TP=8 |
| **Elastic Pool `DP4×TP2` (`c=32` Sust / TTFT)** | **`2,028.8 tok/s` / `638 ms`** | **`8.4×` lower TTFT** vs sym TP=8 |

---

## 5. Topology Sharding & Operational Notes

### Sharding geometry

| Topology | Q Heads / KV Heads per Rank | MoE Inner Channels per Rank (64-ch aligned) | Attention SP Mode | Speculative Drafter |
| --- | --- | --- | --- | --- |
| **TP=1** | `24` / `8` | `1152` | Single-node | Local (`DWarp-v1` or `DSpark`) |
| **TP=2** | `[12, 12]` / `[4, 4]` | `[576, 576]` (exact) | SP Prefill (fused dual-rail AG+RS) | Vocab-parallel (`≤ 1 KiB` accept) |
| **TP=3** | `[9, 9, 6]` / `[3, 3, 2]` | `[384 × 3]` (exact) | DeepSpeed-Ulysses (1-RTT A2A) | Vocab-parallel (`≤ 1 KiB` accept) |
| **TP=4** | `[6 × 4]` / `[2 × 4]` | `[320, 320, 256, 256]` | DeepSpeed-Ulysses (1-RTT A2A) | Vocab-parallel (`≤ 1 KiB` accept) |
| **TP=6** | `[6, 6, 3, 3, 3, 3]` / `[2, 2, 1, 1, 1, 1]` | `[192 × 6]` (exact) | DeepSpeed-Ulysses (1-RTT A2A) | Vocab-parallel (`≤ 1 KiB` accept) |
| **TP=8** | `[3 × 8]` / `[1 × 8]` | `[192 × 4, 128 × 4]` | DeepSpeed-Ulysses (1-RTT A2A) | Vocab-parallel (`≤ 1 KiB` accept) |

### Key flags & notes

- **`DWarp-v1` drafter flags:**
  - `--spec-source dwarp --draft-dir <dir>`: enables `DWarp-v1` (replaces the old `--inkling2-dwarp` flag).
  - `--inkling2-dwarp-dtype auto|nvfp4|fp8|bf16`: default `auto` loads `dwarp_nvfp4.safetensors` when present (else FP8 from `dwarp.safetensors`).
  - `--inkling2-dwarp-shortlist 64|128|0`: default `64` (32 KB L1-resident shortlist, 100% mathematically lossless).
  - `--inkling2-dwarp-edit on|off`: default `on` (plausibility-gated Carry-Over Edit `q >= 0.05`; pass `off` on pure `T=0` deterministic code-only servers for +3–5% extra greedy code speed).
  - `--inkling2-dwarp-max-drafts <1..15>`: default `15`.
- **Expert activation precision (`--inkling2-expert-act native|a16`):** Recommended **`native`** for Blackwell FP4/FP8 tensor cores (`a16` is the 16-bit PyTorch reference).
- **KV cache (`--kv-cache auto|f16|fp8`):** Default `auto` keeps FP16 KV and promotes to FP8 E4M3 KV automatically if box memory is tight (or force `--kv-cache fp8` for high concurrency at 256K–1M context).
- **Lossless default wins (ON automatically):** `--lm-head-dtype bf12`, `--inkling2-attn-dtype bf12`, `--inkling2-mr-tc auto` (exact 2-pass TC multi-row verify: `+8–27%` at 32K–100K), `--suffix-drafter on`, `--history-drafts on`, `--scheduler kelly-stall`, and WP08 `--loop-detect on`.
- **Opt-in speed/VRAM levers (default OFF):**
  - `--inkling2-ulysses-wire bf16`: cuts Ulysses A2A wire by 47% for +7–12% faster prefill on TP=3/4/6/8.
  - `--inkling2-mxfp8-to-nvfp4`: load-time `4/6-MSE` transcode of MXFP8 layers L20–23 (`-1.78 GiB` VRAM, `+2.2–2.5%` decode).
  - `--inkling2-tail-skip <0.0..0.25>`: prunes weak top-8 tail experts ranks 6–8 (e.g. `0.08` gives `+5–8%` decode).
  - `--inkling2-wfd on`: zero-VRAM Pass-1 looping self-drafting (`+6.9%` math when running `--mtp off`).
- **Live telemetry (`/metrics`):**
  ```bash
  curl -s http://127.0.0.1:9000/metrics | grep -E "velo_fabric|inkling2_"
  ```
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 6. Credits & References

- **Base Model:** Thinking Machines Lab ([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)).
- **`DotH-DWarp-v1` Drafter & Model Card:** [`doth4580/Inkling-2-Mini-DotH-DWarp-v1`](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1).
- **DeepSpeed-Ulysses Sequence-Parallel Attention:** Sam Ade Jacobs et al. (2023), [arXiv:2309.14509](https://arxiv.org/abs/2309.14509).
- **Companion Guides:** [INKLING_2_SMALL_SETUP.md](INKLING_2_SMALL_SETUP.md), [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [VELO_FABRIC.md](../../VELO_FABRIC.md).
