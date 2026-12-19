# Qwen 3.8 Flash-Next EXL3 — step-by-step setup

This guide walks through bringing up **Qwen3.8-Flash-Next** (and compatible uncensored fine-tunes) from an **EXL3 trellis pack** on **VeloEngine**, across **TP=1, TP=2, TP=4, TP=6, and TP=8**.

*(Looking for NVIDIA's ModelOpt FP4-Local pack instead? See [QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md](QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md).)*

- **Recommended EXL3 packs (all public on Hugging Face, identical launch commands):**
  - **[doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP)** *(recommended)* — `86.2 GB` (`80.3 GiB`). 3.05 bpw EXL3 pack with our tuned **DotH-MTP** speculative drafter weights bundled for higher acceptance; fastest speed/size balance.
  - **[doth4580/Qwen3.8-Flash-Next-EXL3-4.05bpw-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-4.05bpw-DotH-MTP)** — `108.5 GB` (`101.0 GiB`). Higher-fidelity 4.05 bpw (`4.05bpw_h6_ng6`: 4-bit experts, 6-bit dense/head/n-gram table) + DotH-MTP.
  - **Other bitrates & MTP flavors:** Full bitrate sweep from `1.66bpw` through `6.05bpw` (`1.66`, `2.05`, `2.18`, `2.68`, `3.05`, `3.18`, `3.68`, `4.05`, `4.18`, `5.05`, `6.05`) in base, `-DotH-MTP`, and `-HermiHg-MTP` variants under [`huggingface.co/doth4580`](https://huggingface.co/doth4580) (for example, [`doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw`](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw), [`doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-HermiHg-MTP`](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-HermiHg-MTP)).
  - **Uncensored community drop-in:** **[doth4580/Lygodactylus-FlashNext-Uncensored-3bpw-DotH-MTP](https://huggingface.co/doth4580/Lygodactylus-FlashNext-Uncensored-3bpw-DotH-MTP)** (`72.5 GB`) and the `4bpw` / `HermiHg-MTP` siblings work identically.
- **Architecture:** 48 layers (36 Gated DeltaNet `GDN` + 12 sparse QSA full attention), hidden `2560`, `24` Q heads / `2` KV heads (`head_dim 256`), `16` GDN K-heads / `48` GDN V-heads, `512` routed experts top-10 (`moe_inter 640`), vocab `248,320`, 32.6 GB n-gram PLE table (at 3.05 bpw), bundled MTP drafter, 27-layer BF16 vision tower (`vision_tower_bf16.safetensors`).
- **Supported topologies:** **TP=1, TP=2, TP=4, TP=6, and TP=8**. *(Note: **TP=3** is not supported by Qwen3.8-Flash-Next's 2-KV-head `kv_span` sharding.)*
- **Full context:** trained up to **262,144 tokens (256K)** (`--max-seq-len 262144`).

> **The head ships only the shards each node needs — you do not copy the 86 GB pack to the node machines.**
> The head plans every rank's shard and ships it through the TP blob cache (`~/.cache/gb10_tp`), so a node receives only its rank's share (roughly `57.5 GiB` at TP=2 and `46.8 GiB` at TP=4). Warm restarts transfer nothing.

> **Fast `io_uring` shard loading:** Parallel `io_uring` read-ahead cuts EXL3 weight load time by **2.46× on TP=1** (full boot `~147 s`, weights `116 s`) and **1.74× on TP=4** (`~230 s` boot).

> **Images are supported; video is not yet.** Image parts work across all topologies (`--image-max-edge`, default `1024`, aspect preserved, works past the 2,051-token dense window via QSA). Video and audio parts return `400`.

---

## 1. The files you need

### Binary (every machine)

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels embedded inside — no separate `src/ptx/` folder is required. Copy the exact same binary to the head and every peer node. Head and nodes **must** run the same build.

### The EXL3 pack (head only)

Download **one** pack onto the **head** machine using the Hugging Face CLI (`pip install -U huggingface_hub`):

```bash
# Recommended: 3.05 bpw + DotH-MTP (~86.2 GB)
hf download doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP \
  --local-dir ./Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP

# Alternative: higher-fidelity 4.05 bpw + DotH-MTP (~108.5 GB)
# hf download doth4580/Qwen3.8-Flash-Next-EXL3-4.05bpw-DotH-MTP \
#   --local-dir ./Qwen3.8-Flash-Next-EXL3-4.05bpw-DotH-MTP
```

Expected directory layout (`3.05bpw-DotH-MTP`):

```text
Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP/
├── config.json, config.json.native, quantization_config.json
├── model.safetensors.index.json
├── model-00001-of-00007.safetensors ... model-00007-of-00007.safetensors
├── ngram_embedding.safetensors             (32.6 GB at 3.05 bpw; 39.0 GB at 4.05 bpw)
├── mtp_hyper_connection_mixer_patch.safetensors
├── vision_tower_bf16.safetensors           (BF16 vision tower; required for images on 4.05)
├── chat_template.jinja, generation_config.json
└── tokenizer.json, tokenizer_config.json, vocab.json, merges.txt
```

There is no separate drafter to download: **MTP speculative decoding is built into the pack** and enabled automatically (`--mtp auto`).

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
  --model-dir ./Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP \
  --max-batch 4 --max-seq-len 131072 --max-tokens 65536 \
  --prefix-cache on --thermal-guard off
```

*(For full `262144` context on TP=1, set `--max-batch 1` or `--ple-ram ssd` so the 32.6 GB n-gram table streams from NVMe.)*

### TP=2 (1 node + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 2 \
  --nodes 192.0.2.12:29500 \
  --thermal-guard off
```

### TP=4 (3 nodes + head — sweet spot for peak decode & concurrency)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP \
  --max-batch 4 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 4 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --thermal-guard off
```

### TP=6 (5 nodes + head)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 6 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500 \
  --thermal-guard off
```

### TP=8 (7 nodes + head — fastest long-context prefill & highest concurrency headroom)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP \
  --max-batch 8 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```

### What you should see

```text
[head] all 3 node(s) synced.
[exl3-serve] <host>: loading EXL3 pack ./Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP (max_pos 262144, kv-cache q8)
[exl3-serve] M1 pack head loaded (MTP draft head for chain-verify serving)
[exl3-serve] vision ON: tower from vision_tower_bf16.safetensors (original bf16 tower): 27 blocks x 1152 wide -> 2560
[exl3-serve] MTP chain-verify ON (k=7, greedy + sampled lanes, dynamic draft stop at 0.4)
[exl3-serve] listening on 0.0.0.0:9000 (model id: Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP)
```

Verify with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Performance

Measured live on NVIDIA GB10 nodes over dual-rail 200GbE ConnectX-7 RoCEv2 (`doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP`, `ctx=65536`, `MTP` on, `--prefix-cache on`, `c=4` mixed workload, `24.3K` needle-in-a-haystack):

| Topology | Boot (`io_uring`) | Free RAM (Head) | Code Greedy (`T=0`) | Code Sampled (`T=0.85`) | Story (`T=0.85`) | Prefix Hit TTFT (`~3.8K` tok) | `c=4` Agg Sust / E2E | `24K` LongCtx PF / Decode |
| :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **TP=1** | **`147 s`** | `37.0 GiB` | `59.7 tok/s` | `60.0 tok/s` | `56.8 tok/s` | `2,687 → 145 ms` | `95.9 / 84.2 tok/s` | `1,779` / `124.3 tok/s` |
| **TP=2** | — | `37.1 GiB` | `102.4 tok/s` | `91.6 tok/s` | `86.7 tok/s` | `1,353 → 106 ms` | `154.5 / 135.7 tok/s` | `2,935` / `166.1 tok/s` |
| **TP=4** | **`230 s`** | `51.1 GiB` | **`127.7 tok/s`** | `113.5 tok/s` | **`105.3 tok/s`** | `1,069 → 107 ms` | **`191.3 / 145.7 tok/s`** | `3,704` / **`196.3 tok/s`** |
| **TP=6** | — | `56.4 GiB` | `115.2 tok/s` | **`124.6 tok/s`** | `94.8 tok/s` | `1,074 → 89 ms` | `184.5 / 142.5 tok/s` | `3,689` / `134.4 tok/s` |
| **TP=8** | — | `57.5 GiB` | `112.7 tok/s` | `104.8 tok/s` | `86.3 tok/s` | **`957 → 93 ms`** | `138.7 / 120.0 tok/s` | **`4,209`** / `113.4 tok/s` |

*At `c=8` (`--max-batch 8`, TP=8), EXL3 3.05 bpw sustains **`282.3 tok/s`** (`270.0 tok/s` e2e) and **`3,807 tok/s` prefill / `101.9 tok/s` decode** at 128K context. On high-acceptance pure ANSI C prompts (`VeloBenchmark`), TP=4 peaks above `220 tok/s`.*

*For **4.05 bpw**, decode runs roughly `0.86×` the 3.05 bpw rate at TP=1/TP=2 (`~120 tok/s` at TP=4) with higher quantization fidelity and a `39.0 GB` n-gram table.*

---

## 5. Topology Sharding & Operational Notes

### Sharding geometry

| Topology | Q / KV Heads (`24Q / 2KV`) | GDN K / V Heads (`16K / 48V`) | Notes |
| --- | --- | --- | --- |
| **TP=1** | `24` / `2` | `16` / `48` | Single 128 GB DGX Spark |
| **TP=2** | `[12, 12]` / `[1, 1]` | `[8, 8]` / `[24, 24]` | Exact KV split |
| **TP=4** | `[6 × 4]` / `[1* × 4]` | `[4 × 4]` / `[12 × 4]` | Best 1-user & `c=4` decode sweet spot |
| **TP=6** | `[4 × 6]` / `[1* × 6]` | `[3, 3, 3, 3, 2, 2]` / `[9, 9, 9, 9, 6, 6]` | High sampled decode & 6-node headroom |
| **TP=8** | `[3 × 8]` / `[1* × 8]` | `[2 × 8]` / `[6 × 8]` | Fastest long-context prefill & `c=8..16` |

### Key flags & notes

- **Memory & n-gram PLE table (`--ple-ram auto|ram|ssd`):** Default **`auto`** keeps the `32.6 GB` (3.05 bpw) / `39.0 GB` (4.05 bpw) n-gram table in RAM when `>= 16 GiB` headroom remains after weights and KV, and streams from SSD otherwise (`1–4%` decode difference, identical outputs).
- **Concurrency & lane packing:** Supports `--max-batch 1..=16`. Lane packing (`--lane-pack on`, default) pairs 2 concurrent speculative requests into one shared verify step; at 4+ concurrent lanes, `--spec-lanes-max auto` switches smoothly to batched multi-lane steps.
- **OpenAI API surface:** Full `/v1/chat/completions`, `/v1/completions` (including `echo: true`), `tools`, top-level `thinking` / `enable_thinking`, `stop` sequences, and Prometheus `/metrics`.
- **Prefix caching (`--prefix-cache on`):** Reusable turn-2 prefills drop `~3.8K` TTFT from `1–2.7 s` down to `86–145 ms`. Pass `--prefix-tail-ckpt 0` if you require bit-identical cold vs cached wording.
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 6. Credits & References

- **Base Model:** Qwen Team (Alibaba) — Qwen3.8-Flash-Next.
- **EXL3 Quantization & MTP Packs:** `turboderp` (ExLlamaV3 trellis quantization) and [`doth4580`](https://huggingface.co/doth4580) (`DotH-MTP` / `HermiHg-MTP` & `Lygodactylus` packs).
- **`io_uring` EXL3 Shard Streaming (PR #54):** `@jeffpeng3`.
- **Companion Guides:** [QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md](QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md), [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md).
