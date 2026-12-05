# Kimi-K3.1-Pro (~2.8T EXL3 `MCG`/`MUL1` + `KDA` + `DSA BF12` + `DSpark` & `suffix_draft`) — step-by-step setup

This guide walks through bringing up **[moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)** (`~2.8T` total params, `93` layers: `69` Kimi Delta Attention `KDA` + `24` Gated NoPE MLA with `DSA` Lightning Indexer, Block AttnRes `block_size=12`, Latent MoE `7168 → 3584 → 896` experts top-16 + `2` shared experts, SiTU-GLU, `163,840` vocab, and 27-block lazy-loaded `MoonViT` Vision encoder up to `65,536` patches) on **veloGB10** (`gb10_inference`) across an **8-node GB10 cluster (`TP=8`, plus `TP=4` on `1.0bpw`)**.

> **First-Class Post-Parity Serving (`23/23` `family_caps`, `75/75` PDL SM121a kernels, `0` `.local` spills):**
> - **100% Lossless Sampled (`T > 0`) Hybrid Speculation (`spec=dspark+suffix`):** Combines CUDA-graphed **`Kimi-K3.1-Pro-DSpark`** (`EXL3-K6` or `BF16`, exact Leviathan rejection sampling across `temperature`, `top_p`, `min_p`, `top_k`, and full OpenAI penalties) with zero-weight Grace-CPU **`--suffix-drafter on` + `--history-drafts on` + `CopySpan`** (up to `15` tokens/round), reaching **`36.5 tok/s`** cold edit (`T=0.6`), **`35.9 tok/s`** cold math (`T=0.7`), **`24.5 tok/s`** cold code+think (`T=1.0`), **`63.8 tok/s`** warm hybrid `suffix_draft`, and **`101.5 tok/s`** chunked prefill on 8× GB10 at **`131K` context**!
> - **Lossless `BF12` Compressed NoPE MLA KV Cache (default ON, `-24.8%` KV DRAM)** + **Multi-Turn `KDA + DSA + DSpark` `PrefixCache`** (cost-weighted eviction, VL image isolation, UMA live-pressure eviction, TP lockstep) + **XTML `<think>`/`<|open|>call` & `json_schema` FSM** + **27-block lazy `MoonViT` Vision**.

### Supported Checkpoints & Drafters

| Role | Hugging Face Repository | Format & View | Total Size | Per-Node @ `TP=8` | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Target (Recommended, TP=8)** | **[`wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC`](https://huggingface.co/wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC)** | EXL3 `MCG` (`K2` experts + `K6` dense core, `--kimi-core-view k6-compact`) | **`681.4 GiB`** | **`~85.2 GiB`** (`20–25 GiB` free @ `131K` ctx!) | Also supports `--kimi-core-view k8-compact` (`693.9 GiB`) & `original` BF16 core (`743.9 GiB`) |
| **Target (Compact, TP=4 / TP=8)** | **[`bullix/kimi-k3.1-pro-exl3-1.0bpw`](https://huggingface.co/bullix/kimi-k3.1-pro-exl3-1.0bpw)** | EXL3 `MUL1` (`1.0 bpw`) | `359.8 GiB` | `~45 GiB` (`~90 GiB` @ TP=4) | Fits 4× or 8× GB10 |
| **Base Reference** | **[`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)** | Upstream reference / MXFP4 variants | — | — | Native MXFP4 fallback supported |
| **Drafter (Recommended)** | **[`darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6`](https://huggingface.co/darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6)** | 5-layer TP-sharded `DSpark` (`EXL3-K6`, `0.8–3.2 s` load) | — | **`~0.8 GiB`** | Fastest `T > 0` & `T = 0` speculation (`avg 3.7–7.3 tok/step`) |
| **Drafter (BF16 Alt.)** | **[`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)** | 5-layer TP-sharded `DSpark` (`BF16`) | `4.96 GB` | `~0.8 GiB` | Lossless BF16 drafter; auto-shipped via cluster blob cache |

> **The head plans and ships only each peer's rank shards (plus `DSpark`) into `~/.cache/gb10_tp` automatically — do not copy the 681 GiB checkpoint to peers.**
> **NVMe headroom check:** Ensure every peer box has **`>= 100 GiB`** free disk space for its `~85–90 GiB` cached rank shard before first TP=8 boot (warm restarts attach in seconds without re-transferring).

---

## 1. The files you need

### Binary (every machine)

Copy the exact same static `gb10_inference` binary (with embedded `gpu_kimi31.ptx`) to the head and every peer node.

### Target pack & drafter (head machine only)

```bash
# 1. Recommended TP=8 target pack (~681.4 GiB for k6-compact view)
hf download wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC \
  --local-dir ./Kimi-K3.1-Pro-EXL3-K2-MC

# 2. Recommended fast EXL3-K6 DSpark drafter (ships automatically to all peers!)
hf download darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6 \
  --local-dir ./Kimi-K3.1-Pro-DSpark-EXL3-K6

# (Optional BF16 DSpark alternative: hf download Inferact/Kimi-K3.1-Pro-DSpark --local-dir ./Kimi-K3.1-Pro-DSpark)
# (Optional TP=4 1.0bpw compact target: hf download bullix/kimi-k3.1-pro-exl3-1.0bpw --local-dir ./kimi-k3.1-pro-exl3-1.0bpw)
```

---

## 2. Start the worker nodes (7 peers for TP=8; 3 peers for TP=4)

On **each peer machine**, start one zero-config worker node:

```bash
./gb10_inference --node --port 29500
```

*(Note: if your 681 GiB model lives on a specific box — e.g. node `.18` — you can run that box as `--head` and point `--nodes` at the other 7 peers!)*

---

## 3. Bring up the server on the head

### 8-Box TP=8 — Recommended Production Launch (`131K` ctx, `BF12` KV default, `DSpark-EXL3-K6` + `suffix_draft` + `history_drafts` + `PrefixCache`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Kimi-K3.1-Pro-EXL3-K2-MC \
  --kimi-core-view k6-compact \
  --draft-dir ./Kimi-K3.1-Pro-DSpark-EXL3-K6 \
  --tp 8 --head \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --max-seq-len 131072 --kv-cache bf12 \
  --prefix-cache on --suffix-drafter on --history-drafts on \
  --thermal-guard off
```

*(Replace `192.0.2.x` with your 7 peer node IPs. Omit `--draft-dir` to run zero-weight lossless `suffix_draft` + `history_drafts` alone. Add `--json-schema-enforce on` for XTML `<think>`-aware structured JSON output.)*

### 4-Box TP=4 — Compact `1.0bpw` (`bullix/kimi-k3.1-pro-exl3-1.0bpw`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./kimi-k3.1-pro-exl3-1.0bpw \
  --draft-dir ./Kimi-K3.1-Pro-DSpark-EXL3-K6 \
  --tp 4 --head \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --max-seq-len 65536 --kv-cache bf12 \
  --prefix-cache on --suffix-drafter on --history-drafts on \
  --thermal-guard off
```

### Quick Verification Request (`T = 0.7`, streaming SSE + `thinking_token_budget`)

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Kimi-K3.1-Pro",
    "temperature": 0.7,
    "top_p": 0.95,
    "thinking_token_budget": 128,
    "max_tokens": 512,
    "stream": true,
    "messages": [{"role": "user", "content": "Write a concise Python binary search and prove its O(log n) bound."}]
  }'
```

---

## 4. Measured Live 8-Box TP=8 Performance (`wrldsuksgo2mars` `k6-compact` + `DSpark-EXL3-K6` + `suffix_draft`, `ctx = 131,072`)

| Workload (8× GB10 TP=8, Dual-Rail 200GbE RoCEv2) | Plain `M=1` Baseline | Pre-Wave 1 (`DSpark`) | Wave 1 Live | **Wave 2A Live (`131K` ctx)** | Total Gain vs. Plain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Edit (`T=0.6, top_p=0.95, rep=1.05`)** | `9.5 tok/s` | `28.57 tok/s` | `34.38 tok/s` | **`36.45 tok/s`** (`avg 7.08`, `176 ms/r`) | **`3.84×`** |
| **Cold Math (`T=0.7, top_p=0.95`, pure DSpark)** | `9.5 tok/s` | `25.96 tok/s` | `31.72 tok/s` | **`35.94 tok/s`** (`avg 6.42`, `174 ms/r`) | **`3.78×`** |
| **Cold Code + Thinking (`T=1.0, top_p=0.95`)** | `9.5 tok/s` | `17.97 tok/s` | `22.20 tok/s` | **`24.53 tok/s`** (`avg 4.02`, `163 ms/r`) | **`2.58×`** |
| **Cold Greedy Math (`T=0.0`)** | `9.5 tok/s` | `29.24 tok/s` | `30.43 tok/s` | **`34.49 tok/s`** (`avg 6.06`) | **`3.63×`** |
| **Warm Hybrid `suffix_draft` (`M=16`, 100% acc)** | `9.5 tok/s` | `41.85 tok/s` | `60.10 tok/s` | **`63.77 tok/s`** (`224 ms/r`) | **`6.71×`** |
| **Long-Context (`pt=2,828`, Indexer ON + FlashMLA, `T=0.7`)** | — | — | — | **`17.34 tok/s`** (`avg 3.29`, only `+15 ms/r`) | — |
| **Prefill (`64–2,828` tokens, `M=64` chunked)** | `~35 tok/s` | `53.0 tok/s` | `84.6–94.3 tok/s` | **`89.8–101.5 tok/s`** | **`2.90×`** |
| **Free UMA RAM per Node (`TP=8`)** | — | `19–20 GiB` | `23–25 GiB` | **`23–25 GiB`** *(+`BF12` KV `-24.8%`)* | — |

- **Verified Gates:** `gpu_kimi31.ptx` = **`75/75` PDL kernels, `0` B stack, `0` `.local` spills**; **`38/38` `kimi31::` CPU+GPU parity tests PASS** (incl. EXL3/MCG, KDA rank-1 rollback, DSA MH-split, AttnRes, XTML parser, Leviathan 100K-draw statistical parity, MoonViT); **`23/23` `family_caps`** (`MAX_PLANNED = 0`); live TP=8 greedy `T=0` (`c1 == c2 == c3`) & seeded sampled (`seed=42`) **100% bit-exact**; live tool calling (`finish=tool_calls`), `thinking_token_budget`, and zero-holdback SSE streaming verified on 8× GB10.

---

## 5. Key Flags & Operational Notes

- **`--kimi-core-view k6-compact|k8-compact|original`:** Selects the dense core quantization view inside multi-view `Kimi-K3.1-Pro-EXL3-K2-MC` packs (`k6-compact` = `681.4 GiB` recommended for 8× 128 GiB GB10).
- **`--kv-cache bf12|bf16`** *(default `bf12`)*: Lossless `BF12` compressed NoPE MLA KV cache (`866 B/tok/layer` vs `1,152 B/tok/layer`, `-24.8%` KV DRAM, 15 octaves bit-exact; pass `--kv-cache bf16` for raw BF16).
- **`--draft-dir <DIR>` & `--dspark-depth <N>`:** Enables TP-sharded `Kimi-DSpark` (`EXL3-K6` or `BF16`, auto-shipped to peers). Leave `--dspark-depth` unset for adaptive confidence-head bucketed depth `{2, 4, 7}`.
- **`--suffix-drafter on|off` (default `on`) & `--history-drafts on|off` (default `on`):** Zero-weight Grace-CPU lossless suffix automaton + cross-request `CopyRecord` history ring (up to 15 tokens/round, automatically prioritized whenever a verbatim/history match reaches `>= 6` tokens).
- **`--prefix-cache on|off` (default `on` for Kimi-K3.1):** Caches KDA recurrent+conv state, DSA (`BF12`/`BF16`) KV prefix, and DSpark SWA ring across turns with VL splice isolation, UMA live-pressure eviction, and TP lockstep sync.
- **Multimodal Vision (`MoonViT`):** Send standard OpenAI `image_url` content parts — the 27-block BF16 `MoonViT` vision tower loads lazily on first image request (zero RAM overhead on text-only workloads).
- **OpenAI API surface:** Full `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/tokenize`, `/v1/detokenize`, `/health` (live non-blocking TCP check across all 7 workers, returns `503` if any dies), `/metrics` (`velogb10_kimi31_*`, inspectable via `scripts/owner_check.py`), `thinking_token_budget`, `tools`, and `--json-schema-enforce on`.

---

## 6. Credits & References

- **Base Model:** Moonshot AI — [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro).
- **EXL3 Packs:** [`wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC`](https://huggingface.co/wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC) (`MCG` codebook) and [`bullix/kimi-k3.1-pro-exl3-1.0bpw`](https://huggingface.co/bullix/kimi-k3.1-pro-exl3-1.0bpw) (`MUL1` codebook).
- **DSpark Drafters:** [`darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6`](https://huggingface.co/darkmaniac7/Kimi-K3.1-Pro-DSpark-EXL3-K6) and [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark).
- **Companion Guides:** [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [QWEN4_35B_SETUP.md](QWEN4_35B_SETUP.md), [FLINT_V11_SETUP.md](FLINT_V11_SETUP.md), [MINICPM5_SETUP.md](MINICPM5_SETUP.md), [ERGO_SETUP.md](ERGO_SETUP.md).
