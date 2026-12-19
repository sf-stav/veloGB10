# Kimi-K3.1-Pro (~2.8T `VeloQ1-1.86bpw` + `KDA` + `DSA` + `MoonViT-V2` + `DSpark-CHALICE-NVFP4`) — step-by-step setup

This guide walks through bringing up **[moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)** (`~2.8T` total / `104B` active params, `93` layers: `69` Kimi Delta Attention `KDA` + `24` Gated NoPE MLA with `DSA` Lightning Indexer, Block AttnRes `block_size=12`, Latent MoE `7168 → 3584 → 896` experts top-16 + `2` shared experts, SiTU-GLU, `163,840` vocab, and 27-block lazy-loaded GPU `MoonViT-V2` Vision encoder up to `65,536` patches) on **VeloEngine** (`gb10_inference`) across an **8-node GB10 cluster (`TP=8`)** using the **`VeloQ1-1.86bpw`** pack and **`DSpark-CHALICE-NVFP4`** speculative drafter.

> **Production Post-Parity Serving (`180/180` PDL `sm_121a` kernels, `0` `.local` spills, `68/68` GPU parity tests, `0` `compute-sanitizer` memcheck errors):**
> - **`VeloQ1` Pack ([`doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw`](https://huggingface.co/doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw)) + [`doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4`](https://huggingface.co/doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4):** Hybrid `1.86 bpw` variable-rate `L=16` trellis MoE (`RTAQ + CMPQ + JointQ Asym-TFQ5`) + `CHALICE-NVFP4` dense core + Gold `BF16` spine (`bf12` in RAM). Stages to **`82.03 GiB/rank` at `TP=8`** with **`256K` context + `64K` max output + `c=8` concurrent batching**.
> - **Wave 8 High-Throughput Engine (`8×` GB10 `TP=8`, Dual-Rail 200GbE RoCEv2):** `2 × 4096` dual-stream compute/RDMA ping-pong prefill + pipelined `Q8_128` Direct RS+AG + `110 TOPS` Blackwell INT8 TC DSA Indexer delivers **`733–782 tok/s`** cold prefill (`4K–8K`), **`728.9 tok/s` at `32K`**, and **`647.0 tok/s` at `64K` (`98.6 s` TTFT)** — while 100% lossless sampled (`T > 0`, exact Leviathan rejection sampling) `DSpark + suffix_draft + history_drafts` hits **`32.2–45.6 tok/s`** solo `T=1.0`, **`58.7 tok/s`** `c=4`, and **`80.3 tok/s` (`75.0 tok/s` at `T=1.0`)** at `c=8`.
> - **End-to-End GPU `MoonViT-V2` Vision:** Lazy Rank-0 BF16 load (`0.42 s`, `~0.84 GiB`), Blackwell Tensor-Core FlashAttention-2 (`601 ms` for 1080p HD / `10,764` patches, `32 ms` for `512×512`, `0 ms` on cached multi-turn), Zero-TCP RDMA visual splice, and strict VL `PrefixCache` image-digest isolation.
> - **KV Cache & Fail-Fast Reliability:** Supports `--kv-cache nvfp4-mla` (recommended for `256K` × `c=8` headroom), lossless `--kv-cache bf12` (`-24.8%` KV DRAM, 0-ULP), or `--kv-cache bf16`; multi-turn `KDA + DSA + DSpark` `PrefixCache`; XTML `<think>`/`<|open|>call` & `GaaD` `json_schema` FSM (`38.4 tok/s` at `T=1.0`); and fail-fast RDMA abort checks across all 4 transport contexts.

### VeloQ1 Checkpoint & Drafter

| Role | Hugging Face Repository | Format | Total Size | Per-Node @ `TP=8` | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Target (`TP=8`)** | **[`doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw`](https://huggingface.co/doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw)** | **`VeloQ1`** (`RTAQ-1.86` `TFP5 v5` MoE + `CHALICE-NVFP4` dense + Gold `BF16` spine & Vision) | **`665.4 GiB`** | **`82.03 GiB`** (`16–25 GiB` free @ `256K` ctx!) | `<\|close\|>think` protected, precomputed `shard_hashes.json`, `17.8 s` warm boot |
| **Drafter (`TP=8`)** | **[`doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4`](https://huggingface.co/doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4)** | 5-layer TP-sharded `DSpark` (`CHALICE-NVFP4` + Gold `BF16` Markov/norms) | **`1.52 GiB`** | **`~0.4 GiB`** | Native Blackwell NVFP4 MMA, `< 3 s` load, lossless `T >= 0` |

> **The head plans and ships only each peer's rank shards (plus `DSpark`) into `~/.cache/gb10_tp` automatically — do not copy the 665 GiB checkpoint to peers.**
> **NVMe headroom check:** Ensure every peer box has **`>= 100 GiB`** free disk space for its `~82 GiB` cached rank shard before first `TP=8` boot (`O_DIRECT` warm restarts attach in `~18 s` without re-transferring).

---

## 1. The files you need

### Binary (every machine)

Copy the exact same static `gb10_inference` binary (with embedded `gpu_kimi31.ptx`) to the head and every peer node.

### Target pack & drafter (head machine only)

```bash
# 1. VeloQ1 1.86 bpw target pack (665.4 GiB; includes precomputed shard_hashes.json)
hf download doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw \
  --local-dir ./Kimi-K3.1-Pro-VeloQ1-1.86bpw

# 2. CHALICE-NVFP4 DSpark drafter (1.52 GiB; ships automatically to all peers!)
hf download doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4 \
  --local-dir ./Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4
```

---

## 2. Start the worker nodes (7 peers for TP=8)

On **each peer machine**, start one zero-config worker node:

```bash
./gb10_inference --node --port 29500
```

*(Note: if your 665 GiB model lives on a specific box — e.g. node `.16` — run that box as `--head` and point `--nodes` at the other 7 peers.)*

---

## 3. Bring up the server on the head

### 8-Box TP=8 — Production Launch (`VeloQ1-1.86bpw`, `256K` ctx / `64K` output, `c=8`, `nvfp4-mla`, `DSpark + suffix + history + GaaD + MoonViT-V2`)

```bash
./gb10_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Kimi-K3.1-Pro-VeloQ1-1.86bpw \
  --draft-dir ./Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4 \
  --tp 8 --head \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --max-seq-len 262144 --max-tokens 65536 --max-batch 8 \
  --kv-cache nvfp4-mla --prefix-cache on \
  --suffix-drafter on --history-drafts on \
  --json-schema-enforce on --dsv41-tp4-single-kib 2048 \
  --thermal-guard off
```

*(Replace `192.0.2.x` with your 7 peer node IPs. Swap `--kv-cache nvfp4-mla` to `--kv-cache bf12` if you want 100% 0-ULP lossless MLA KV cache. Omit `--draft-dir` to run zero-weight lossless `suffix_draft` + `history_drafts` alone.)*

### Quick Verification Requests (`T = 0.7`, Streaming SSE + Vision)

```bash
# 1. Text + Reasoning (streaming SSE + thinking_token_budget)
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

# 2. Multimodal Vision (OpenAI image_url — lazy-loads GPU MoonViT-V2 on first image in 0.42 s)
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Kimi-K3.1-Pro",
    "temperature": 0.7,
    "max_tokens": 256,
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "text", "text": "Describe every shape and any text in this image."}
      ]
    }]
  }'
```

---

## 4. Measured Live 8-Box TP=8 Performance (`VeloQ1-1.86bpw` + `DSpark-CHALICE-NVFP4`, `256K` ctx / `64K` out)

### 4.1 Prefill, Solo Decode & Concurrent Batching (`--max-batch 8`, `--kv-cache nvfp4-mla`)

| Workload (`8×` GB10 `TP=8`, Dual-Rail 200GbE RoCEv2) | Sampling | Measured Live (`VeloQ1-1.86bpw`) | Notes / Verification |
| :--- | :--- | :---: | :--- |
| **Cold Prefill `4K` (`T=1.0`)** | `T=1.0` | **`732.9 tok/s`** (**`756.6`** raw) | `2×4096` ping-pong + pipelined `Q8_128` RS+AG (`6a_moe_ar2` 99.6% hidden) |
| **Cold Prefill `8K` (`T=1.0`)** | `T=1.0` | **`773.3 tok/s`** (**`781.5`** raw) | Full `2 × 4096` dual-stream compute/RDMA overlap |
| **Cold Prefill `32K` (`T=1.0`)** | `T=1.0` | **`728.9 tok/s`** (`44.28 s`) | `110 TOPS` Blackwell INT8 TC DSA Indexer, exact needle recall |
| **Cold Prefill `64K` (`T=1.0`)** | `T=1.0` | **`647.0 tok/s`** (**`98.64 s`**) | Sub-100s 64K TTFT, exact needle recall |
| **Solo `c=1` Warm Code Edit (`T=1.0`)** | `T=1.0 / 0.95` | **`45.6 tok/s`** | Lossless `DSpark` + `suffix_draft` + `history_drafts` + `CopySpan` |
| **Solo `c=1` Cold Code (`T=1.0` / `T=0.0`)** | `T=1.0` / `T=0.0` | **`32.2` / `34.1 tok/s`** | Lossless Leviathan rejection sampling (`dspark_accept_rate ≈ 70.2%`) |
| **Solo `c=1` Code Refactor w/ Thinking (`T=0.7`)** | `T=0.7 / 0.95` | **`28.0 tok/s`** (`512` tok) | Clean `<\|close\|>think` termination, zero loops |
| **Solo `c=1` Enforced JSON Schema (`GaaD`, `T=1.0`)** | `T=1.0 / 0.95` | **`38.4 tok/s`** | `100%` schema-valid, lossless `T > 0` (`4×` over unspeculated) |
| **Solo `c=1` `49K` Multi-Turn Restore (`T=0.7`)** | `T=0.7` | **`34.57 tok/s`** (`TTFT 0.57 s`) | `pfx_hit=49,125`, `3/3` needle recall, `0` aborts |
| **Solo `c=1` `64K` Long-Ctx Decode (`T=1.0`)** | `T=1.0` | **`22.1 tok/s`** | `64K` KV + DSpark lossless `T=1.0` |
| **Concurrent `c=4` (`T=0.0` / `T=1.0` think)** | `T=0.0` / `T=1.0` | **`58.7`** (`70.3` sum) / **`46.6 tok/s`** | Full OpenAI sampling + GPU penalties |
| **Concurrent `c=8` Balanced (`T=0.0`)** | `T=0.0` | **`80.3 tok/s`** agg (**`85.3`** sum) | `9.9–11.7 tok/s` per lane, `cap=16` single `BM=16` MMA tile |
| **Concurrent `c=8` Balanced (`T=1.0`)** | `T=1.0` | **`75.0 tok/s`** agg (**`79.0`** sum) | `8.7–10.7 tok/s` per lane, lossless sampled `c=8` |
| **Free UMA RAM per Node (`TP=8`, `256K`, `c=8`)** | — | **`16–19 GiB` free** (`~15–17 GiB` w/ Vision) | `82.03 GiB/rank` weights (`2 MiB` pinned GPU VMM) + `17.8 s` warm boot |

### 4.2 End-to-End GPU `MoonViT-V2` Vision (`8×` GB10 `TP=8`)

| Vision Test (`MoonViT-V2` TC FlashAttn-2 + Zero-TCP RDMA Splice) | Resolution → Visual Tokens | Encode Time | Sampling | TTFT | Decode |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Multi-Turn Same Image (`PrefixCache` hit)** | `640×480` (`414` visual tok) | **`0 ms`** *(skipped)* | `T=0.7` | **`0.52 s`** | **`40.58 tok/s`** |
| **Transparent RGBA Compositing** | `512×512` (`361` visual tok) | **`31.9 ms`** | `T=0.7` | `1.03 s` | `33.25 tok/s` |
| **VL PrefixCache Isolation (`RED` vs `BLUE`)** | `280×280` (`100` visual tok) | **`11.7–13.3 ms`** | `T=0.0` | `0.64 s` | `40.45–42.84 tok/s` |
| **High-Res 1080p HD (`10,764` patches!)** | `1920×1080` (`2,691` visual tok) | **`601.0 ms`** | `T=0.7` | `4.71 s` | `26.08 tok/s` |

- **Verified Gates:** `gpu_kimi31.ptx` = **`180/180` PDL kernels, `0` B stack, `0` `.local` spills**; **`68/68` `kimi31::` CPU+GPU parity tests PASS** (incl. `TFP5 v5` `rx2=3..8`, `CHALICE-NVFP4`, `bf12`, INT8 TC DSA Indexer, `MoonViT-V2` `tc128` + `generic`, Leviathan statistical parity); **`compute-sanitizer --tool memcheck` = `0` errors**; live `TP=8` greedy `T=0` (`4/4` bit-exact across short, math, code, and `8K` ping-pong).

---

## 5. Key Flags & Operational Notes

- **`--kv-cache nvfp4-mla|bf12|bf16`:**
  - `nvfp4-mla` (recommended for `256K` × `c=8`): native Blackwell NVFP4-quantized NoPE MLA KV cache for maximum long-context & concurrency UMA headroom.
  - `bf12` (default lossless): `0-ULP` bit-exact 12-bit packed NoPE MLA KV (`866 B/tok/layer` vs `1,152 B/tok/layer`, `-24.8%` KV DRAM).
  - `bf16`: raw uncompressed BF16 MLA KV.
- **`--kimi-bf16-pack auto|bf12|bf16` & `--kimi-head-dtype auto|bf12|bf16`** *(default `auto`)*: Lossless `0-ULP` `bf12` packing (`-25%` DRAM) on eligible Gold `BF16` linear projections and `lm_head` at load time.
- **`--kimi-prefill-wire q8|bf16`** *(default `q8`)* & **`--kimi-prefill-pingpong on|off`** *(default `on`)*: Controls pipelined `Q8_128` Direct RS+AG and `2 × 4096` dual-stream compute/RDMA overlap during wide prefill (`--kimi-pingpong-comm-blocks 12` default).
- **`--kimi-c8-total-m-cap <N>`** *(default `16`)*: Caps total verify tokens across active batched decode lanes (`8..=MAX_VERIFY`); `16` keeps `c=1..8` inside a single `BM=16` MMA tile for peak `c=8` throughput.
- **`--draft-dir <DIR>` & `--dspark-depth <N>`:** Enables TP-sharded `Kimi-DSpark-CHALICE-NVFP4` (auto-shipped to peers). Leave `--dspark-depth` unset for adaptive confidence-head depth.
- **`--suffix-drafter on|off` (default `on`) & `--history-drafts on|off` (default `on`):** Zero-weight Grace-CPU lossless suffix automaton + cross-request `CopyRecord` history ring (up to 15 tokens/round, automatically prioritized on verbatim/history matches).
- **`--prefix-cache on|off` (default `on` for Kimi-K3.1):** Caches KDA recurrent+conv state, DSA KV prefix, W4 `idx_page_bounds`, and DSpark SWA ring across turns with VL image-digest isolation, UMA live-pressure eviction, and TP lockstep sync.
- **Multimodal Vision (`MoonViT-V2`):** Send standard OpenAI `image_url` content parts (`data:` base64 or URL) — the 27-block BF16 `MoonViT-V2` tower loads lazily on Rank 0 on first image request (`0.42 s`, `~0.84 GiB`, zero RAM overhead on text-only workloads).
- **OpenAI API surface & Health:** Full `/v1/chat/completions`, `/v1/completions`, `/v1/models` (`"vision": true`), `/v1/tokenize`, `/v1/detokenize`, `/health` (live non-blocking TCP + fail-fast RDMA abort check across all 7 workers, immediately returning `503` if any link/worker faults), `/metrics` (`velogb10_kimi31_*`), `thinking_token_budget`, `tools`, and `--json-schema-enforce on`.

---

## 6. Credits & References

- **Base Model:** Moonshot AI — [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro).
- **VeloQ1 Pack:** [`doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw`](https://huggingface.co/doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw).
- **CHALICE-NVFP4 DSpark Drafter:** [`doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4`](https://huggingface.co/doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4) (quantization of [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)).
- **Companion Guides:** [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [INKLING_2_SMALL_SETUP.md](INKLING_2_SMALL_SETUP.md), [QWEN4_35B_SETUP.md](QWEN4_35B_SETUP.md), [FLINT_V11_SETUP.md](FLINT_V11_SETUP.md), [MINICPM5_SETUP.md](MINICPM5_SETUP.md), [ERGO_SETUP.md](ERGO_SETUP.md).
