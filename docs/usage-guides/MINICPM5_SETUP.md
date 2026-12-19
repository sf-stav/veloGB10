# MiniCPM5-15B-A2.5B (`Asym-TFQ5-3.00bpw` & Raw `BF16` + `SealKV 512K` + `DotH-DWarp-v1`) — step-by-step setup

This guide walks through bringing up **[openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)** (`15B` total / `2.5B` active MoE, `28` layers: `L00` dense SwiGLU + `27` routed MoE layers with `160` experts top-16 + ungated shared expert, `32Q / 2KV` `hd=128` per-head sigmoid Gated Attention, `130,560` vocab) on **VeloEngine** (`gb10_inference`) across **all 6 single-cluster Velo-Fabric topologies (`TP=1, 2, 3, 4, 6, 8`) AND 8-box Elastic Pools (`DP2×TP4`, `DP4×TP2`, `DP8×TP1`)**.

> **Peak Speed & Long-Context Density on GB10 (`sm_121a`):**
> - **Fastest Single-Lane (`TP=8` `Dyn-EP` + `DotH-DWarp-v1`):** **`682.0 tok/s`** (`math T=0.7`, `AL=10.11`, `TTFT 25.6 ms`), **`621.1 tok/s`** (`math T=1.0`), **`472.9 tok/s`** (`think T=0.7`), **`368.7 tok/s`** (`code T=0.7`) — **`4.27×`** over `TP=8` AR!
> - **Fastest Single-Box (`TP=1`):** **`357.2 tok/s`** (`math T=1.0`, `4.6×` AR) and **`775.4 agg tok/s`** at `c=32`.
> - **Fastest 8-Box High-Concurrency (`--exec-mode elastic-pool`):** **`2,351.2 agg tok/s`** (`DP2×TP4`, `c=32 T=0.7`) and **`2,341.3 agg tok/s`** at **`94.2 tok/s/lane`** (`DP4×TP2`, `c=32 T=0.7`, `2,238.3` at `T=1.0`).
> - **512K Context via `SealKV K4V2` (default ON):** `128K` KV fits in **`0.76 GiB`** (`13.9 MiB/layer/rank` on TP=2 — 100% L2-resident!), and full **`512K`** context fits in **`3.05 GiB`** (`~35×` concurrent `128K` sessions on a single 128 GiB GB10). Verified `100%` exact Needle-in-a-Haystack recall at `8K`, `33K`, and `103K`.
> - **100% Lossless `T > 0` Speculation:** Exact Leviathan rejection sampling (and optional Pass-2 Dual-Branch Pivot-Tree), `70/70` PDL SM121a kernels, **`0` PTX `.local` spills**, and `compute-sanitizer --tool memcheck` **`0` errors**.

### Checkpoint & Drafter Options

| Repo / Pack | Format | Disk Size | `KL(T=1.0)` ↓ | Top-1 ↑ | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **[`doth4580/MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw`](https://huggingface.co/doth4580/MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw)** *(Recommended)* | `Asym-TFQ5` (`2.5/3.0/3.5 bpw`) MoE + exact `BF16`/`FP32` non-MoE trunk (`FP8` dense at load) | **`8.01 GB`** (`3.75×`) | **`0.05976`** *(canonical)* / `0.08048` *(FP8+SealKV)* | **`91.82%`** | `~0.83 GB` active/step; `0.993` `DWarp-v1` tap cosine; bundled hot-expert routing profile |
| **[`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)** *(Gold BF16)* | Raw `BF16` reference | `30.01 GB` | `0` | `100.00%` | Full reference parity |
| **[`doth4580/MiniCPM5-15B-A2.5B-DotH-DWarp-v1`](https://huggingface.co/doth4580/MiniCPM5-15B-A2.5B-DotH-DWarp-v1)** *(Recommended Drafter)* | Block-16 `DWarp-v1` (auto load-time `4/6-MSE NVFP4` layers & head) | — | **100% lossless** | — | Adaptive `B ∈ {8, 15}` (single `m16n8k16` GEMM tile), Carry-Over Edit, `conf_head` `tau=0.08`, optional Pass-2 Pivot-Tree |

> **The head ships only the shards each node needs (including `DotH-DWarp-v1` across both single-cluster TP and Elastic Pool sub-clusters).**

---

## 1. The files you need

```bash
# Target checkpoint (head only):
# Option A (Recommended — 8.01 GB Asym-TFQ5 3.00 bpw; 3.75x smaller, ~0.83 GB active/step)
hf download doth4580/MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw --local-dir ./MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw

# Option B (Official Gold BF16 — 30.01 GB)
# hf download openbmb/MiniCPM5-15B-A2.5B --local-dir ./MiniCPM5-15B-A2.5B

# Strongly recommended companion drafter (head only; ships automatically to all peers):
hf download doth4580/MiniCPM5-15B-A2.5B-DotH-DWarp-v1 --local-dir ./MiniCPM5-15B-A2.5B-DotH-DWarp-v1
```

---

## 2. Start the nodes (multi-node TP=2..8 or Elastic Pool only)

> **Single machine (TP=1) needs no node process.** Skip directly to §3.

On **each peer machine**:

```bash
./gb10_inference --node --port 29500
```

Replace `192.0.2.x` below with your own peer IPs.

---

## 3. Bring up the server on the head

### Single machine (TP=1) — Peak Single-Box (`357.2 tok/s` math `T=1.0`, `775.4` `c=32`, up to `512K` SealKV)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw \
  --draft-dir ./MiniCPM5-15B-A2.5B-DotH-DWarp-v1 \
  --minicpm5-dense-dtype fp8 --minicpm5-kv-dtype sealkv-k4v2 \
  --max-batch 32 --max-seq-len 131072 --max-tokens 16384 \
  --thermal-guard off
```

*(Pass `--max-seq-len 524288` for full `512K` context — just `3.05 GiB` per slot under default `sealkv-k4v2`!)*

### TP=8 — Fastest Single-Lane Showcase (`682.0 tok/s` math `T=0.7`, `621.1` math `T=1.0`, `472.9` think, `1,365.5` `c=32`)

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw \
  --draft-dir ./MiniCPM5-15B-A2.5B-DotH-DWarp-v1 \
  --tp 8 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --minicpm5-dense-dtype fp8 --minicpm5-kv-dtype sealkv-k4v2 --minicpm5-moe-layout dyn-ep \
  --max-batch 32 --max-seq-len 131072 --max-tokens 32768 \
  --thermal-guard off
```

*(Works identically on `TP=2`, `TP=3`, `TP=4`, and `TP=6` by adjusting `--tp` and the peer list. `Dyn-EP` is default and eliminates expert straggler imbalance.)*

### 8-Box Elastic Pool (`DP4×TP2` — Best All-Around Multi-User Sweet Spot: **`2,341 tok/s` agg @ `94.2 tok/s/lane`** at `c=32`!)

```bash
# DP4 x TP2 (4 independent TP=2 sub-clusters behind prefix-affinity streaming router)
./gb10_inference --server --port 9000 \
  --exec-mode elastic-pool --pool-tp 2 \
  --model-dir ./MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw \
  --draft-dir ./MiniCPM5-15B-A2.5B-DotH-DWarp-v1 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --minicpm5-dense-dtype fp8 --minicpm5-kv-dtype sealkv-k4v2 --minicpm5-moe-layout dyn-ep \
  --max-batch 32 --max-seq-len 65536 --max-tokens 16384 \
  --thermal-guard off

# Swap --pool-tp 4 for DP2xTP4 (peak 2,351 tok/s agg c=32 + 522 tok/s c=1),
# or --pool-tp 1 for DP8xTP1 (1,795 tok/s math c=8 @ 261.5 tok/s/lane!)
```

---

## 4. Measured Live GB10 Benchmarks (`Asym-TFQ5-3.00bpw` + `DotH-DWarp-v1`, `FP8` + `SealKV K4V2`)

### A. Single-Lane (`c = 1`) Scaling Across ALL 6 Topologies (`T = 1.0`, `T = 0.7`, `T = 0.0`)

| Topology | `T=1.0` `math` / `code` / `think` / `prose` | `T=0.7` `math` / `code` / `think` / `prose` | `T=0.0` `math` / `code` / `prose` | TTFT |
| :--- | :---: | :---: | :---: | :---: |
| **`TP = 1`** (1× GB10) | **`357.2`** / `148.6` / `179.5` / `82.2` | `294.9` / `195.5` / `185.5` / `88.6` | `285.2` / `167.3` / `96.0` | `43–47 ms` |
| **`TP = 2`** (2× GB10) | `417.9` / `217.4` / `265.6` / `140.3` | `395.6` / `226.0` / `267.1` / `118.1` | `400.8` / `195.8` / `118.4` | `31–47 ms` |
| **`TP = 3`** (3× GB10) | `484.6` / `300.6` / — / `129.9` | `480.8` / `176.1` / — / `140.7` | `509.4` / `277.9` / `151.9` | `29–32 ms` |
| **`TP = 4`** (4× GB10) | `511.4` / `318.4` / `313.2` / `146.5` | `522.5` / `313.6` / `382.6` / `166.9` | `557.5` / `351.5` / `161.5` | `25–33 ms` |
| **`TP = 6`** (6× GB10) | `543.5` / `307.5` / — / `156.8` | `544.2` / `326.7` / — / `159.9` | `603.9` / `304.8` / `180.2` | `25–30 ms` |
| **`TP = 8`** (8× GB10, auto) | **`595.4`** / **`358.8`** / **`392.5`** / **`166.1`** | **`682.0`** / `288.8` / **`472.9`** / **`170.6`** | **`612.3`** / `344.4` / `177.0` | **`20–36 ms`** |
| **`TP = 8`** (`B=15` / `B=8` pin) | **`621.1`** (`B=15`) / `348.8` (`B=8`) | `530.2` / **`368.7`** (`B=8`) | `602.6` / `361.5` / **`204.0`** (`B=8`) | `26–39 ms` |
| **`TP = 8` AR** *(no drafter)* | `158.2` / `158.6` / — / — | `157.7` / `159.2` / — / — | `157.7` / `158.1` / — | `24–25 ms` |

### B. Multi-Lane Concurrency (`c = 1` → `c = 32`, `T > 0`) — Single-Cluster vs. 8-Box Elastic Pool

| Topology | `c = 8` (`agg` / `lane`) | `c = 16` (`agg` / `lane`) | `c = 32` (`agg` / `lane`) |
| :--- | :---: | :---: | :---: |
| **`TP = 1`** (`T=0.7` mixed) | `380.4` (`81.6/ln`) | `557.0` (`52.2/ln`) | **`775.4`** (`30.7/ln`) |
| **`TP = 4`** (`T=0.7` mixed) | `594.4` (`123.7/ln`) | `893.7` (`84.8/ln`) | **`1,294.2`** (`51.1/ln`) |
| **`TP = 8`** (`T=0.7` mixed) | `631.3` (`131.2/ln`) | `926.7` (`89.2/ln`) | **`1,365.5`** (`53.0/ln`) |
| **8-Box `DP2 × TP4`** (`code T=0.7` / `T=1.0`) | — | `1,264.4` / **`1,468.4`** | **`2,351.2`** (`82.6/ln`) / **`2,132.1`** (`79.6/ln`) |
| **8-Box `DP4 × TP2`** (`code T=0.7` / `T=1.0`) | — | `1,276.9` / `1,398.4` | **`2,341.3`** (**`94.2/ln`**) / **`2,238.3`** (**`91.9/ln`**) |
| **8-Box `DP8 × TP1`** (`code T=1.0` / `math T=1.0`) | `873.1` / **`1,794.8`** (**`261.5/ln`**) | `1,326.1` / `1,228.2` | **`2,211.9`** (`80.5/ln`) / `1,468.9` (`90.1/ln`) |

- **Verified Correctness & Safety:** Synthetic CPU vs GPU parity = `cos 1.000000` (`max_diff 0.0000` on `RawBf16` & `Asym-TFQ5 BF12`); `compute-sanitizer --tool memcheck` (`FP8 + SealKV K4V2 + DWarp-v1`, `T=0.0` & `T=1.0`, CUDA graphs) = **`0` errors**; `gpu_minicpm5.ptx` = **`70/70` PDL, `0` `.local` spills**; `SealKV K4V2` Needle-in-a-Haystack at **`8K`, `33K` (`2,093 tok/s` prefill on TP=8), and `103K`** = **PASS**; XML `<|tool_call_start|>` tool calling = **PASS on 10/10 topologies**.

---

## 5. Key `--minicpm5-*` Flags

- **`--minicpm5-dense-dtype fp8|bf16|bf12`** *(default `fp8`)*: Blackwell hardware E4M3 dense projections (`bf16` exact reference; `bf12` lossless `-25%`).
- **`--minicpm5-head-dtype bf16|bf12`** *(default `bf16`)*: Target `lm_head` format.
- **`--minicpm5-kv-dtype sealkv-k4v2|sealkv|sealkv-k2v2|bf16`** *(default `sealkv-k4v2`)*: RHT-128 + `L=10` trellis KV cache across all 28 layers (`sealkv-k4v2` `3.69 bpw` unlocks `512K` & `c=32`; `sealkv-k2v2` `2.69 bpw`; `bf16` exact).
- **`--minicpm5-moe-layout dyn-ep|static-ep|ep|inner-tp`** *(default `dyn-ep`)*: Multi-node MoE layout (`dyn-ep` deterministic LPT with zero expert straggler).
- **`--draft-dir` / `--minicpm5-draft <DIR>`:** Path to `MiniCPM5-15B-A2.5B-DotH-DWarp-v1`. Tuning knobs: `--minicpm5-draft-dtype nvfp4|bf12|bf16` (default `nvfp4`), `--minicpm5-draft-head nvfp4|bf12|bf16` (default `nvfp4`, 100% lossless under target Leviathan verify), `--minicpm5-draft-block 0|1..16` (default `0` = adaptive `B ∈ {8, 15}`), `--minicpm5-draft-tau <f32>` (default `0.08`), `--minicpm5-draft-edit on|off` (default `on`), `--minicpm5-draft-tree off|on` (default `off`, Pass-2 Dual-Branch Pivot-Tree with `--minicpm5-pivot-tau 0.45`), `--minicpm5-top-s 16..64` (default `64`).
- **`--minicpm5-cp-kv-min <int>`** *(default `65536`)*: Minimum KV length for Subgroup CP-KV sequence parallelism on TP=4/8 (`0` disables).
- **`--minicpm5-stage-cache auto|on|off`** *(default `auto`)*: Per-rank flat binary NVMe stage cache.

---

## 6. Credits & References

- **Base Model:** OpenBMB — [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B).
- **`DotH-DWarp-v1` Drafter & `Asym-TFQ5` Pack:** DotH — [`doth4580/MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw`](https://huggingface.co/doth4580/MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw) and [`doth4580/MiniCPM5-15B-A2.5B-DotH-DWarp-v1`](https://huggingface.co/doth4580/MiniCPM5-15B-A2.5B-DotH-DWarp-v1).
- **Companion Guides:** [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md), [QWEN4_35B_SETUP.md](QWEN4_35B_SETUP.md), [FLINT_V11_SETUP.md](FLINT_V11_SETUP.md), [KIMI_K31_PRO_SETUP.md](KIMI_K31_PRO_SETUP.md).
