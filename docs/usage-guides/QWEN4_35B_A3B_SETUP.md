# Qwen4-35B-A3B EXL3 — step-by-step setup

This guide walks through bringing up **Qwen4-35B-A3B**, the production MoE member of the Qwen4 family, from an **EXL3 trellis pack** on **veloGB10**, on **TP=1 (one GB10 box)**.

*(Same family, different pack: [QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md) covers the Flash-Next experimental packs on TP=1..8. This one has its own geometry — 40 layers on hidden 2048 with 512-wide experts — and is served single-box only.)*

- **Pack:** `Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8` — `45.2 GB` (`42.1 GiB`): EXL3 `5.13 bpw` (6-bit dense/head, 5-bit routed experts and MTP head, 8-bit n-gram table).
- **Architecture:** 40 layers (**30 Gated DeltaNet `GDN` + 10 full attention**, `full_attention_interval 4`), hidden `2048`, `16` Q heads / `2` KV heads (`head_dim 256`), `16` GDN K-heads / `32` GDN V-heads (`128` each), `256` routed experts top-8 (`moe_inter 512`, shared expert `512`), vocab `248,320`, 20.8 GB n-gram PLE table on layer index 1 (`ngram_size 3`, 8 heads per n-gram), MTP draft head bundled in the pack (5-bit).
- **Supported topologies:** **TP=1 only** — a single DGX Spark / GB10 box. TP=2 and above are **not wired or gated for this pack yet**; the sharding plan, the PLE ring and the expert epilogues have only been exercised on one box.
- **Full context:** trained up to **1,048,576 tokens (1M)** (`--max-seq-len` is bounded by what the box holds in KV, not by the pack).
- **Speculation is OFF for this pack on purpose** (`--mtp auto` resolves to off while the PLE is live; see §5). Plain decode with the ordinary decode graphs is the supported posture.

> **The PLE n-gram table is the reason for the memory posture.** `ngram_embedding.safetensors` is 20.8 GB; `--ple-ram auto|ram|ssd` decides whether it stays resident or streams from NVMe through the page cache (`1–4%` decode difference, identical outputs).

> **Vision is optional, not absent.** The EXL3 conversion ships no vision tower, so images are refused until you add one — the 333 `model.visual.*` bf16 tensors are published separately (see §1). Text always works. Audio is not modelled by this family, and video is untested.

---

## 1. The files you need

### Binary

`gb10_inference` is a **single self-contained static binary** with all Blackwell (`sm_121a`) CUDA PTX kernels embedded inside — no separate `src/ptx/` folder is required.

### The EXL3 pack

Place the pack on the box (Hugging Face CLI shown for a repo id you have access to):

```bash
hf download <repo-id> --local-dir ./Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8
```

Expected directory layout:

```text
Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8/
├── config.json, generation_config.json, quantization_config.json
├── model.safetensors.index.json
├── model-00001-of-00003.safetensors      (8.29 GB)
├── model-00002-of-00003.safetensors      (8.42 GB)
├── model-00003-of-00003.safetensors      (7.70 GB)   ← includes the MTP head
├── ngram_embedding.safetensors           (20.80 GB, 128 shards, K=8, 1,250,028 rows/shard)
├── chat_template.jinja
└── tokenizer.json, tokenizer_config.json, vocab.json, merges.txt, tiktoken.model
```

There is **no separate drafter file**: the MTP draft head is inside the weight shards (`mtp.fc_hidden.*`, `mtp.fc_embedding.*`, …). It loads, and is then not used — see §5.

---

### Optional: the vision tower (image input)

The EXL3 conversion ships **text only**: its `model.safetensors.index.json` has no `model.visual.*`
key, while `config.json` still carries the full `vision_config` (27 layers, hidden `1152`, patch
`16`, 2x2 merge, `out_hidden_size` `2048`) and `preprocessor_config.json` matches it. The weights
are the only thing missing, so the tower is the only thing that has to be added — no engine flag,
no config edit, no requantisation.

```bash
# in the EXL3 pack directory
hf download posixpositive/Qwen4-35B-A3B-EXL3-vision-tower \
    vision_tower_bf16.safetensors --local-dir .
```

`VisualTower::load` prefers that exact filename beside the pack. Confirm it at boot — the line is
debug-level, so start with `--log-level debug`:

```
vision ON: tower from vision_tower_bf16.safetensors (original bf16 tower): 27 blocks x 1152 wide
-> 2048 (1.1 s); images resized to a longer side <= 1024 px (--image-max-edge), mrope section [11, 11, 10]
```

What it costs and what it does not do (yet):

- **~196 image tokens for a 448x448 image** (28x28 patches, 2x2 merge = one token per merged
  patch); that image plus a short question measured 233 prompt tokens. Image tokens are ordinary
  context and count against `--max-seq-len`.
- `--image-max-edge` (default `1024`) caps the longer side before the model's own grid snap.
- The tower is **bf16**, loaded beside the quantised text weights (893 MB). That is the supported
  shape; it is not EXL3 and does not need to be.
- The pack's `text_config.rope_parameters` already declares `mrope_interleaved: true` with
  `mrope_section [11, 11, 10]`, which is what the image path requires, and `image_token_id`
  `248056` is also the loader's default.
- **Verified:** a rendered image reading `HELLO 42` comes back as `HELLO 42`, a blue disc on white
  is described as a blue circle, and text-only output is unchanged with the tower loaded.
- **Not verified:** bit-for-bit agreement with upstream `Qwen4MoeForConditionalGeneration`. The
  checks above are semantic. If you need numerical parity, diff image embeddings against the
  unquantised model.
- **Video is untested.** `temporal_patch_size 2` and `video_preprocessor_config.json` both exist in
  the pack, but nothing in this port exercises that path.

`tools/build_vision_tower.py` rebuilds the file from the upstream shards if you would rather not
trust a download, or need it for another bpw of the same base model.

## 2. Start the nodes (not applicable — TP=1 only)

This pack serves **one box only**. There is no node process to start and no `--tp` / `--nodes` to pass: every rank-side path (expert epilogues, PLE ring commit, hyper-connection injects) has been verified on TP=1, and the TP=2+ plan for this geometry is not wired yet. Go straight to §3.

---

## 3. Bring up the server

```bash
./gb10_inference --server --port 9000 \
  --model-dir ./Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8 \
  --max-batch 1 --max-seq-len 8192 --max-tokens 65536 \
  --prefix-cache on --ple-ram auto \
  --thermal-guard off
```

`--max-batch 1` is the measured single-stream posture. `--ple-ram auto` keeps the 20.8 GB table resident when headroom allows and streams it otherwise.

To raise the context, leave the KV budget room for it: at 1M tokens the KV cache is the binding constraint on one box, so set `--max-seq-len` to what you actually serve and remember the PLE table competes for the same RAM (`--ple-ram ssd` is the streaming posture).

### What you should see

```text
[exl3-serve] TP=1: loading EXL3 pack ./Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8 (width 1, max_pos 8192, kv-cache q8)
  model params   qwen4_moe, 40 layers, hidden 2048, 256 experts (8 per token), vocab 248320, trained context 1048576
  weights        EXL3 5.13 bpw (lm_head 6 bits, MTP head 5 bits)
[boot] notice: PLE n-gram table: 128 shards via sidecar header (exllamav3 1.5.x layout, issue #9), K=8, rows/shard 1250028
[exl3-serve] resolved defaults (TP=1, Qwen4 family (qwen4_exp / qwen4_moe) EXL3): --copy-span on (auto), --copy-span-max-w 15 (auto), --exl3-dense-resident on (auto), --spec-arm-meter v2 (auto), --mtp off (auto); ...
[exl3-serve] resolved defaults: --mtp auto -> off for this pack (Qwen4-35B-A3B with the PLE live): ...
[exl3-serve] MTP chain-verify OFF: MTP OFF (--mtp off) — plain decoding only, no draft head, no speculative rounds
SERVING family=exl3 model=Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8 tp=1 ctx=8192 batch=1 kv=q8 prefix=on mtp=off spec=plain port=9000 url=http://0.0.0.0:9000 boot=66.5s
```

The `--mtp off (auto)` row is the resolution described in §5: this is the resolved value, not a flag you passed.

Verify with a quick chat request:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Performance

Measured on one NVIDIA GB10 (DGX Spark, 128 GB unified LPDDR5x), `Qwen4-35B-A3B-EXL3-5.13bpw_h6_ng8`, `--ple-ram ssd`, decode graphs on, **`--mtp off`** (the resolved default):

| Topology | Boot | Single-stream decode (T=0) | Concurrency | Long-context |
| :---: | :---: | ---: | :---: | :---: |
| **TP=1** | `66.5 s` (weights `60.6 s`) | **`55 tok/s`** | not benchmarked (`--max-batch 1` verified) | not benchmarked |

Notes on the number:

- It is a **plain-decode** rate. With the MTP head enabled the same pack measured `58.6 tok/s`, but the output diverges from plain decode (see §5), so that is not a served configuration and is not quoted as performance.
- The decode graphs are part of the rate: the step widths are captured on first use, so the steady-state number is the one above and the first tokens of a fresh shape are eager.
- The prefill/topology tables in [PERFORMANCE.md](../PERFORMANCE.md) §15 are TP=1 only for this pack; there are no TP=2+ measurements to quote.

---

## 5. Topology Sharding & Operational Notes

### Geometry (TP=1)

| Item | Value |
| --- | --- |
| Layers | `40` (`30` linear-attention / GDN, `10` full attention, interval `4`) |
| Attention | `16` Q heads, `2` KV heads, `head_dim 256` |
| GDN | `16` K heads, `32` V heads, `128` per head |
| Experts | `256` routed, top-8, `moe_inter 512`, shared `512` |
| Hidden / vocab | `2048` / `248,320` |
| PLE n-gram layer | index `1` (`ple_layer_ids [2]`, 1-based), `ngram_size 3`, 8 heads/ngram, 20.8 GB table |

### Key flags & limits

- **Speculation is deliberately off.** `--mtp auto` resolves to **off** for a `qwen4_moe` pack whose PLE is live, and the boot prints why. Reason: draft rejection does not yet rewind the PLE state (2-token n-gram history + 9-deep conv ring), so a rejected draft leaves history behind and the MTP output diverges from plain decode — measured `55.4 tok/s` plain vs `58.6 tok/s` MTP, with the text diverging at character 7 and duplicated-token artefacts. `--mtp on` still forces it (for A/B work); do not ship output from that mode.
- **Rewinding the PLE state is the gap.** Everything else in the port is config-driven (`h`, `moe_inter`, `head_dim`); the ring commit rewinds on verify, the n-gram history does not. Until it does, `auto` stays off.
- **`--ple-ram auto|ram|ssd`:** where the 20.8 GB n-gram table lives. `auto` keeps it resident when `>= 16 GiB` headroom remains after weights and KV, and streams from SSD otherwise. Output-identical either way.
- **Lane packing / speculation options** (`--lane-pack`, `--spec-lanes-max`, `--copy-span`) all describe speculative rounds; with speculation off they either stay inert or say so on the boot line. `--copy-span on` prints `runs OFF: speculation is off on this boot`.
- **OpenAI API surface:** `/v1/chat/completions`, `/v1/completions`, `tools`, `thinking` / `enable_thinking`, `stop` sequences, and Prometheus `/metrics`.
- **Prefix caching (`--prefix-cache on`, the default):** turn-2 prefills reuse the stored prompt state.
- **Vision is optional:** the pack has no tower until you add one from `posixpositive/Qwen4-35B-A3B-EXL3-vision-tower` (§1); video is untested, audio is not modelled.
- **No environment variables:** every option is a command-line flag.

---

## 6. Credits & References

- **Base model:** Qwen Team (Alibaba) — Qwen4-35B-A3B.
- **EXL3 quantization:** `turboderp` (ExLlamaV3 trellis quantization), with the 5.13 bpw `h6_ng8` bitrate.
- **Reference oracle:** the port was verified token-for-token against exllamav3 v1.7.0 on the same pack (single token, zero state): eight hyper-connection sites at cosine 0.9995–1.0000, relative L2 0.5–3.5%, and the greedy next token identical.
- **Companion guides:** [QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md), [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md).
