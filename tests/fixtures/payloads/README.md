# Campaign benchmark payloads (S-A3-q..w)

The prefill/decode rungs every A3 session measured, banked so later sessions stop rebuilding them
from `/tmp`. Lab-only (internal report text), excluded from the public mirror (`tests/` is not synced).
Verify with `scripts/payload_assert.sh [model-dir]`, which checks token counts and byte hashes.

Token counts come from the model's `tokenizer.json` and include the leading BOS (id 2). They are the
same on `Qwen3.8-Flash-Next-exl3-3.05bpw` and `Qwen3.8-Flash-Next-NVFP4-dev`. Chat-templated runs add
tokens.

| file | tokens | recipe (source = `cat PLAN/S_A3_O_INROUND.md PLAN/S_A3_N_BYTEFLOOR.md PLAN/S_A3_M_RESIDUAL.md \| grep -v '^```'`) |
|---|---:|---|
| `prose2k.txt` | 2,209 | first 5,300 bytes of the source (S-A3-q) |
| `promptB.txt` | 2,837 | `git show 86223e1:HANDOFF.md \| tail -c +20000 \| head -c 8200` (S-A3-s) |
| `prose8k5.txt` | 8,524 | first 21,000 bytes of the source. **Its first greedy token is EOS**, so generation-based gates on it are vacuous (S-A3-v) |
| `prose8k8.txt` | 8,840 | first 22,000 bytes of the source (the non-vacuous ~8.8K lossless rung, S-A3-v) |
| `prose12k8.txt` | 12,778 | first 33,000 bytes of the source (S-A3-p's "33 KB of reports") |
| `ids16.json` | 16 | raw id list (`--prompt-ids`): an 8-token phrase ×2, the decode/MTP short rung (S-A3-k/l) |

Use: `--prompt "$(cat tests/fixtures/payloads/prose8k5.txt)"` (add `--max-seq-len 16384` for the long rungs;
the default is 8192) or `--prompt-ids tests/fixtures/payloads/ids16.json`.
