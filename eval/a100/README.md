# Qwen4-35B-A3B Trellis 3.8bit (Micrinf) on an A100 40 GB

Updated 2026-12-11 16:30 UTC. Partial numbers are means over the problems finished so far (every repetition of a
problem finishes together), not comparable until final.

| Benchmark | Micrinf 3.8bit | Status | ISTA GSQ-RCO IQ3_XXS | BF16 (ISTA card) |
|---|---|---|---|---|
| aime25 | 94.71 | partial: 17/30 problems (170 answers) | 95.0 | 95.33 |
| gpqa_diamond | 81.82 | partial: 11/198 problems (33 answers); 5 more being redone (first answer cut at 128K) | 87.54 | 88.72 |
| lcb_v6 | – | running | 71.24 | 70.86 |

## Settings

- Harness as in https://github.com/IST-DASLab/GSQ-RCO-eval: LightEval 0.13.0 `aime25@n=10|0`, `gpqa:diamond@n=3|0`;
  LiveCodeBench runner `--release_version v6 --n 3`; max 128,000 new tokens; pass@1 / avg@n.
- Server: `micrinf-server --max-concurrency 8 --max-context 131072 --force-effort xhigh --force-sampling --no-system-hint --script-penalty 0`
  (branch a100-sm80). Sampling = the server's thinking defaults: temperature 0.6, top_p 0.95, top_k 20, presence 0;
  DRY repetition penalty and loop stop on (server defaults). MTP on.
- **Differs from ISTA:** they sample with temperature 1.0, top_p 1.0, top_k off, no penalties.
- `nproxy.py` splits `n > 1` requests into n single requests (the server serves n = 1). `partial.py` scores from the
  LiteLLM cache while a run is going.
- LightEval fixes for current packages: litellm < 1.79 (disk cache), `list_models(search=...)`, xxhash on bytes.
