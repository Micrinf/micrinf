# M5 Pro and Max validation

Run one model at a time on an idle Mac. Record chip, GPU core count, memory, macOS build,
power mode, model edition, context, KV precision and draft settings. Compare with the same
revision on a base M5. Run the engine tests for each affected model and check generated
answers before adopting a tuning change.

- **Muse calibration.** Compare cold and sustained GPU and Neural Engine prefill times at
  128, 256, 512, 1024 and 2048 tokens. Check the saved crossover on restart for each KV
  precision. The chip multiplier estimates GPU width. The 15% margin affects routing and
  needs sustained throughput and power measurements before changing it.
- **Vision and KV.** On 24–32 GiB and 48–128 GiB machines, time two different images so
  the second misses the image row cache. Record Metal allocations after each prompt and
  during a context resize. Check long prefill, tree verification and cache restore for
  both INT8 and BF16. Compare each precision against its own reference.
- **Dense projections.** Sweep the 128-threadgroup target in Qwen4 `c8_rp` for decode
  and verify shapes while preserving tensor split alignment. Measure occupancy and latency
  for the routes in `device/choose.rs`. GPU family support alone does not predict the
  fastest shape.
- **Muse attention.** Measure short and long contexts around the 16-row boundary. Changing
  key runs affects partial buffer sizes and floating-point reduction order. Check logits
  before changing run counts.
- **Concurrency.** Measure aggregate throughput, per-request latency and peak memory with
  one through four Qwen4 requests. The app limit matches the four-sequence engine layout.
  Raising it also requires reviewing verification scratch, KV rings, scheduler limits and
  merged passes (`SMAX` 4, `MMAX` 8). Muse serves up to four sequences: merged decode passes with batched
  DFlash2 drafts (up to 3 per sequence), sequences 1-3 made at their first use.
