# Steering lab + E3 notes (subagent E)

## Implementation notes for the cross-check against the backend (same seeds)
- `experiments/e3_steering/steer.py` follows PLAN §2.5 literally. Details the spec leaves open, and which the backend may have chosen differently:
  - Sampling uses one `torch.Generator(device="cuda")` per sample, seeded with the sample's seed, and draws with `torch.multinomial(probs_after_top_p, 1, generator=g)`. So a sample is independent of batch composition. A backend that calls `torch.manual_seed(seed)` and samples on a `[1, V]` row should produce the same Philox stream on CUDA, but this was not verified.
  - Top-p: sort descending, drop tokens whose cumulative probability *before* them already exceeds 0.95 (the token crossing the threshold is kept), renormalise. Temperature is applied before the softmax.
  - No EOS handling: `<|endoftext|>` is just another sampled token; generation always runs the full `max_new_tokens`. Text is `tokenizer.decode(generated_ids)`.
  - The steering hook adds `α·v` to every position, including BOS, on every forward pass (no KV cache).
  - Repetition for sequences shorter than 3 tokens is 0.
  - Sentiment uses the classifier's `id2label` to find POSITIVE/NEGATIVE, max_length 128.
- Calibration (‖v‖ vs ‖resid_pre[6]‖) is stored in `data.calibration` of `e3.json`.

## Requests
- backend: add optional `nll` to Generation and SweepPoint (mean per-token NLL of the continuation under the unsteered GPT-2, as in E3's fluency metric), so the lab can flag gibberish the same way E3 does. Until then the lab's breakdown chip uses repetition only.
- Optional: `tokens.css` has no `.chip.warn`; the steering page defines it locally (`steering.css`).
- The Findings page frame could pass nothing else to `renderChart`; E3's chart imports `lineChart` from `tools/steering/charts.ts` (same branch, no action needed).

## E3 fluency metric
- `steer.continuation_nll` is a pure function: one unhooked forward pass over prompt+continuation, mean NLL of the generated ids. A sample is broken if repetition > 0.4 or NLL > baseline (α=0) mean NLL + 2 nats.
- Sample-level cache lives in `%TEMP%/xray_e3_cache_v2.json`, never in the repo.
