# Attention explorer / E2 notes

## Requests
- None blocking. Optional: `.main` max-width is set from `mount()` (1320px) and restored in cleanup; Shell could do this per route instead.
- E2 chart is rendered inside the Findings card frame; it uses a 3-column grid (~1100px wide), so the frame should not narrow it below ~900px.

## Notes
- E2 `data` has extra fields beyond PLAN.md: `robustness`, `prev_token_heads`, `prev_token_per_layer_max`.
- Random token ids in E2 are drawn uniformly from [0, 50256) (never the BOS/EOS id); the backend should do the same so scores match.
