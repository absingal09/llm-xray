# Tokenizer cost lab (B) notes

- Page: `index.ts` + `tokenizer.css`; E1 chart: `../../findings/e1/chart.ts`; experiment: `experiments/e1_tokenizer_cost/run.py` (re-run: `PYTHONUTF8=1 python experiments/e1_tokenizer_cost/run.py`).
- Page fires `/api/tokenize` once per language text with all available tokenizer ids (cached per text), so switching tokenizer does not refetch.
- E1 JSON extras beyond PLAN §2.6: `data.byte_fallback_share` (GPT-2, per language) and `data.flores` (1012-sentence FLORES-200 devtest, ungated mirror `google/IndicGenBench_flores_in`, same row shape).

## Requests
- None required. Optional: the findings page frame could show `method` and `finding` from e1.json (D already plans this).
- The `/api/tokenize` backend should return byte-fallback tokens with shared offsets exactly as PLAN §2.2 (the UI groups consecutive byte tokens with identical start/end).
