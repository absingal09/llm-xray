# Findings page frame (Shell / D)

- `page.ts` fetches `/results/e{1,2,3}.json` via `api.result`, renders eyebrow, title, Hypothesis, Method, the chart
  (`renderChart(el, data)` from `findings/eN/chart.ts`) and the Finding paragraph (`**bold**` only, everything else escaped).
- A chart's `renderChart` is wrapped in try/catch; a throwing chart shows an error box instead of breaking the page.
- Missing results file -> "Not run yet" state.
- `fixtures/e{1,2,3}.json` are DEV-ONLY stand-ins (used only when the fetch 404s and `import.meta.env.DEV`; the section footer says "DEV FIXTURE").
  Their numbers are fake. The `data` payload is minimal and only meant to exercise the frame; real chart owners should test with their own results.
