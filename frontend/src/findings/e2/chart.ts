// Chart for experiment E2 on the Findings page. Owned by the subagent that owns E2. Placeholder.
// Contract: render into `el` from the `data` field of /results/e2.json; return a cleanup function.
export function renderChart(el: HTMLElement, data: unknown): () => void {
  el.innerHTML = `<p class="faint">Chart for E2 not built yet (${data ? "data loaded" : "no data"}).</p>`;
  return () => {};
}
