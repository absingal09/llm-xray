// Chart for experiment E1 on the Findings page. Owned by the subagent that owns E1. Placeholder.
// Contract: render into `el` from the `data` field of /results/e1.json; return a cleanup function.
export function renderChart(el: HTMLElement, data: unknown): () => void {
  el.innerHTML = `<p class="faint">Chart for E1 not built yet (${data ? "data loaded" : "no data"}).</p>`;
  return () => {};
}
