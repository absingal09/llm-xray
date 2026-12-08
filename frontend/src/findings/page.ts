// Findings page frame. Owned by Shell subagent (D). Placeholder.
// For each experiment: fetch /results/eN.json, render title/hypothesis/method/finding, then call renderChart(el, data).
import { api } from "../api/client";
import { esc } from "../lib/tooltip";
import { renderChart as e1 } from "./e1/chart";
import { renderChart as e2 } from "./e2/chart";
import { renderChart as e3 } from "./e3/chart";

const CHARTS = { e1, e2, e3 } as const;

export function mount(el: HTMLElement): () => void {
  el.innerHTML = `<div class="eyebrow">RESEARCH</div><h1>Findings</h1><div id="exps" class="stack"></div>`;
  const wrap = el.querySelector<HTMLElement>("#exps")!;
  const cleanups: (() => void)[] = [];
  const ctrl = new AbortController();
  (["e1", "e2", "e3"] as const).forEach((id) => {
    const sec = document.createElement("section");
    sec.className = "card";
    wrap.appendChild(sec);
    api.result(id, ctrl.signal).then(
      (r) => {
        sec.innerHTML = `<h2>${esc(r.title)}</h2><div class="chart"></div>`;
        cleanups.push(CHARTS[id](sec.querySelector<HTMLElement>(".chart")!, r.data));
      },
      (e) => { if (!ctrl.signal.aborted) sec.innerHTML = `<p class="faint">${id.toUpperCase()}: ${esc(String(e.message ?? e))}</p>`; },
    );
  });
  return () => { ctrl.abort(); cleanups.forEach((c) => c()); };
}
