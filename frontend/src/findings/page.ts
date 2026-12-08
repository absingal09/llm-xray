// Findings page frame: for each experiment fetch /results/eN.json, render the text parts and
// delegate the chart to findings/eN/chart.ts.
import { api } from "../api/client";
import type { ExperimentResult } from "../api/types";
import { esc } from "../lib/tooltip";
import { renderChart as e1 } from "./e1/chart";
import { renderChart as e2 } from "./e2/chart";
import { renderChart as e3 } from "./e3/chart";
import "../styles/findings.css";

type Id = "e1" | "e2" | "e3";
const CHARTS: Record<Id, (el: HTMLElement, data: any) => () => void> = { e1, e2, e3 };
const META: Record<Id, { eyebrow: string; chip: string; title: string; script: string }> = {
  e1: { eyebrow: "E1 · TOKENIZER COST", chip: "E1 Token cost", title: "How much more do Indian languages cost?", script: "experiments/e1_tokenizer_cost/run.py" },
  e2: { eyebrow: "E2 · INDUCTION HEADS", chip: "E2 Induction heads", title: "Which heads are induction heads?", script: "experiments/e2_induction/run.py" },
  e3: { eyebrow: "E3 · STEERING STRENGTH", chip: "E3 Steering strength", title: "When does steering break the text?", script: "experiments/e3_steering/run.py" },
};
const IDS: Id[] = ["e1", "e2", "e3"];

/** Escape everything, then render **bold** only. */
export function richText(s: string): string {
  return esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
}

const fmtDate = (iso: string) => {
  const d = new Date(iso);
  return isNaN(+d) ? iso : d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
};

/** Dev-only: fall back to fixtures/<id>.json when the real results file is missing. */
async function loadResult(id: Id, signal: AbortSignal): Promise<{ r: ExperimentResult; fixture: boolean }> {
  try {
    return { r: await api.result(id, signal), fixture: false };
  } catch (e) {
    if (import.meta.env.DEV && !signal.aborted) {
      const fx = import.meta.glob("./fixtures/*.json", { import: "default" });
      const loader = fx[`./fixtures/${id}.json`];
      if (loader) return { r: (await loader()) as ExperimentResult, fixture: true };
    }
    throw e;
  }
}

export function mount(el: HTMLElement): () => void {
  el.innerHTML = `
    <div class="page-head">
      <div><div class="eyebrow">RESEARCH</div><h1>Findings</h1>
        <p class="sub">Three small experiments run on GPT-2 small with the tools in this app. Each one is reproducible from the repo with a single script.</p></div>
      <span class="chip" id="f-last" style="display:none"></span>
    </div>
    <div class="f-toc">${IDS.map((id, i) => `<button class="chip ${i ? "" : "accent"}" data-jump="${id}">${META[id].chip}</button>`).join("")}</div>
    ${IDS.map((id) => `<section class="card exp" id="exp-${id}"><div>
        <div class="eyebrow">${META[id].eyebrow}</div><h2>${esc(META[id].title)}</h2>
        <dl class="text"><dt>Status</dt><dd>Loading…</dd></dl></div>
        <div class="right"><div class="progress"></div></div></section>`).join("")}`;

  const ctrl = new AbortController();
  const cleanups: (() => void)[] = [];
  const runs: Partial<Record<Id, ExperimentResult>> = {};
  const last = el.querySelector<HTMLElement>("#f-last")!;

  const onChip = (e: Event) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>("[data-jump]");
    if (!b) return;
    el.querySelectorAll(".f-toc .chip").forEach((c) => c.classList.toggle("accent", c === b));
    el.querySelector(`#exp-${b.dataset.jump}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  el.querySelector(".f-toc")!.addEventListener("click", onChip);

  function showLast() {
    const all = Object.values(runs);
    if (!all.length) return;
    const latest = all.reduce((a, b) => (a.run_at > b.run_at ? a : b));
    last.style.display = "";
    last.textContent = `last run · ${fmtDate(latest.run_at)} · commit ${latest.commit}`;
  }

  IDS.forEach((id) => {
    const sec = el.querySelector<HTMLElement>(`#exp-${id}`)!;
    loadResult(id, ctrl.signal).then(
      ({ r, fixture }) => {
        runs[id] = r;
        sec.innerHTML = `<div>
            <div class="eyebrow">${META[id].eyebrow}</div><h2>${esc(r.title)}</h2>
            <dl><dt>Hypothesis</dt><dd>${richText(r.hypothesis)}</dd><dt>Method</dt><dd>${richText(r.method)}</dd></dl></div>
          <div class="right"><div class="chart"></div>
            <p class="finding">${richText(r.finding)}</p>
            <div class="foot">run ${esc(fmtDate(r.run_at))} · commit ${esc(r.commit)} · ${Number(r.runtime_s).toFixed(1)} s${fixture ? " · DEV FIXTURE, not a real result" : ""}</div></div>`;
        const chartEl = sec.querySelector<HTMLElement>(".chart")!;
        try { cleanups.push(CHARTS[id](chartEl, r.data)); }
        catch (e) { chartEl.innerHTML = `<div class="error-box"><div class="msg">The chart failed to render.</div><code>${esc(String((e as Error)?.message ?? e))}</code></div>`; }
        showLast();
      },
      () => {
        if (ctrl.signal.aborted) return;
        sec.innerHTML = `<div><div class="eyebrow">${META[id].eyebrow}</div><h2>${esc(META[id].title)}</h2></div>
          <div class="right"><div class="not-run"><b>Not run yet</b>No results file found. Run <code>${META[id].script}</code> to produce <code>frontend/public/results/${id}.json</code>.</div></div>`;
      },
    );
  });

  return () => { ctrl.abort(); cleanups.forEach((c) => c()); el.querySelector(".f-toc")?.removeEventListener("click", onChip); };
}
