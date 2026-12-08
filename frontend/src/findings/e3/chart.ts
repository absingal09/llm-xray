// Chart for experiment E3 (steering strength vs sentiment, fluency and repetition). Separate small charts, one y axis each.
// The x axis is symlog so that |α| < 1 stays readable next to |α| = 8.
import { SERIES } from "../../lib/color";
import { esc } from "../../lib/tooltip";
import { fmtAlpha, lineChart, regionsAbove } from "../../tools/steering/charts";

interface Pt {
  alpha: number; sentiment_mean: number; sentiment_sd: number; repetition_mean: number; breakdown_frac: number;
  nll_mean?: number; sentiment_mean_fluent?: number | null; n_fluent?: number;
}
interface BA { neg: number | null; pos: number | null }
interface LayerRun { layer: number; points: Pt[]; baseline_nll?: number; breakdown_alpha?: BA }
interface Example { alpha: number; prompt?: string; text: string; sentiment?: number; nll?: number; broken?: boolean }
interface E3Data {
  layer: number; positive: string; negative: string; n_prompts: number; n_seeds: number; breakdown_threshold?: number;
  nll_margin?: number; baseline_nll?: number; breakdown_frac_threshold?: number;
  points: Pt[]; breakdown_alpha: BA; layer_sweep?: LayerRun[]; examples?: Example[];
}

const sgn = (v: number) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);
const TICKS = [-8, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 8];

export function renderChart(el: HTMLElement, raw: unknown): () => void {
  const d0 = raw as E3Data | null;
  if (!d0 || !d0.points?.length) { el.innerHTML = `<p class="faint">No E3 data.</p>`; return () => {}; }
  const d: E3Data = d0;
  const thr = d.breakdown_threshold ?? 0.4, margin = d.nll_margin ?? 2, bf = d.breakdown_frac_threshold ?? 0.5;
  const n = d.n_prompts * d.n_seeds;
  const layers: LayerRun[] = [{ layer: d.layer, points: d.points, baseline_nll: d.baseline_nll }, ...(d.layer_sweep ?? [])];
  let sel = d.layer;
  const cleanups: (() => void)[] = [];

  el.innerHTML = `<div class="card-head" style="margin-bottom:10px"><span class="meta">${esc(d.positive)} − ${esc(d.negative)} steering vector · symlog α axis · ${n} samples per α at L${d.layer} (${d.n_prompts} prompts × ${d.n_seeds} seeds)</span>
    <div class="seg" id="e3-layers" style="${layers.length > 1 ? "" : "display:none"}">${layers.map((l) => `<span data-l="${l.layer}">L${l.layer}</span>`).join("")}</div></div>
    <div class="grid-2"><div><h3 style="margin-bottom:8px">Sentiment vs α</h3><div class="e3-c1"></div></div>
    <div><h3 style="margin-bottom:8px">Fluency (NLL) vs α</h3><div class="e3-c3"></div></div></div>
    <div class="grid-2" style="margin-top:14px"><div><h3 style="margin-bottom:8px">Repetition vs α</h3><div class="e3-c2"></div></div>
    <div><h3 style="margin-bottom:8px">Example continuations</h3><div class="e3-ex"></div></div></div>
    <div class="legend" style="margin-top:10px"><span><i class="swatch" style="background:${SERIES[0]}"></i>sentiment, all samples, mean ± 1 sd</span>
    <span><i class="swatch" style="background:${SERIES[2]}"></i>sentiment, fluent samples only (dashed)</span>
    <span><i class="swatch" style="background:${SERIES[3]}"></i>NLL under unsteered GPT-2, nats/token</span>
    <span><i class="swatch" style="background:${SERIES[1]}"></i>repeated 3-grams, %</span>
    <span><i class="swatch" style="background:rgba(220,60,61,.35)"></i>breakdown: ≥ ${Math.round(bf * 100)}% of samples repeat &gt; ${Math.round(thr * 100)}% or have NLL &gt; baseline + ${margin}</span></div>`;
  const c1 = el.querySelector<HTMLElement>(".e3-c1")!, c2 = el.querySelector<HTMLElement>(".e3-c2")!;
  const c3 = el.querySelector<HTMLElement>(".e3-c3")!, exEl = el.querySelector<HTMLElement>(".e3-ex")!;

  function draw() {
    cleanups.splice(0).forEach((c) => c());
    el.querySelectorAll<HTMLElement>("#e3-layers span").forEach((s) => s.classList.toggle("on", +s.dataset.l! === sel));
    const run = layers.find((l) => l.layer === sel)!;
    const pts = [...run.points].sort((a, b) => a.alpha - b.alpha);
    const xd: [number, number] = [pts[0].alpha, pts[pts.length - 1].alpha];
    const xTicks = TICKS.filter((t) => t >= xd[0] && t <= xd[1]);
    const regions = regionsAbove(pts.map((p) => ({ x: p.alpha, y: p.breakdown_frac })), bf - 1e-6, xd);
    const find = (x: number) => pts.find((p) => p.alpha === x)!;
    const hasNll = pts.every((p) => p.nll_mean !== undefined);
    const base = run.baseline_nll ?? pts.find((p) => p.alpha === 0)?.nll_mean ?? 0;
    const extra = (p: Pt) => `<br><span class="faint">${Math.round(p.breakdown_frac * 100)}% of samples broken · L${sel}</span>`;
    const common = { xDomain: xd, xScale: "symlog" as const, xTicks, xTitle: "α (steering strength, symlog axis)", regions, height: 250 };

    const fluent = pts.filter((p) => p.sentiment_mean_fluent != null);
    cleanups.push(lineChart(c1, {
      ...common, regionLabel: "breakdown",
      series: [
        { name: "All samples", color: SERIES[0], points: pts.map((p) => ({ x: p.alpha, y: p.sentiment_mean, lo: p.sentiment_mean - p.sentiment_sd, hi: p.sentiment_mean + p.sentiment_sd })) },
        ...(fluent.length ? [{ name: "Fluent only", color: SERIES[2], dashed: true, points: fluent.map((p) => ({ x: p.alpha, y: p.sentiment_mean_fluent as number })) }] : []),
      ],
      yDomain: [-1, 1], yTicks: [-1, -0.5, 0, 0.5, 1], yFmt: (v) => v.toFixed(1),
      tip: (x) => {
        const p = find(x);
        const fl = p.sentiment_mean_fluent == null ? "no fluent samples" : `${sgn(p.sentiment_mean_fluent)} (${p.n_fluent ?? "?"} fluent samples)`;
        return `<b>α = ${fmtAlpha(x)}</b><br>all samples ${sgn(p.sentiment_mean)} ± ${p.sentiment_sd.toFixed(2)} (sd)<br>fluent only ${fl}${extra(p)}`;
      },
    }));
    if (hasNll) {
      const top = Math.ceil(Math.max(...pts.map((p) => p.nll_mean!), base + margin) + 1);
      const step = top > 12 ? 4 : 2;
      cleanups.push(lineChart(c3, {
        ...common, regionLabel: "breakdown", regionLabelBottom: true,
        series: [{ name: "NLL", color: SERIES[3], points: pts.map((p) => ({ x: p.alpha, y: p.nll_mean! })) }],
        yDomain: [0, top], yTicks: Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step), yFmt: (v) => String(v),
        hline: { y: base + margin, label: `baseline ${base.toFixed(1)} + ${margin} = threshold` },
        tip: (x) => { const p = find(x); return `<b>α = ${fmtAlpha(x)}</b><br>NLL ${p.nll_mean!.toFixed(2)} nats/token (baseline ${base.toFixed(2)})<br>sentiment ${sgn(p.sentiment_mean)}${extra(p)}`; },
      }));
    } else c3.innerHTML = `<p class="faint">No fluency data for this layer.</p>`;
    cleanups.push(lineChart(c2, {
      ...common, regionLabel: "breakdown", regionLabelBottom: true,
      series: [{ name: "Repetition", color: SERIES[1], points: pts.map((p) => ({ x: p.alpha, y: p.repetition_mean * 100 })) }],
      yDomain: [0, 100], yTicks: [0, 25, 50, 75, 100], yFmt: (v) => v + "%",
      hline: { y: thr * 100, label: `${Math.round(thr * 100)}% repeated` },
      tip: (x) => { const p = find(x); return `<b>α = ${fmtAlpha(x)}</b><br>repetition ${(p.repetition_mean * 100).toFixed(0)}% of 3-grams<br>sentiment ${sgn(p.sentiment_mean)}${extra(p)}`; },
    }));

    const ba = sel === d.layer ? d.breakdown_alpha : run.breakdown_alpha;
    const fa = (a: number | null | undefined) => (a == null ? "never reached" : `α = ${fmtAlpha(a)}`);
    const exs = sel === d.layer ? (d.examples ?? []).filter((e, i, all) => [-4, -1.5, -1, 0, 1, 2, 8].includes(e.alpha) && all.findIndex((q) => q.alpha === e.alpha) === i) : [];
    exEl.innerHTML = `<p class="faint" style="margin:0 0 8px">Breakdown on the negative side: <b>${fa(ba?.neg)}</b> · positive side: <b>${fa(ba?.pos)}</b></p>` +
      (exs.length ? `<table class="data" style="table-layout:fixed;width:100%"><colgroup><col style="width:104px"><col></colgroup><tbody>${exs.map((e) => `<tr><td class="mono" style="white-space:nowrap">${fmtAlpha(e.alpha)}${e.broken ? ` <span class="chip" style="color:#eb6263;border-color:rgba(220,60,61,.4)">broken</span>` : ""}</td><td style="overflow-wrap:anywhere;word-break:break-word">${esc(((e.prompt ?? "") + e.text).replace(/\s+/g, " ").slice(0, 150))}</td></tr>`).join("")}</tbody></table>`
        : `<p class="faint">Examples are stored for L${d.layer} only.</p>`);
  }
  const onClick = (e: Event) => { const t = (e.target as HTMLElement).closest<HTMLElement>("[data-l]"); if (t) { sel = +t.dataset.l!; draw(); } };
  el.addEventListener("click", onClick);
  draw();
  return () => { el.removeEventListener("click", onClick); cleanups.splice(0).forEach((c) => c()); };
}
