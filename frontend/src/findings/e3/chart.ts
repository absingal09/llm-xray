// Chart for experiment E3 (steering strength vs sentiment and repetition). Two charts side by side, one y axis each.
import { SERIES } from "../../lib/color";
import { esc } from "../../lib/tooltip";
import { fmtAlpha, lineChart, regionsAbove } from "../../tools/steering/charts";

interface Pt { alpha: number; sentiment_mean: number; sentiment_sd: number; repetition_mean: number; breakdown_frac: number }
interface LayerRun { layer: number; points: Pt[]; breakdown_alpha: { neg: number | null; pos: number | null } }
interface E3Data {
  layer: number; positive: string; negative: string; n_prompts: number; n_seeds: number; breakdown_threshold?: number;
  points: Pt[]; breakdown_alpha: { neg: number | null; pos: number | null }; layer_sweep?: LayerRun[];
  examples?: { alpha: number; prompt?: string; text: string }[];
}

const sgn = (v: number) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);

export function renderChart(el: HTMLElement, raw: unknown): () => void {
  const d = raw as E3Data | null;
  if (!d || !d.points?.length) { el.innerHTML = `<p class="faint">No E3 data.</p>`; return () => {}; }
  const thr = d.breakdown_threshold ?? 0.4, n = d.n_prompts * d.n_seeds;
  const layers = [{ layer: d.layer, points: d.points }, ...(d.layer_sweep ?? [])];
  let sel = d.layer;
  const cleanups: (() => void)[] = [];

  el.innerHTML = `<div class="card-head" style="margin-bottom:10px"><span class="meta">${esc(d.positive)} − ${esc(d.negative)} steering vector · ${n} samples per α (${d.n_prompts} prompts × ${d.n_seeds} seeds)</span>
    <div class="seg" id="e3-layers" style="${layers.length > 1 ? "" : "display:none"}">${layers.map((l) => `<span data-l="${l.layer}">L${l.layer}</span>`).join("")}</div></div>
    <div class="grid-2"><div><h3 style="margin-bottom:8px">Sentiment vs α</h3><div class="e3-c1"></div></div>
    <div><h3 style="margin-bottom:8px">Repetition vs α</h3><div class="e3-c2"></div></div></div>
    <div class="legend" style="margin-top:10px"><span><i class="swatch" style="background:${SERIES[0]}"></i>sentiment, mean ± 1 sd (−1 negative … +1 positive)</span>
    <span><i class="swatch" style="background:${SERIES[1]}"></i>repeated 3-grams, % of generated tokens</span>
    <span><i class="swatch" style="background:rgba(220,60,61,.35)"></i>breakdown: mean repetition &gt; ${Math.round(thr * 100)}%</span></div>`;
  const c1 = el.querySelector<HTMLElement>(".e3-c1")!, c2 = el.querySelector<HTMLElement>(".e3-c2")!;

  function draw() {
    cleanups.splice(0).forEach((c) => c());
    el.querySelectorAll<HTMLElement>("#e3-layers span").forEach((s) => s.classList.toggle("on", +s.dataset.l! === sel));
    const pts = [...layers.find((l) => l.layer === sel)!.points].sort((a, b) => a.alpha - b.alpha);
    const xd: [number, number] = [pts[0].alpha, pts[pts.length - 1].alpha];
    const regions = regionsAbove(pts.map((p) => ({ x: p.alpha, y: p.repetition_mean })), thr, xd);
    const find = (x: number) => pts.find((p) => p.alpha === x)!;
    const extra = (p: Pt) => `<br><span class="faint">${Math.round(p.breakdown_frac * 100)}% of samples repeat > ${Math.round(thr * 100)}% · L${sel}</span>`;
    cleanups.push(lineChart(c1, {
      series: [{ name: "Sentiment", color: SERIES[0], points: pts.map((p) => ({ x: p.alpha, y: p.sentiment_mean, lo: p.sentiment_mean - p.sentiment_sd, hi: p.sentiment_mean + p.sentiment_sd })) }],
      xDomain: xd, yDomain: [-1, 1], yTicks: [-1, -0.5, 0, 0.5, 1], yFmt: (v) => v.toFixed(1), xTitle: "α (steering strength)",
      regions, regionLabel: "breakdown", height: 270,
      tip: (x) => { const p = find(x); return `<b>α = ${fmtAlpha(x)}</b><br>sentiment ${sgn(p.sentiment_mean)} ± ${p.sentiment_sd.toFixed(2)} (sd)<br>repetition ${(p.repetition_mean * 100).toFixed(0)}%${extra(p)}`; },
    }));
    cleanups.push(lineChart(c2, {
      series: [{ name: "Repetition", color: SERIES[1], points: pts.map((p) => ({ x: p.alpha, y: p.repetition_mean * 100 })) }],
      xDomain: xd, yDomain: [0, 100], yTicks: [0, 25, 50, 75, 100], yFmt: (v) => v + "%", xTitle: "α (steering strength)",
      regions, regionLabel: "breakdown", regionLabelBottom: true, hline: { y: thr * 100, label: `${Math.round(thr * 100)}% = breakdown` }, height: 270,
      tip: (x) => { const p = find(x); return `<b>α = ${fmtAlpha(x)}</b><br>repetition ${(p.repetition_mean * 100).toFixed(0)}% of 3-grams<br>sentiment ${sgn(p.sentiment_mean)}${extra(p)}`; },
    }));
  }
  const onClick = (e: Event) => { const t = (e.target as HTMLElement).closest<HTMLElement>("[data-l]"); if (t) { sel = +t.dataset.l!; draw(); } };
  el.addEventListener("click", onClick);
  draw();
  return () => { el.removeEventListener("click", onClick); cleanups.splice(0).forEach((c) => c()); };
}
