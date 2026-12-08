// Chart for experiment E2 (Findings page): 12x12 induction-score heatmap with induction heads ringed,
// previous-token score heatmap, and per-layer max bars. Everything has hover tooltips.
import type { E2Data } from "../../api/types";
import { AXIS, FLAG, GRID, INK, SEQ_GRADIENT, SERIES, inkOnSeq, seq } from "../../lib/color";
import { esc, tooltip } from "../../lib/tooltip";

const NS = "http://www.w3.org/2000/svg";

export function renderChart(el: HTMLElement, raw: unknown): () => void {
  const d = raw as E2Data | null;
  if (!d || !Array.isArray(d.scores)) { el.innerHTML = `<p class="faint">No E2 data.</p>`; return () => {}; }
  const tip = tooltip();
  const thr = d.threshold;
  const flagged = new Set(d.induction_heads.map((x) => `${x.layer}-${x.head}`));
  const mk = (tag: string, attrs: Record<string, string | number>, parent?: Element, text?: string) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, String(attrs[k]));
    if (text !== undefined) n.textContent = text;
    parent?.appendChild(n);
    return n;
  };

  el.innerHTML = `<div class="e2c" style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr) minmax(0,.8fr);gap:20px;align-items:start">
    <figure style="margin:0"><figcaption><h3>Induction score per head</h3><div class="faint" style="font-size:12px">${d.seq_len} random tokens × 2 · ${d.n_batches} batches · orange ring = score ≥ ${thr}</div></figcaption><div id="e2a"></div></figure>
    <figure style="margin:0"><figcaption><h3>Previous-token score per head</h3><div class="faint" style="font-size:12px">mean attention to the token one position back</div></figcaption><div id="e2b"></div></figure>
    <figure style="margin:0"><figcaption><h3>Max induction score per layer</h3><div class="faint" style="font-size:12px">dashed line = threshold ${thr}</div></figcaption><div id="e2c"></div></figure>
  </div>
  <div class="legend" style="margin-top:14px;align-items:center;gap:10px"><span>0</span><span style="display:inline-block;width:160px;height:8px;border-radius:4px;background:${SEQ_GRADIENT}"></span><span>1 · score (linear scale)</span></div>`;
  el.querySelectorAll("figcaption").forEach((f) => ((f as HTMLElement).style.marginBottom = "10px"));

  function heat(host: HTMLElement, M: number[][], label: string, ring: boolean) {
    const cs = 26, lw = 26, top = 16, n = 12, W = lw + n * cs, H = top + n * cs;
    const svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": label });
    for (let h = 0; h < n; h++) mk("text", { x: lw + h * cs + cs / 2, y: 11, "text-anchor": "middle", "font-size": 10, "font-family": "var(--mono)", fill: INK[3] }, svg, String(h));
    for (let l = 0; l < n; l++) {
      mk("text", { x: lw - 5, y: top + l * cs + cs / 2 + 3, "text-anchor": "end", "font-size": 10, "font-family": "var(--mono)", fill: INK[3] }, svg, `L${l}`);
      for (let h = 0; h < n; h++) {
        const v = M[l][h], g = mk("g", { style: "cursor:pointer" }, svg);
        mk("rect", { x: lw + h * cs + 1, y: top + l * cs + 1, width: cs - 2, height: cs - 2, rx: 2, fill: seq(v) }, g);
        const isF = flagged.has(`${l}-${h}`);
        if (ring && isF) {
          mk("rect", { x: lw + h * cs + 0.75, y: top + l * cs + 0.75, width: cs - 1.5, height: cs - 1.5, rx: 2.5, fill: "none", stroke: FLAG, "stroke-width": 1.5 }, g);
          mk("text", { x: lw + h * cs + cs / 2, y: top + l * cs + cs / 2 + 3, "text-anchor": "middle", "font-size": 8.5, "font-family": "var(--mono)", fill: inkOnSeq(v), "pointer-events": "none" }, g, v.toFixed(2).replace(/^0/, ""));
        } else if (!ring && v >= 0.4) {
          mk("text", { x: lw + h * cs + cs / 2, y: top + l * cs + cs / 2 + 3, "text-anchor": "middle", "font-size": 8.5, "font-family": "var(--mono)", fill: inkOnSeq(v), "pointer-events": "none" }, g, v.toFixed(2).replace(/^0/, ""));
        }
        g.addEventListener("mousemove", (e) => tip.show(e, `<b>L${l}H${h}</b><br>${esc(label)} ${v.toFixed(3)}${isF ? "<br>induction head (≥ " + thr + ")" : ""}`));
        g.addEventListener("mouseleave", () => tip.hide());
      }
    }
    host.appendChild(svg);
  }
  heat(el.querySelector<HTMLElement>("#e2a")!, d.scores, "induction score", true);
  heat(el.querySelector<HTMLElement>("#e2b")!, d.prev_token_scores, "previous-token score", false);

  // per-layer max bars (horizontal, layers as rows)
  {
    const host = el.querySelector<HTMLElement>("#e2c")!;
    const lw = 26, rowH = 26, top = 6, bw = 150, W = lw + bw + 40, H = top + 12 * rowH + 14;
    const svg = mk("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "Max induction score per layer" });
    const x = (v: number) => lw + v * bw;
    const maxL = d.per_layer_max.indexOf(Math.max(...d.per_layer_max));
    for (const t of [0, 0.5, 1]) {
      mk("line", { x1: x(t), x2: x(t), y1: top, y2: top + 12 * rowH, stroke: GRID, "stroke-width": 1 }, svg);
      mk("text", { x: x(t), y: H - 2, "text-anchor": "middle", "font-size": 10, fill: INK[2] }, svg, String(t));
    }
    mk("line", { x1: x(0), x2: x(0), y1: top, y2: top + 12 * rowH, stroke: AXIS }, svg);
    mk("line", { x1: x(thr), x2: x(thr), y1: top, y2: top + 12 * rowH, stroke: AXIS, "stroke-dasharray": "3 3" }, svg);
    d.per_layer_max.forEach((v, l) => {
      const y = top + l * rowH, g = mk("g", { style: "cursor:pointer" }, svg);
      mk("text", { x: lw - 5, y: y + rowH / 2 + 3, "text-anchor": "end", "font-size": 10, "font-family": "var(--mono)", fill: INK[3] }, g, `L${l}`);
      mk("rect", { x: x(0), y, width: bw, height: rowH, fill: "transparent" }, g);
      const w = Math.max(v * bw, 1);
      // square at baseline, rounded at data end
      mk("path", { d: `M${x(0)},${y + 4} h${Math.max(w - 4, 0)} a4,4 0 0 1 4,4 v${rowH - 16} a4,4 0 0 1 -4,4 h-${Math.max(w - 4, 0)} z`, fill: SERIES[0] }, g);
      if (l === maxL) mk("text", { x: x(v) + 6, y: y + rowH / 2 + 3, "font-size": 11, fill: INK[1] }, g, v.toFixed(2));
      g.addEventListener("mousemove", (e) => {
        const best = d.induction_heads.filter((h) => h.layer === l).map((h) => `L${h.layer}H${h.head}`).join(", ");
        tip.show(e, `<b>Layer ${l}</b><br>max induction score ${v.toFixed(3)}${best ? "<br>heads ≥ " + thr + ": " + best : ""}`);
      });
      g.addEventListener("mouseleave", () => tip.hide());
    });
    host.appendChild(svg);
  }
  return () => { tip.destroy(); el.innerHTML = ""; };
}
