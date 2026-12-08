// Small D3 line chart used by the steering lab and the E3 finding. One y axis only (STYLE.md §6).
import * as d3 from "d3";
import { AXIS, BREAKDOWN_FILL, BREAKDOWN_TEXT, GRID, INK } from "../../lib/color";
import { tooltip, esc } from "../../lib/tooltip";

export interface Pt { x: number; y: number; lo?: number; hi?: number }
export interface Series { name: string; color: string; points: Pt[]; dashed?: boolean }
export interface LineOpts {
  series: Series[];
  xDomain: [number, number];
  yDomain: [number, number];
  yTicks: number[];
  yFmt: (v: number) => string;
  xTitle?: string;
  regions?: [number, number][];       // breakdown regions in x units
  regionLabel?: string;
  regionLabelBottom?: boolean;
  hline?: { y: number; label: string };
  marker?: { x: number; label: string } | null;
  zeroLine?: boolean;
  /** "symlog" keeps small |α| readable next to large ones (linear near 0, logarithmic outside) */
  xScale?: "linear" | "symlog";
  xTicks?: number[];
  /** html for the tooltip at the nearest x; hits has one entry per series (null if it has no point there) */
  tip: (x: number, hits: (Pt | null)[]) => string;
  height?: number;
  label?: { series: number; text: string }; // optional direct label on the last point
}

const W = 520;
const HALO = (sel: d3.Selection<SVGTextElement, unknown, null, undefined>) =>
  sel.style("paint-order", "stroke").style("stroke", "#141414").style("stroke-width", "3px").style("stroke-linejoin", "round");

export const fmtAlpha = (a: number) => (a > 0 ? "+" : a < 0 ? "−" : "") + Math.abs(a).toString();

/** x intervals where y > threshold, extended half-way to the neighbouring samples. */
export function regionsAbove(pts: { x: number; y: number }[], thr: number, dom: [number, number]): [number, number][] {
  const out: [number, number][] = [];
  const p = [...pts].sort((a, b) => a.x - b.x);
  p.forEach((q, i) => {
    if (q.y <= thr) return;
    const x0 = i === 0 ? dom[0] : (p[i - 1].x + q.x) / 2;
    const x1 = i === p.length - 1 ? dom[1] : (p[i + 1].x + q.x) / 2;
    const last = out[out.length - 1];
    if (last && x0 <= last[1] + 1e-9) last[1] = x1;
    else out.push([x0, x1]);
  });
  return out;
}

export function lineChart(host: HTMLElement, o: LineOpts): () => void {
  const H = o.height ?? 250, m = { l: 46, r: 14, t: 20, b: o.xTitle ? 44 : 30 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const x = o.xScale === "symlog"
    ? d3.scaleSymlog().constant(0.5).domain(o.xDomain).range([m.l, m.l + iw])
    : d3.scaleLinear().domain(o.xDomain).range([m.l, m.l + iw]);
  const y = d3.scaleLinear().domain(o.yDomain).range([m.t + ih, m.t]);
  const tip = tooltip();
  host.innerHTML = "";
  const svg = d3.select(host).append("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("width", "100%").style("display", "block");

  (o.regions ?? []).forEach(([a, b], i) => {
    svg.append("rect").attr("x", x(a)).attr("width", Math.max(0, x(b) - x(a))).attr("y", m.t).attr("height", ih).attr("fill", BREAKDOWN_FILL);
    if (o.regionLabel && x(b) - x(a) > 40) {
      svg.append("text").attr("x", (x(a) + x(b)) / 2).attr("y", o.regionLabelBottom ? m.t + ih - 7 : m.t + 13).attr("text-anchor", "middle")
        .style("fill", BREAKDOWN_TEXT).text(o.regionLabel);
    } else if (o.regionLabel && i === 0) {
      svg.append("text").attr("x", x(a) + 3).attr("y", o.regionLabelBottom ? m.t + ih - 7 : m.t + 13).style("fill", BREAKDOWN_TEXT).text("breakdown");
    }
  });
  o.yTicks.forEach((v) => {
    svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(v)).attr("y2", y(v)).attr("stroke", GRID);
    svg.append("text").attr("x", m.l - 7).attr("y", y(v) + 4).attr("text-anchor", "end").text(o.yFmt(v));
  });
  const xt = o.xTicks ?? x.ticks(8);
  xt.forEach((v) => svg.append("text").attr("x", x(v)).attr("y", m.t + ih + 16).attr("text-anchor", "middle").text(fmtAlpha(v)));
  if (o.xTitle) svg.append("text").attr("x", m.l + iw / 2).attr("y", H - 6).attr("text-anchor", "middle").text(o.xTitle);
  if (o.zeroLine !== false && o.xDomain[0] < 0 && o.xDomain[1] > 0)
    svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", m.t).attr("y2", m.t + ih).attr("stroke", AXIS);
  svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", m.t + ih).attr("y2", m.t + ih).attr("stroke", AXIS);
  if (o.hline) {
    svg.append("line").attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(o.hline.y)).attr("y2", y(o.hline.y))
      .attr("stroke", AXIS).attr("stroke-dasharray", "3 3");
    svg.append("text").attr("x", m.l + iw / 2 + 8).attr("y", y(o.hline.y) - 4).text(o.hline.label);
  }

  const clampY = (v: number) => Math.max(o.yDomain[0], Math.min(o.yDomain[1], v));
  for (const s of o.series) {
    const pts = [...s.points].sort((a, b) => a.x - b.x);
    if (pts.some((p) => p.lo !== undefined)) {
      svg.append("path").datum(pts).attr("fill", s.color).attr("opacity", 0.15)
        .attr("d", d3.area<Pt>().x((p) => x(p.x)).y0((p) => y(clampY(p.lo ?? p.y))).y1((p) => y(clampY(p.hi ?? p.y))));
    }
    svg.append("path").datum(pts).attr("fill", "none").attr("stroke", s.color).attr("stroke-width", 2)
      .attr("stroke-dasharray", s.dashed ? "5 3" : null).attr("d", d3.line<Pt>().x((p) => x(p.x)).y((p) => y(clampY(p.y))));
    svg.selectAll(null).data(pts).enter().append("circle").attr("cx", (p) => x(p.x)).attr("cy", (p) => y(clampY(p.y)))
      .attr("r", 3.5).attr("fill", s.color).attr("stroke", "#141414").attr("stroke-width", 2);
  }
  if (o.label) {
    const s = o.series[o.label.series], p = s.points[s.points.length - 1];
    if (p) svg.append("text").attr("x", x(p.x) - 6).attr("y", y(clampY(p.y)) - 9).attr("text-anchor", "end").style("fill", INK[1]).text(o.label.text);
  }
  if (o.marker && o.marker.x >= o.xDomain[0] && o.marker.x <= o.xDomain[1]) {
    const mx = x(o.marker.x);
    svg.append("line").attr("x1", mx).attr("x2", mx).attr("y1", m.t).attr("y2", m.t + ih).attr("stroke", "#efefef")
      .attr("stroke-dasharray", "3 3").attr("opacity", 0.5);
    const right = mx < m.l + iw * 0.8;
    HALO(svg.append("text").attr("x", mx + (right ? 5 : -5)).attr("y", m.t - 3).attr("text-anchor", right ? "start" : "end").text(o.marker.label) as never);
  }

  // hover: crosshair + highlighted points + tooltip
  const cross = svg.append("line").attr("y1", m.t).attr("y2", m.t + ih).attr("stroke", "#efefef").attr("opacity", 0.35).style("display", "none");
  const rings = o.series.map((s) => svg.append("circle").attr("r", 6).attr("fill", "none").attr("stroke", s.color).attr("stroke-width", 2).style("display", "none"));
  const xs = [...new Set(o.series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  const bisect = d3.bisector((v: number) => v).center;
  svg.append("rect").attr("x", m.l).attr("y", m.t).attr("width", iw).attr("height", ih).attr("fill", "transparent").style("cursor", "crosshair")
    .on("mousemove", (ev: MouseEvent) => {
      const r = (svg.node() as SVGSVGElement).getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * W;
      const xv = xs[bisect(xs, x.invert(px))];
      if (xv === undefined) return;
      const hits = o.series.map((s) => s.points.find((p) => p.x === xv) ?? null);
      cross.attr("x1", x(xv)).attr("x2", x(xv)).style("display", null);
      hits.forEach((h, i) => (h ? rings[i].attr("cx", x(xv)).attr("cy", y(clampY(h.y))).style("display", null) : rings[i].style("display", "none")));
      tip.show(ev, o.tip(xv, hits));
    })
    .on("mouseleave", () => { tip.hide(); cross.style("display", "none"); rings.forEach((r) => r.style("display", "none")); });
  return () => { tip.destroy(); host.innerHTML = ""; };
}

export { esc };
