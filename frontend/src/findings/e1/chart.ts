// E1 chart: horizontal grouped bars of token-count ratio vs English, per language and tokenizer.
import { TOKENIZER_COLOR, AXIS, GRID, INK } from "../../lib/color";
import { esc, tooltip } from "../../lib/tooltip";

interface Row { language: string; tokenizer_id: string; n_tokens: number; n_words: number; tokens_per_word: number; ratio_vs_en: number }
interface Set { n_sentences: number; rows: Row[]; byte_fallback_share?: Record<string, number> }
interface E1 {
  tokenizers: { id: string; label: string }[];
  languages: { code: string; name: string }[];
  n_sentences: number; rows: Row[];
  byte_fallback_share?: Record<string, number>;
  flores?: Set;
}

export function renderChart(el: HTMLElement, raw: unknown): () => void {
  const data = raw as E1 | null;
  if (!data || !Array.isArray(data.rows)) {
    el.innerHTML = `<p class="faint">No E1 data.</p>`;
    return () => {};
  }
  const tip = tooltip();
  const sets: { key: string; label: string; set: Set }[] = [
    { key: "own", label: `${data.n_sentences} hand-written`, set: { n_sentences: data.n_sentences, rows: data.rows, byte_fallback_share: data.byte_fallback_share } },
  ];
  if (data.flores) sets.push({ key: "flores", label: `${data.flores.n_sentences} FLORES-200`, set: data.flores });
  let cur = 0;

  el.innerHTML = `<div style="display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:6px">
      <div class="legend">${data.tokenizers.map((t) => `<span><span class="swatch" style="background:${TOKENIZER_COLOR[t.id] ?? "var(--s4)"}"></span>${esc(t.label)}</span>`).join("")}</div>
      ${sets.length > 1 ? `<div class="seg" id="e1-seg">${sets.map((s, i) => `<span data-i="${i}" style="cursor:pointer" class="${i === 0 ? "on" : ""}">${esc(s.label)}</span>`).join("")}</div>` : ""}
    </div>
    <div class="e1-chart"></div>
    <div class="faint" style="font-size:12px; margin-top:4px">Ratio = total tokens in the language ÷ total English tokens, same tokenizer, same sentences. <span class="e1-n"></span></div>`;
  const box = el.querySelector<HTMLElement>(".e1-chart")!;
  const nEl = el.querySelector<HTMLElement>(".e1-n")!;

  function draw() {
    const { set } = sets[cur];
    nEl.textContent = `${set.n_sentences} sentences per language.`;
    const langs = data!.languages, toks = data!.tokenizers;
    const find = (l: string, t: string) => set.rows.find((r) => r.language === l && r.tokenizer_id === t);
    const bh = 18, gap = 2, groupGap = 22, top = 14, left = 76, right = 56, W = 700;
    const groupH = toks.length * bh + (toks.length - 1) * gap;
    const H = top + langs.length * (groupH + groupGap) + 22;
    const iw = W - left - right;
    const maxV = Math.max(2, ...set.rows.map((r) => r.ratio_vs_en));
    const step = maxV > 14 ? 4 : maxV > 7 ? 2 : 1;
    const xmax = Math.ceil(maxV / step) * step;
    const X = (v: number) => left + (v / xmax) * iw;
    const axisY = H - 22;
    let s = "";
    for (let v = 0; v <= xmax; v += step) s += `<line x1="${X(v)}" x2="${X(v)}" y1="0" y2="${axisY}" stroke="${GRID}"/><text x="${X(v)}" y="${H - 6}" text-anchor="middle" style="font:11px var(--sans);fill:${INK[2]}">${v}×</text>`;
    s += `<line x1="${X(0)}" x2="${X(0)}" y1="0" y2="${axisY}" stroke="${AXIS}"/>`;
    s += `<line x1="${X(1)}" x2="${X(1)}" y1="0" y2="${axisY}" stroke="${INK[2]}" stroke-dasharray="3 3"/><text x="${X(1) + 4}" y="9" style="font:11px var(--sans);fill:${INK[2]}">English = 1×</text>`;
    langs.forEach((l, gi) => {
      const y0 = top + gi * (groupH + groupGap) + groupGap / 2;
      s += `<text x="${left - 10}" y="${y0 + groupH / 2 + 4}" text-anchor="end" style="font:12px var(--sans);fill:${INK[1]}">${esc(l.name)}</text>`;
      toks.forEach((t, i) => {
        const r = find(l.code, t.id);
        if (!r) return;
        const y = y0 + i * (bh + gap), w = Math.max(1, X(r.ratio_vs_en) - X(0)), rr = Math.min(4, w, bh / 2);
        s += `<path class="e1-bar" data-l="${esc(l.code)}" data-t="${esc(t.id)}" style="cursor:pointer" fill="${TOKENIZER_COLOR[t.id] ?? "var(--s4)"}" d="M${left},${y} H${left + w - rr} Q${left + w},${y} ${left + w},${y + rr} V${y + bh - rr} Q${left + w},${y + bh} ${left + w - rr},${y + bh} H${left}Z"/>`;
        if (l.code !== "en" && r.ratio_vs_en === Math.max(...toks.map((tt) => find(l.code, tt.id)?.ratio_vs_en ?? 0))) {
          s += `<text x="${left + w + 6}" y="${y + 13}" style="font:11px var(--sans);fill:${INK[1]}">${r.ratio_vs_en.toFixed(1)}×</text>`;
        }
      });
    });
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:760px;display:block" role="img" aria-label="Token cost ratio versus English">${s}</svg>`;
    const svg = box.querySelector("svg")!;
    svg.addEventListener("mousemove", (e) => {
      const b = (e.target as Element).closest<SVGElement>(".e1-bar");
      svg.querySelectorAll<SVGElement>(".e1-bar").forEach((n) => (n.style.opacity = !b || n === b ? "1" : ".55"));
      if (!b) { tip.hide(); return; }
      const r = find(b.dataset.l!, b.dataset.t!)!;
      const ln = langs.find((l) => l.code === r.language)!.name, tn = toks.find((t) => t.id === r.tokenizer_id)!.label;
      const bf = r.tokenizer_id === "gpt2" && set.byte_fallback_share?.[r.language] !== undefined
        ? `<br><span class="faint">${Math.round(100 * set.byte_fallback_share[r.language])}% of GPT-2 tokens are raw byte fragments</span>` : "";
      tip.show(e, `<b>${esc(ln)} · ${esc(tn)}</b><br>${r.language === "en" ? "baseline (1×)" : r.ratio_vs_en.toFixed(1) + "× English"}<br><span class="faint">${r.tokens_per_word.toFixed(1)} tokens/word · ${r.n_tokens} tokens</span>${bf}`);
    });
    svg.addEventListener("mouseleave", () => { tip.hide(); svg.querySelectorAll<SVGElement>(".e1-bar").forEach((n) => (n.style.opacity = "1")); });
  }

  const onSeg = (e: Event) => {
    const s = (e.target as HTMLElement).closest<HTMLElement>("span[data-i]");
    if (!s) return;
    cur = Number(s.dataset.i);
    el.querySelectorAll("#e1-seg span").forEach((n) => n.classList.toggle("on", n === s));
    tip.hide();
    draw();
  };
  const segEl = el.querySelector("#e1-seg");
  segEl?.addEventListener("click", onSeg);
  draw();
  return () => { segEl?.removeEventListener("click", onSeg); tip.destroy(); el.innerHTML = ""; };
}
