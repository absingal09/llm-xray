// Logit lens: layers x positions grid, tracked-token line chart, final-layer top-5.
import { api, ApiRequestError } from "../../api/client";
import type { LogitLensResponse } from "../../api/types";
import { esc, tooltip } from "../../lib/tooltip";
import { seq, inkOnSeq, showToken, SEQ_GRADIENT, GRID, AXIS } from "../../lib/color";
import "./logit-lens.css";

type Mode = "top1" | "top5" | "track";
const DEFAULT_PROMPT = "Paris is the capital of";
const MODES: [Mode, string][] = [["top1", "Top-1"], ["top5", "Top-5"], ["track", "Track token"]];

const tokLabel = (t: string) => (t === "<|endoftext|>" ? "BOS" : showToken(t));
const pct = (p: number) => (p >= 0.995 ? "100" : p >= 0.1 ? (p * 100).toFixed(0) : (p * 100).toFixed(1)) + "%";
const q = (t: string) => `“${esc(showToken(t))}”`;

export function mount(el: HTMLElement): () => void {
  let mode: Mode = "top1";
  let data: LogitLensResponse | null = null;
  let focus = 0;
  let ctrl: AbortController | null = null;
  let busy = false;
  let error: { msg: string; detail: string } | null = null;
  const tip = tooltip();

  el.innerHTML = `
    <div class="page-head">
      <div><div class="eyebrow">TOOL 03</div><h1>Logit lens</h1>
        <p class="sub">Decode the residual stream after every layer through the final unembedding. Each cell is the model's best guess for the next token at that depth.</p></div>
      <div class="seg" id="ll-seg" role="tablist">${MODES.map(([m, l]) => `<span role="tab" tabindex="0" data-mode="${m}" class="${m === mode ? "on" : ""}">${l}</span>`).join("")}</div>
    </div>
    <div class="toolbar">
      <input class="input" id="ll-prompt" value="${esc(DEFAULT_PROMPT)}" aria-label="Prompt" spellcheck="false">
      <input class="input ll-track" id="ll-trackin" placeholder="track token, e.g.  France" aria-label="Track token (include the leading space)" title="Token to track, including its leading space. Empty = the final layer's top-1 at the last position." spellcheck="false">
      <button class="btn" id="ll-run">Run</button>
      <span class="chip" id="ll-chip" style="display:none"></span>
    </div>
    <div id="ll-err"></div>
    <div class="ll-body">
      <div class="card" id="ll-main"></div>
      <div class="stack">
        <div class="card" id="ll-line"></div>
        <div class="card bars" id="ll-bars"></div>
      </div>
    </div>`;
  const $ = <T extends HTMLElement>(s: string) => el.querySelector<T>(s)!;
  const promptIn = $<HTMLInputElement>("#ll-prompt"), trackIn = $<HTMLInputElement>("#ll-trackin");
  const runBtn = $<HTMLButtonElement>("#ll-run"), chip = $("#ll-chip");

  // ---------- rendering ----------
  function renderAll() {
    tip.hide();
    $("#ll-err").innerHTML = error
      ? `<div class="error-box"><div class="msg">${esc(error.msg)}</div><code>${esc(error.detail)}</code></div>` : "";
    renderGrid(); renderLine(); renderBars();
    const tr = data?.track;
    chip.style.display = tr ? "" : "none";
    if (tr) chip.innerHTML = `tracking <b class="mono" style="color:var(--ink-1);margin-left:4px">“${esc(showToken(tr.token))}”</b>${tr.warning ? ` <span class="ll-warn">· ${esc(tr.warning)}</span>` : ""}`;
  }

  function emptyOrBusy(): string {
    return busy ? `<div class="progress"></div><div class="empty">Running…</div>` : `<div class="empty">Type a prompt and press Run.</div>`;
  }

  function renderGrid() {
    const card = $("#ll-main");
    if (!data) { card.innerHTML = `<div class="card-head"><h2>Top prediction by layer</h2></div>${emptyOrBusy()}`; return; }
    const d = data, n = d.tokens.length, nl = d.layers.length;
    const title = mode === "top5" ? "Top-5 predictions by layer" : mode === "track" ? `P(“${esc(showToken(d.track?.token ?? "?"))}”) by layer` : "Top prediction by layer";
    const colw = mode === "top5" ? 96 : 72;
    let h = `<div class="card-head"><h2>${title}</h2><div class="ll-scale">0%<i style="background:${SEQ_GRADIENT}"></i>100%<span style="margin-left:6px">colour ∝ √p</span></div></div>`;
    if (busy) h = `<div class="progress"></div>` + h;
    h += `<div class="ll-scroll"><div class="lens ${mode === "top5" ? "top5" : ""}" id="ll-grid" style="grid-template-columns:56px repeat(${n}, minmax(${colw}px, 1fr))"><div class="corner"></div>`;
    d.tokens.forEach((t, c) => { h += `<button class="h ${c === focus ? "focus" : ""}" data-c="${c}" title="Focus position ${c}: ${esc(showToken(t))}">${esc(tokLabel(t))}</button>`; });
    for (let r = 0; r < nl; r++) {
      h += `<div class="rl">${esc(d.layers[r])}</div>`;
      for (let c = 0; c < n; c++) {
        const cands = d.top[r][c];
        const cls = `cell ${c === focus ? "focus" : ""} ${c === focus && r === nl - 1 ? "final" : ""}`;
        if (mode === "track") {
          const p = d.track?.probs[r][c] ?? 0;
          h += `<div class="${cls}" data-r="${r}" data-c="${c}" style="background:${seq(Math.sqrt(p))};color:${inkOnSeq(Math.sqrt(p))}"><span class="t">${pct(p)}</span></div>`;
        } else if (mode === "top5") {
          const p0 = cands[0]?.prob ?? 0, s0 = Math.sqrt(p0);
          h += `<div class="${cls}" data-r="${r}" data-c="${c}" style="background:${seq(s0)};color:${inkOnSeq(s0)}">` +
            cands.slice(0, 5).map((k, i) => `<div class="l ${i ? "sub" : ""}"><span>${esc(showToken(k.token))}</span><span>${pct(k.prob)}</span></div>`).join("") + `</div>`;
        } else {
          const k = cands[0], s0 = Math.sqrt(k?.prob ?? 0);
          h += `<div class="${cls}" data-r="${r}" data-c="${c}" style="background:${seq(s0)};color:${inkOnSeq(s0)}"><span class="t">${esc(showToken(k?.token ?? ""))}</span><small>${pct(k?.prob ?? 0)}</small></div>`;
        }
      }
    }
    h += `</div></div><div class="ll-note">Rows: “embed” = token embeddings; “Lk” = residual stream after block k (L11 is the real output). Click a column to focus a position.${mode === "track" && !d.track ? " No tracked token for this run." : ""}</div>`;
    card.innerHTML = h;
  }

  /** Index of the first row where the tracked token is top-1 at `pos`, or -1. */
  function firstTop1(pos: number): number {
    const tr = data?.track;
    if (!data || !tr) return -1;
    return data.top.findIndex((row) => row[pos]?.[0]?.id === tr.id);
  }

  function renderLine() {
    const card = $("#ll-line");
    const tr = data?.track;
    if (!data || !tr) {
      card.innerHTML = `<div class="card-head"><h2>P(tracked token) by layer</h2></div><div class="empty" style="padding:28px 8px">${busy ? "Running…" : "Run a prompt to see how a token's probability grows."}</div>`;
      return;
    }
    const d = data, pos = focus, ys = d.track!.probs.map((row) => row[pos]);
    const W = 400, H = 220, m = { l: 40, r: 14, t: 14, b: 28 }, iw = W - m.l - m.r, ih = H - m.t - m.b;
    const maxP = Math.max(...ys, 0.01);
    const ymax = [0.05, 0.1, 0.25, 0.5, 0.75, 1].find((v) => v >= maxP * 1.05) ?? 1;
    const x = (i: number) => m.l + (i * iw) / (ys.length - 1), y = (v: number) => m.t + ih - (v / ymax) * ih;
    let s = "";
    for (let k = 0; k <= 4; k++) {
      const v = (ymax * k) / 4;
      s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="${k ? GRID : AXIS}"/><text x="${m.l - 6}" y="${y(v) + 4}" text-anchor="end">${+(v * 100).toFixed(1)}%</text>`;
    }
    const pts = ys.map((v, i) => `${x(i)},${y(v)}`);
    s += `<path d="M${pts.join(" L")} L${x(ys.length - 1)},${y(0)} L${x(0)},${y(0)}Z" fill="rgba(51,140,237,.15)"/>`;
    s += `<path d="M${pts.join(" L")}" fill="none" stroke="var(--s1)" stroke-width="2"/>`;
    ys.forEach((_, i) => { if (i % 2 === 0 || i === ys.length - 1) s += `<text x="${x(i)}" y="${H - 8}" text-anchor="middle">${i === 0 ? "emb" : d.layers[i]}</text>`; });
    const ft = firstTop1(pos);
    if (ft >= 0) {
      const lab = `first top-1 · ${d.layers[ft]}`, right = x(ft) > W * 0.6;
      s += `<line x1="${x(ft)}" x2="${x(ft)}" y1="${m.t}" y2="${m.t + ih}" stroke="${AXIS}" stroke-dasharray="3 3"/><text x="${x(ft) + (right ? -6 : 6)}" y="${m.t + 12}" text-anchor="${right ? "end" : "start"}">${esc(lab)}</text>`;
    }
    ys.forEach((v, i) => { s += `<circle cx="${x(i)}" cy="${y(v)}" r="${i === ys.length - 1 ? 4.5 : 3.5}" fill="var(--s1)" stroke="var(--surface-1)" stroke-width="2"/>`; });
    const last = ys.length - 1;
    s += `<text x="${x(last) - 8}" y="${y(ys[last]) - 10}" text-anchor="end" style="fill:var(--ink-1)">${pct(ys[last])}</text>`;
    const cw = iw / (ys.length - 1);
    ys.forEach((_, i) => { s += `<rect class="hit" data-i="${i}" x="${x(i) - cw / 2}" y="${m.t}" width="${cw}" height="${ih}" fill="transparent" style="cursor:pointer"/>`; });
    card.innerHTML = `<div class="card-head"><h2>P(${q(tr.token)}) at position ${pos}</h2><span class="meta">${esc(tokLabel(d.tokens[pos]))} · by layer</span></div>
      <svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Probability of the tracked token by layer">${s}</svg>
      <div class="ll-note">${ft < 0 ? "Never the top-1 prediction at this position." : `Becomes the top-1 prediction at ${esc(d.layers[ft])}.`}${tr.warning ? ` <span class="ll-warn">${esc(tr.warning)}</span>` : ""}</div>`;
    card.querySelectorAll<SVGRectElement>(".hit").forEach((r) => {
      const i = Number(r.dataset.i);
      r.addEventListener("mousemove", (e) => tip.show(e, `<b>${esc(d.layers[i])}</b> · position ${pos}<br>P(${q(tr.token)}) = <b>${(ys[i] * 100).toFixed(2)}%</b>${ft === i ? "<br>first top-1 here" : ""}`));
      r.addEventListener("mouseleave", () => tip.hide());
    });
  }

  function renderBars() {
    const card = $("#ll-bars");
    if (!data) { card.innerHTML = `<div class="card-head"><h2>Final layer · top 5</h2></div><div class="empty" style="padding:28px 8px">${busy ? "Running…" : "—"}</div>`; return; }
    const d = data, last = d.top.length - 1, list = d.top[last][focus] ?? [], tid = d.track?.id;
    card.innerHTML = `<div class="card-head"><h2>Final layer · top 5</h2><span class="meta">position ${focus} · after ln_final</span></div>` +
      list.map((k) => `<div class="row ${k.id === tid ? "tracked" : ""}"><span class="mono name" title="${esc(showToken(k.token))}">${esc(showToken(k.token))}</span><div class="track"><div class="fill" style="width:${Math.max(0.5, k.prob * 100)}%"></div></div><span class="mono pct">${pct(k.prob)}</span></div>`).join("") +
      `<div class="ll-note">Predicts the token after “${esc(showToken(d.tokens[focus]))}”.</div>`;
  }

  // ---------- data ----------
  async function run() {
    ctrl?.abort();
    const c = (ctrl = new AbortController());
    const prompt = promptIn.value, tt = trackIn.value;
    if (!prompt.trim()) return;
    busy = true; error = null; runBtn.disabled = true; runBtn.textContent = "Running…";
    renderAll();
    try {
      let res = await api.logitLens({ prompt, top_k: 5, track_token: tt ? tt : null }, c.signal);
      if (!res.track) {
        // default tracked token = final layer's top-1 at the last position
        const auto = res.top[res.top.length - 1][res.tokens.length - 1]?.[0]?.token;
        if (auto) { try { res = await api.logitLens({ prompt, top_k: 5, track_token: auto }, c.signal); } catch (e) { if (c.signal.aborted) return; } }
      }
      data = res; focus = res.tokens.length - 1;
    } catch (e) {
      if (c.signal.aborted) return;
      data = null;
      error = e instanceof ApiRequestError && !(e.status >= 500 && /^HTTP \d+$/.test(e.body.error))
        ? { msg: "The API rejected this request.", detail: e.message }
        : { msg: "Could not reach the API. Is the backend running?", detail: String((e as Error)?.message ?? e) };
    }
    busy = false; runBtn.disabled = false; runBtn.textContent = "Run";
    renderAll();
  }

  // ---------- events ----------
  const on = <K extends keyof HTMLElementEventMap>(t: HTMLElement, ev: K, fn: (e: HTMLElementEventMap[K]) => void) => { t.addEventListener(ev, fn as EventListener); return () => t.removeEventListener(ev, fn as EventListener); };
  const offs: (() => void)[] = [];
  const setMode = (m: Mode) => {
    mode = m;
    el.querySelectorAll<HTMLElement>("#ll-seg span").forEach((s) => s.classList.toggle("on", s.dataset.mode === m));
    renderGrid();
  };
  offs.push(on($("#ll-seg"), "click", (e) => { const s = (e.target as HTMLElement).closest<HTMLElement>("[data-mode]"); if (s) setMode(s.dataset.mode as Mode); }));
  offs.push(on($("#ll-seg"), "keydown", (e) => { const s = (e.target as HTMLElement).closest<HTMLElement>("[data-mode]"); if (s && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); setMode(s.dataset.mode as Mode); } }));
  offs.push(on(runBtn, "click", run));
  [promptIn, trackIn].forEach((i) => offs.push(on(i, "keydown", (e) => { if (e.key === "Enter") run(); })));

  const gridCard = $("#ll-main");
  const cellOf = (e: Event) => (e.target as HTMLElement).closest<HTMLElement>(".cell");
  offs.push(on(gridCard, "mousemove", (e) => {
    const c = cellOf(e);
    if (!c || !data) { tip.hide(); return; }
    const r = Number(c.dataset.r), p = Number(c.dataset.c), d = data;
    const rows = d.top[r][p].map((k, i) => `<div style="display:flex;justify-content:space-between;gap:14px;${k.id === d.track?.id ? "color:var(--ink-1)" : ""}"><span class="mono">${i + 1}. ${esc(showToken(k.token))}</span><span class="mono">${(k.prob * 100).toFixed(2)}%</span></div>`).join("");
    const trk = d.track ? `<div style="margin-top:4px;border-top:1px solid var(--border);padding-top:4px">P(${q(d.track.token)}) = <b>${(d.track.probs[r][p] * 100).toFixed(2)}%</b></div>` : "";
    tip.show(e, `<b>${esc(d.layers[r])}</b> · position ${p} “${esc(showToken(d.tokens[p]))}”<div style="margin:4px 0 2px;color:var(--ink-3)">top 5 next-token guesses</div>${rows}${trk}`);
  }));
  offs.push(on(gridCard, "mouseleave", () => tip.hide()));
  offs.push(on(gridCard, "click", (e) => {
    const t = e.target as HTMLElement;
    const hd = t.closest<HTMLElement>(".h"), ce = cellOf(e);
    const c = hd ? Number(hd.dataset.c) : ce ? Number(ce.dataset.c) : -1;
    if (c >= 0 && c !== focus) { focus = c; renderGrid(); renderLine(); renderBars(); }
  }));

  renderAll();
  run();
  return () => { ctrl?.abort(); tip.destroy(); offs.forEach((f) => f()); };
}
