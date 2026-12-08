// Attention head explorer (TOOL 02): 12x12 grid of mini attention maps, enlarged head, induction detector.
import "./attention.css";
import { api, ApiRequestError } from "../../api/client";
import type { AttentionResponse, InductionResponse } from "../../api/types";
import { MASKED, SEQ_GRADIENT, seq, seqRGB, showToken } from "../../lib/color";
import { esc, tooltip } from "../../lib/tooltip";

const DEFAULT_PROMPT = "When Mary and John went to the store, John gave a drink to";
const THRESHOLD = 0.4;
const NL = 12, NH = 12;
type Mode = "prompt" | "induction";
interface Sel { l: number; h: number }

export function mount(el: HTMLElement): () => void {
  const prevMax = el.style.maxWidth;
  el.style.maxWidth = "1320px";
  const tip = tooltip();
  const aborts: Record<string, AbortController | undefined> = {};
  const cleanups: (() => void)[] = [];

  let mode: Mode = "prompt";
  let prompt = DEFAULT_PROMPT;
  let seed = 0;
  let data: AttentionResponse | null = null;
  let dataLabel = "";
  let ind: InductionResponse | null = null;
  let sel: Sel = { l: 5, h: 5 };
  let running = false, detecting = false;
  let error: { title: string; detail: string } | null = null;
  let indError: { title: string; detail: string } | null = null;

  el.innerHTML = `<div class="att">
    <div class="page-head">
      <div><div class="eyebrow">TOOL 02</div><h1>Attention head explorer</h1>
        <p class="sub">Every one of GPT-2 small's 144 heads on your prompt. Rows are layers, columns are heads. Click a head to enlarge it.</p></div>
      <div class="seg" id="modes"><span data-m="prompt" class="on">Your prompt</span><span data-m="induction">Induction test</span></div>
    </div>
    <div class="toolbar" id="toolbar"></div>
    <div class="layout">
      <div class="card">
        <div class="card-head"><h2>12 layers × 12 heads</h2><span class="meta" id="gmeta"></span></div>
        <div id="gerr"></div>
        <div class="hgrid" id="hgrid" tabindex="0" aria-label="Attention heads grid. Use arrow keys to move the selection."></div>
        <div class="scale-row">0<div class="scale" style="background:${SEQ_GRADIENT}"></div>1 · attention weight (sqrt scale)</div>
      </div>
      <div class="stack">
        <div class="card" id="bigcard"></div>
        <div class="card" id="indcard"></div>
      </div>
    </div>
  </div>`;
  const $ = <T extends HTMLElement>(s: string) => el.querySelector<T>(s)!;
  const toolbar = $("#toolbar"), hgrid = $("#hgrid"), gmeta = $("#gmeta"), gerr = $("#gerr");
  const bigcard = $("#bigcard"), indcard = $("#indcard");

  // ---------- grid of mini heatmaps (built once) ----------
  const canvases: HTMLCanvasElement[][] = [];
  hgrid.insertAdjacentHTML("beforeend", "<div></div>" + Array.from({ length: NH }, (_, h) => `<div class="lab">H${h}</div>`).join(""));
  for (let l = 0; l < NL; l++) {
    hgrid.insertAdjacentHTML("beforeend", `<div class="lab">L${l}</div>`);
    canvases.push([]);
    for (let h = 0; h < NH; h++) {
      const c = document.createElement("canvas");
      c.dataset.l = String(l); c.dataset.h = String(h);
      canvases[l].push(c);
      hgrid.appendChild(c);
    }
  }
  const scoreOf = (l: number, h: number) => (ind ? ind.scores[l]?.[h] ?? null : null);
  const isInd = (l: number, h: number) => { const s = scoreOf(l, h); return s !== null && s >= (ind?.threshold ?? THRESHOLD); };

  function paintMap(c: HTMLCanvasElement, M: number[][], n: number) {
    if (c.width !== n) { c.width = n; c.height = n; }
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(n, n);
    const m = [14, 14, 14];
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const o = (i * n + j) * 4;
      const col = j > i ? m : seqRGB(Math.sqrt(M[i][j]));
      img.data[o] = col[0]; img.data[o + 1] = col[1]; img.data[o + 2] = col[2]; img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
  void MASKED; // masked colour is #0e0e0e = [14,14,14] above

  function paintGrid() {
    for (let l = 0; l < NL; l++) for (let h = 0; h < NH; h++) {
      const c = canvases[l][h];
      if (data) paintMap(c, data.patterns[l][h], data.tokens.length);
      c.classList.toggle("ind", isInd(l, h));
      c.classList.toggle("sel", l === sel.l && h === sel.h);
    }
    gmeta.textContent = data ? `${data.tokens.length} tokens · causal mask · ${dataLabel}` : "no data yet";
  }

  hgrid.addEventListener("mousemove", (e) => {
    const c = e.target as HTMLElement;
    if (!(c instanceof HTMLCanvasElement) || c.dataset.l === undefined) { tip.hide(); return; }
    const l = +c.dataset.l, h = +c.dataset.h!, s = scoreOf(l, h);
    tip.show(e, `<b>L${l}H${h}</b>` + (s !== null ? `<br>induction score ${s.toFixed(3)}${isInd(l, h) ? " · induction head" : ""}` : `<br><span class="faint">click to enlarge</span>`));
  });
  hgrid.addEventListener("mouseleave", () => tip.hide());
  hgrid.addEventListener("click", (e) => {
    const c = e.target as HTMLElement;
    if (c instanceof HTMLCanvasElement && c.dataset.l !== undefined) select(+c.dataset.l, +c.dataset.h!);
  });

  const onKey = (e: KeyboardEvent) => {
    const t = e.target as HTMLElement | null;
    if (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return;
    const d: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    const m = d[e.key];
    if (!m || e.altKey || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    select(Math.max(0, Math.min(NL - 1, sel.l + m[0])), Math.max(0, Math.min(NH - 1, sel.h + m[1])));
  };
  window.addEventListener("keydown", onKey);
  cleanups.push(() => window.removeEventListener("keydown", onKey));

  function select(l: number, h: number) {
    sel = { l, h };
    for (let a = 0; a < NL; a++) for (let b = 0; b < NH; b++) canvases[a][b].classList.toggle("sel", a === l && b === h);
    paintScoreSel();
    renderBig();
  }

  // ---------- enlarged head ----------
  function headMeta(): string {
    const s = scoreOf(sel.l, sel.h);
    if (s === null) return "Run “Detect induction heads” to score this head";
    return isInd(sel.l, sel.h) ? `Induction head · score ${s.toFixed(2)}` : `Induction score ${s.toFixed(2)} (below ${ind!.threshold})`;
  }
  function renderBig() {
    if (!data) {
      bigcard.innerHTML = `<div class="card-head"><h2>Layer ${sel.l} · Head ${sel.h}</h2></div><div class="empty">${running ? "Running…" : "Type a prompt and press Run"}</div>`;
      return;
    }
    const n = data.tokens.length, M = data.patterns[sel.l][sel.h];
    bigcard.innerHTML = `<div class="card-head"><div><h2>Layer ${sel.l} · Head ${sel.h}</h2><span class="meta">${esc(headMeta())}</span></div><span class="chip accent">query ↓ · key →</span></div>
      <div class="xlabs" id="xl"></div>
      <div class="big-wrap"><div class="ylabs" id="yl"></div><div class="bigbox"><canvas id="bigc"></canvas><div class="cursor" id="cur"></div></div></div>`;
    const canvas = bigcard.querySelector<HTMLCanvasElement>("#bigc")!;
    paintMap(canvas, M, n);
    const step = Math.max(1, Math.ceil(11 / (Math.max(canvas.clientWidth, 300) / n)));
    const labs = data.tokens.map((t, i) => `<div title="${esc(showToken(t))}" style="${i % step ? "visibility:hidden" : ""}">${esc(showToken(t))}</div>`).join("");
    const xl = bigcard.querySelector<HTMLElement>("#xl")!;
    xl.style.gridTemplateColumns = `repeat(${n}, 1fr)`;
    xl.innerHTML = labs;
    bigcard.querySelector("#yl")!.innerHTML = labs;
    const cur = bigcard.querySelector<HTMLElement>("#cur")!;
    canvas.addEventListener("mousemove", (e) => {
      const r = canvas.getBoundingClientRect();
      const j = Math.floor(((e.clientX - r.left) / r.width) * n), i = Math.floor(((e.clientY - r.top) / r.height) * n);
      if (i < 0 || j < 0 || i >= n || j >= n) { tip.hide(); cur.style.display = "none"; return; }
      cur.style.display = "block";
      cur.style.left = `${(j / n) * 100}%`; cur.style.top = `${(i / n) * 100}%`;
      cur.style.width = `${100 / n}%`; cur.style.height = `${100 / n}%`;
      if (j > i) { tip.show(e, `<b>${esc(JSON.stringify(data!.tokens[i]))} → ${esc(JSON.stringify(data!.tokens[j]))}</b><br><span class="faint">masked (future token)</span>`); return; }
      tip.show(e, `<b>${esc(JSON.stringify(data!.tokens[i]))} → ${esc(JSON.stringify(data!.tokens[j]))}</b><br>weight ${M[i][j].toFixed(3)} · query ${i}, key ${j}`);
    });
    canvas.addEventListener("mouseleave", () => { tip.hide(); cur.style.display = "none"; });
  }

  // ---------- induction scores card ----------
  function renderInd() {
    const head = `<div class="card-head"><h2>Induction scores</h2><span class="meta">${ind ? `${ind.seq_len} random tokens × 2 · ${ind.n_batches} batches` : "50 random tokens × 2 · 32 batches"}</span></div>`;
    if (detecting) {
      indcard.innerHTML = head + `<div class="progress"><i></i></div><div class="empty">Scoring all 144 heads on 32 random sequences… this can take a few seconds.</div>`;
      return;
    }
    const err = indError ? `<div class="error"><b>${esc(indError.title)}</b><code>${esc(indError.detail)}</code></div>` : "";
    if (!ind) {
      indcard.innerHTML = head + err + `<div class="empty">Press “Detect induction heads” to score every head.<br>Induction score = mean attention to the token after the previous occurrence of the current token, on a repeated random sequence.</div>`;
      return;
    }
    let cells = "<div></div>" + Array.from({ length: NH }, (_, h) => `<div>${h}</div>`).join("");
    for (let l = 0; l < NL; l++) {
      cells += `<div>L${l}</div>`;
      for (let h = 0; h < NH; h++) {
        const v = ind.scores[l][h];
        cells += `<div class="cell${isInd(l, h) ? " ind" : ""}${l === sel.l && h === sel.h ? " sel" : ""}" data-l="${l}" data-h="${h}" style="background:${seq(v)}"></div>`;
      }
    }
    const top = ind.induction_heads.map((x) => `<button data-l="${x.layer}" data-h="${x.head}">L${x.layer}H${x.head} ${x.score.toFixed(2)}</button>`).join("");
    indcard.innerHTML = head + err + `<div class="score-grid" id="sg">${cells}</div>
      <div class="scale-row"><span>0</span><div class="scale" style="background:${SEQ_GRADIENT}"></div><span>1 · induction score (linear)</span></div>
      <p class="top-heads">${ind.induction_heads.length ? `Top heads (score ≥ ${ind.threshold}): ${top}` : `No head reaches ${ind.threshold}.`}</p>`;
    const sg = indcard.querySelector<HTMLElement>("#sg")!;
    sg.addEventListener("mousemove", (e) => {
      const c = (e.target as HTMLElement).closest<HTMLElement>(".cell");
      if (!c) { tip.hide(); return; }
      const l = +c.dataset.l!, h = +c.dataset.h!;
      tip.show(e, `<b>L${l}H${h}</b><br>induction score ${ind!.scores[l][h].toFixed(3)}${isInd(l, h) ? " · induction head" : ""}`);
    });
    sg.addEventListener("mouseleave", () => tip.hide());
    sg.addEventListener("click", (e) => {
      const c = (e.target as HTMLElement).closest<HTMLElement>(".cell");
      if (c) select(+c.dataset.l!, +c.dataset.h!);
    });
    indcard.querySelectorAll<HTMLElement>(".top-heads button").forEach((b) => b.addEventListener("click", () => select(+b.dataset.l!, +b.dataset.h!)));
  }
  function paintScoreSel() {
    indcard.querySelectorAll<HTMLElement>(".cell").forEach((c) => c.classList.toggle("sel", +c.dataset.l! === sel.l && +c.dataset.h! === sel.h));
  }

  // ---------- toolbar ----------
  function renderToolbar() {
    const runLabel = running ? "Running…" : "Run";
    const left = mode === "prompt"
      ? `<input class="input" id="prompt" value="${esc(prompt)}" maxlength="400" spellcheck="false" aria-label="Prompt">`
      : `<div class="fixed-note">BOS + 20 random tokens, repeated twice · seed ${seed}</div><button class="btn ghost" id="newrand">New random</button>`;
    toolbar.innerHTML = `${left}<button class="btn" id="run" ${running ? "disabled" : ""}>${runLabel}</button>
      <button class="btn ghost" id="detect" ${detecting ? "disabled" : ""}>${detecting ? "Detecting…" : "Detect induction heads"}</button>
      <span class="legend"><span><span class="swatch ringsw"></span>induction head (score ≥ ${THRESHOLD})</span></span>`;
    const inp = toolbar.querySelector<HTMLInputElement>("#prompt");
    inp?.addEventListener("input", () => { prompt = inp.value; });
    inp?.addEventListener("keydown", (e) => { if (e.key === "Enter") run(); });
    toolbar.querySelector("#run")!.addEventListener("click", run);
    toolbar.querySelector("#detect")!.addEventListener("click", detect);
    toolbar.querySelector("#newrand")?.addEventListener("click", () => { seed = Math.floor(Math.random() * 100000); run(); });
  }
  $("#modes").addEventListener("click", (e) => {
    const m = (e.target as HTMLElement).dataset.m as Mode | undefined;
    if (!m || m === mode) return;
    mode = m;
    el.querySelectorAll<HTMLElement>("#modes span").forEach((s) => s.classList.toggle("on", s.dataset.m === mode));
    renderToolbar();
    run();
  });

  // ---------- API calls ----------
  const errInfo = (e: unknown) => {
    if (e instanceof ApiRequestError) return { title: e.status === 400 ? "The API rejected this input." : e.status >= 500 ? "The backend failed or is not running." : "Request failed.", detail: `${e.body.error}${e.body.detail ? "\n" + e.body.detail : ""}` };
    return { title: "Could not reach the API. Is the backend running?", detail: String((e as Error)?.message ?? e) };
  };
  function renderErr() {
    gerr.innerHTML = error ? `<div class="error"><b>${esc(error.title)}</b><code>${esc(error.detail)}</code></div>` : "";
  }

  async function run() {
    aborts.run?.abort();
    const ctrl = (aborts.run = new AbortController());
    const body = mode === "prompt" ? { prompt: prompt.trim() } : { random_repeat: { seq_len: 20, seed } };
    if (mode === "prompt" && !body.prompt) { error = { title: "Type a prompt first.", detail: "The prompt is empty." }; renderErr(); return; }
    running = true; error = null; renderErr(); renderToolbar();
    gmeta.textContent = "Running…";
    try {
      const r = await api.attention(body, ctrl.signal);
      if (ctrl.signal.aborted) return;
      data = r;
      dataLabel = mode === "prompt" ? "your prompt" : `random repeat, seed ${seed}`;
    } catch (e) {
      if (ctrl.signal.aborted) return;
      error = errInfo(e);
    }
    running = false;
    renderToolbar(); renderErr(); paintGrid(); renderBig();
  }

  async function detect() {
    aborts.detect?.abort();
    const ctrl = (aborts.detect = new AbortController());
    detecting = true; indError = null; renderToolbar(); renderInd();
    try {
      const r = await api.induction({ seq_len: 50, n_batches: 32, seed: 0, threshold: THRESHOLD }, ctrl.signal);
      if (ctrl.signal.aborted) return;
      ind = r;
      if (r.induction_heads.length) sel = { l: r.induction_heads[0].layer, h: r.induction_heads[0].head };
    } catch (e) {
      if (ctrl.signal.aborted) return;
      indError = errInfo(e);
    }
    detecting = false;
    renderToolbar(); renderInd(); paintGrid(); renderBig();
  }

  renderToolbar(); renderInd(); renderBig(); paintGrid();
  run();

  return () => {
    Object.values(aborts).forEach((a) => a?.abort());
    cleanups.forEach((c) => c());
    tip.destroy();
    el.style.maxWidth = prevMax;
  };
}
