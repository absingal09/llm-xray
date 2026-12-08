// Steering lab (TOOL 04). Activation addition at one layer; compare normal vs steered text and sweep α.
import "./steering.css";
import { api, ApiRequestError } from "../../api/client";
import type { Generation, SteeringResponse, SweepPoint, SweepResponse } from "../../api/types";
import { diverging } from "../../lib/color";
import { esc } from "../../lib/tooltip";
import { fmtAlpha, lineChart, regionsAbove } from "./charts";

const PRESETS: [string, string][] = [["Love", "Hate"], ["Happy", "Sad"], ["Calm", "Angry"]];
const SWEEP_ALPHAS = [-8, -6, -4, -3, -2, -1.5, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8];
const X_TICKS = [-8, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 8];
const BREAKDOWN = 0.4; // repetition share
const NLL_MARGIN = 2.0; // nats above the unsteered baseline = token soup (same rule as E3)
const SWEEP_SAMPLES = 3;
const SWEEP_TOKENS = 30;

export function mount(el: HTMLElement): () => void {
  const layerOpts = Array.from({ length: 12 }, (_, i) => `<option value="${i}"${i === 6 ? " selected" : ""}>L${i} · resid_pre</option>`).join("");
  el.innerHTML = `
  <div class="steer">
  <div style="max-width:1320px">
    <div class="page-head">
      <div><div class="eyebrow">TOOL 04</div><h1>Steering lab</h1>
        <p class="sub">Activation addition: take the residual-stream difference between two prompts at one layer, scale it by α, and add it at every position while the model generates.</p></div>
      <span class="chip">same seed · sampling T = 0.8</span>
    </div>
    <div class="card">
      <div class="controls">
        <div class="field"><label for="st-pos">Steer towards (+)</label><input id="st-pos" class="input" value="Love" maxlength="80"></div>
        <div class="field"><label for="st-neg">Steer away from (−)</label><input id="st-neg" class="input" value="Hate" maxlength="80"></div>
        <div class="field"><label for="st-layer">Layer</label><select id="st-layer" class="select">${layerOpts}</select></div>
        <div class="field"><label for="st-alpha">Strength α <span class="val" id="st-aval">+1.0</span></label>
          <div class="slider"><input id="st-alpha" type="range" min="-8" max="8" step="0.1" value="1"><div class="zero"></div></div>
          <div class="scale"><span>−8</span><span>0</span><span>+8</span></div></div>
      </div>
      <div class="presets"><span>Presets</span>${PRESETS.map(([p, n], i) => `<span class="chip" data-preset="${i}">${p} / ${n}</span>`).join("")}</div>
      <div class="toolbar">
        <input id="st-prompt" class="input" value="I think my neighbour is" maxlength="300" aria-label="Prompt">
        <button id="st-gen" class="btn">Generate both</button>
        <button id="st-sweep" class="btn ghost">Sweep α −8…+8</button>
        <button id="st-cancel" class="btn ghost" style="display:none">Cancel</button>
      </div>
      <div id="st-progress"></div>
    </div>
    <div id="st-error"></div>
    <div class="outputs">
      <div class="card"><div class="card-head"><h2>Normal</h2><span class="chip">α = 0</span></div><div id="st-normal"></div></div>
      <div class="card steered"><div class="card-head"><h2>Steered</h2><span class="chip accent" id="st-steer-chip">—</span></div><div id="st-steered"></div></div>
    </div>
    <div class="grid-2" style="margin-top:16px">
      <div class="card"><div class="card-head"><h2>Sentiment vs strength</h2><span class="meta" id="st-meta1">run a sweep</span></div><div id="st-c1"></div></div>
      <div class="card"><div class="card-head"><h2>Fluency vs strength</h2><span class="meta" id="st-meta2">NLL under the unsteered model</span></div><div id="st-c2"></div></div>
    </div>
    <div class="legend" style="margin-top:12px"><span><i class="swatch" style="background:rgba(220,60,61,.35)"></i>breakdown: NLL &gt; baseline + 2 nats or repetition &gt; 40%</span>
      <span><i class="swatch" style="background:var(--s1)"></i>sentiment (mean ± 1 sd)</span><span><i class="swatch" style="background:var(--s2)"></i>fluency (NLL, lower = more natural)</span></div>
  </div></div>`;

  const $ = <T extends HTMLElement>(id: string) => el.querySelector<T>("#" + id)!;
  const posIn = $<HTMLInputElement>("st-pos"), negIn = $<HTMLInputElement>("st-neg"), layerSel = $<HTMLSelectElement>("st-layer");
  const alphaIn = $<HTMLInputElement>("st-alpha"), promptIn = $<HTMLInputElement>("st-prompt");
  const genBtn = $<HTMLButtonElement>("st-gen"), sweepBtn = $<HTMLButtonElement>("st-sweep"), cancelBtn = $<HTMLButtonElement>("st-cancel");

  let ctrl: AbortController | null = null;
  let gen: { prompt: string; res: SteeringResponse } | null = null;
  let sweep: { res: SweepResponse; n: number } | null = null;
  let chartCleanups: (() => void)[] = [];
  let cancelledByUser = false;

  const alpha = () => parseFloat(alphaIn.value);
  const fmtVal = (a: number) => (a > 0 ? "+" : a < 0 ? "−" : "") + Math.abs(a).toFixed(1);

  function syncSlider() {
    const a = alpha(), p = ((a + 8) / 16) * 100;
    alphaIn.style.setProperty("--lo", Math.min(50, p) + "%");
    alphaIn.style.setProperty("--hi", Math.max(50, p) + "%");
    $("st-aval").textContent = fmtVal(a);
    drawCharts();
  }

  function emptyGen(msg: string) { return `<div class="gen empty">${msg}</div>`; }
  $("st-normal").innerHTML = emptyGen("Type a prompt and press Generate both.");
  $("st-steered").innerHTML = emptyGen("The steered continuation appears here, next to the unsteered one.");

  function card(prompt: string, g: Generation, steered: boolean, base?: Generation): string {
    const s = Math.max(-1, Math.min(1, g.sentiment)), pct = ((s + 1) / 2) * 100;
    const soup = g.nll != null && base?.nll != null && g.nll > base.nll + NLL_MARGIN;
    const broken = g.repetition > BREAKDOWN || soup;
    const why = soup ? `Fluency NLL ${g.nll!.toFixed(2)} vs ${base!.nll!.toFixed(2)} unsteered (more than +2 nats): the text is no longer natural language, so its sentiment score is not meaningful.`
      : "More than 40% of 3-grams are repeats";
    return `<div class="gen"><span class="prompt">${esc(prompt)}</span><span class="new">${esc(g.text)}</span></div>
      <div class="score">Sentiment <div class="meter" title="${s.toFixed(2)}"><i style="left:${pct}%"></i></div>
        <b class="mono" style="color:${diverging(s)}">${s >= 0 ? "+" : "−"}${Math.abs(s).toFixed(2)}</b>
        ${steered && broken ? `<span class="chip warn" title="${esc(why)}">breakdown</span>` : ""}
        <span style="margin-left:auto" class="faint">${g.nll != null ? `NLL ${g.nll.toFixed(2)} · ` : ""}repetition ${(g.repetition * 100).toFixed(0)}%</span></div>`;
  }

  function drawGen() {
    if (!gen) return;
    const r = gen.res;
    $("st-normal").innerHTML = card(gen.prompt, r.normal, false);
    $("st-steered").innerHTML = card(gen.prompt, r.steered, true, r.normal);
    $("st-steer-chip").textContent = `${posIn.dataset.used} − ${negIn.dataset.used} · L${r.layer} · α = ${fmtAlpha(r.alpha)} · ‖v‖ = ${r.vector_norm.toFixed(1)}`;
  }

  function drawCharts() {
    chartCleanups.forEach((c) => c());
    chartCleanups = [];
    const c1 = $("st-c1"), c2 = $("st-c2");
    if (!sweep) {
      const m = `<div class="chart-empty">Press “Sweep α” to run ${SWEEP_ALPHAS.length} strengths × ${SWEEP_SAMPLES} samples. This takes a while on the real model.</div>`;
      c1.innerHTML = m; c2.innerHTML = m;
      return;
    }
    const pts: SweepPoint[] = [...sweep.res.points].sort((a, b) => a.alpha - b.alpha);
    const xd: [number, number] = [pts[0].alpha, pts[pts.length - 1].alpha];
    const base = pts.find((p) => p.alpha === 0)?.nll_mean ?? null;
    const hasNll = base != null && pts.every((p) => p.nll_mean != null);
    const broken = (p: SweepPoint) => p.repetition_mean > BREAKDOWN || (hasNll && p.nll_mean! > base! + NLL_MARGIN);
    const regions = regionsAbove(pts.map((p) => ({ x: p.alpha, y: broken(p) ? 1 : 0 })), 0.5, xd);
    const marker = { x: alpha(), label: `α = ${fmtAlpha(alpha())}` };
    const n = sweep.n;
    $("st-meta1").textContent = `mean of ${n} samples · ±1 sd · layer L${sweep.res.layer}`;
    chartCleanups.push(lineChart(c1, {
      series: [{ name: "Sentiment", color: "#338ced",
        points: pts.map((p) => ({ x: p.alpha, y: p.sentiment_mean, lo: p.sentiment_mean - p.sentiment_sd, hi: p.sentiment_mean + p.sentiment_sd })) }],
      xDomain: xd, yDomain: [-1, 1], yTicks: [-1, -0.5, 0, 0.5, 1], yFmt: (v) => v.toFixed(1), xTitle: "α (steering strength, symlog axis)", xScale: "symlog", xTicks: X_TICKS,
      regions, regionLabel: "breakdown", marker,
      tip: (x, h) => { const p = pts.find((q) => q.alpha === x)!; void h;
        return `<b>α = ${fmtAlpha(x)}</b><br>sentiment ${p.sentiment_mean >= 0 ? "+" : "−"}${Math.abs(p.sentiment_mean).toFixed(2)} ± ${p.sentiment_sd.toFixed(2)} (sd)<br>repetition ${(p.repetition_mean * 100).toFixed(0)}%${hasNll ? ` · NLL ${p.nll_mean!.toFixed(2)}` : ""}${broken(p) ? " · breakdown" : ""}<br><span class="faint">mean of ${n} samples</span>`; },
    }));
    if (hasNll) {
      const top = Math.max(8, Math.ceil(Math.max(...pts.map((p) => p.nll_mean!)) + 0.5));
      $("st-meta2").textContent = `NLL under the unsteered model, nats/token · mean of ${n} samples`;
      chartCleanups.push(lineChart(c2, {
        series: [{ name: "Fluency (NLL)", color: "#e76624", points: pts.map((p) => ({ x: p.alpha, y: p.nll_mean! })) }],
        xDomain: xd, yDomain: [0, top], yTicks: [0, 2, 4, 6, 8].filter((v) => v <= top), yFmt: (v) => String(v),
        xTitle: "α (steering strength, symlog axis)", xScale: "symlog", xTicks: X_TICKS,
        regions, regionLabel: "breakdown", regionLabelBottom: true, marker, hline: { y: base! + NLL_MARGIN, label: "baseline + 2 = breakdown" },
        tip: (x, h) => { const p = pts.find((q) => q.alpha === x)!; void h;
          return `<b>α = ${fmtAlpha(x)}</b><br>NLL ${p.nll_mean!.toFixed(2)} nats/token (baseline ${base!.toFixed(2)})${broken(p) ? " · breakdown" : ""}<br>repetition ${(p.repetition_mean * 100).toFixed(0)}% of 3-grams<br><span class="faint">mean of ${n} samples</span>`; },
      }));
    } else {
      $("st-meta2").textContent = `repeated 3-grams, % · mean of ${n} samples`;
      chartCleanups.push(lineChart(c2, {
        series: [{ name: "Repetition", color: "#e76624", points: pts.map((p) => ({ x: p.alpha, y: p.repetition_mean * 100 })) }],
        xDomain: xd, yDomain: [0, 100], yTicks: [0, 25, 50, 75, 100], yFmt: (v) => v + "%", xTitle: "α (steering strength, symlog axis)", xScale: "symlog", xTicks: X_TICKS,
        regions, regionLabel: "breakdown", regionLabelBottom: true, marker, hline: { y: BREAKDOWN * 100, label: "40% = breakdown" },
        tip: (x, h) => { const p = pts.find((q) => q.alpha === x)!; void h;
          return `<b>α = ${fmtAlpha(x)}</b><br>repetition ${(p.repetition_mean * 100).toFixed(0)}% of 3-grams${hasNll ? ` · NLL ${p.nll_mean!.toFixed(2)}` : ""}${broken(p) ? " · breakdown" : ""}<br>sentiment ${p.sentiment_mean >= 0 ? "+" : "−"}${Math.abs(p.sentiment_mean).toFixed(2)}<br><span class="faint">mean of ${n} samples</span>`; },
      }));
    }
  }

  function setBusy(msg: string | null) {
    const busy = msg !== null;
    genBtn.disabled = sweepBtn.disabled = busy;
    genBtn.textContent = busy && msg!.startsWith("Generating") ? "Running…" : "Generate both";
    sweepBtn.textContent = busy && msg!.startsWith("Sweeping") ? "Running…" : "Sweep α −8…+8";
    cancelBtn.style.display = busy ? "" : "none";
    $("st-progress").innerHTML = busy ? `<div class="progress"><div class="bar"><i></i></div><span>${esc(msg!)}</span></div>` : "";
  }

  function showError(e: unknown) {
    const box = $("st-error");
    if ((e as Error)?.name === "AbortError") {
      box.innerHTML = cancelledByUser ? `<div class="error">Cancelled.</div>` : "";
      return;
    }
    const detail = e instanceof ApiRequestError ? e.message : e instanceof Error ? e.message : String(e);
    const down = !(e instanceof ApiRequestError) || /^HTTP 5\d\d$/.test(e.body.error);
    box.innerHTML = `<div class="error">${down ? "Could not reach the API. Is the backend running?" : "The request failed."}<code>${esc(detail)}</code></div>`;
  }

  function params() {
    return { prompt: promptIn.value, positive: posIn.value.trim() || "Love", negative: negIn.value.trim() || "Hate", layer: parseInt(layerSel.value, 10) };
  }

  async function run<T>(msg: string, fn: (s: AbortSignal) => Promise<T>): Promise<T | null> {
    ctrl?.abort();
    ctrl = new AbortController();
    const mine = ctrl;
    cancelledByUser = false;
    $("st-error").innerHTML = "";
    setBusy(msg);
    try { return await fn(mine.signal); }
    catch (e) { if (ctrl === mine) showError(e); return null; }
    finally { if (ctrl === mine) setBusy(null); }
  }

  genBtn.onclick = async () => {
    const p = params();
    if (!p.prompt.trim()) { $("st-error").innerHTML = `<div class="error">Enter a prompt first.</div>`; return; }
    const res = await run("Generating normal and steered text… a few seconds", (s) => api.steer({ ...p, alpha: alpha(), max_new_tokens: 40, seed: 42 }, s));
    if (res) { posIn.dataset.used = p.positive; negIn.dataset.used = p.negative; gen = { prompt: p.prompt, res }; drawGen(); }
  };
  sweepBtn.onclick = async () => {
    const p = params();
    if (!p.prompt.trim()) { $("st-error").innerHTML = `<div class="error">Enter a prompt first.</div>`; return; }
    const res = await run(`Sweeping ${SWEEP_ALPHAS.length} strengths × ${SWEEP_SAMPLES} samples… this can take a minute`,
      (s) => api.sweep({ ...p, alphas: SWEEP_ALPHAS, n_samples: SWEEP_SAMPLES, max_new_tokens: SWEEP_TOKENS, seed: 0 }, s));
    if (res) { sweep = { res, n: SWEEP_SAMPLES }; drawCharts(); }
  };
  cancelBtn.onclick = () => { cancelledByUser = true; ctrl?.abort(); };

  alphaIn.addEventListener("input", syncSlider);
  alphaIn.addEventListener("dblclick", () => { alphaIn.value = "0"; syncSlider(); });
  const presetEls = [...el.querySelectorAll<HTMLElement>("[data-preset]")];
  const markPreset = () => presetEls.forEach((c) => { const [p, n] = PRESETS[+c.dataset.preset!]; c.classList.toggle("on", posIn.value === p && negIn.value === n); });
  presetEls.forEach((c) => c.addEventListener("click", () => { const [p, n] = PRESETS[+c.dataset.preset!]; posIn.value = p; negIn.value = n; markPreset(); }));
  posIn.addEventListener("input", markPreset); negIn.addEventListener("input", markPreset);
  promptIn.addEventListener("keydown", (e) => { if (e.key === "Enter") genBtn.click(); });
  markPreset();
  syncSlider();

  return () => { ctrl?.abort(); chartCleanups.forEach((c) => c()); };
}
