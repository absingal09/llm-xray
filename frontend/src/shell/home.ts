// Home page: hero, four tool cards with generated previews, latest findings teasers.
import { api } from "../api/client";
import { esc } from "../lib/tooltip";
import { seq } from "../lib/color";
import "./home.css";

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

function previewAttention(): string {
  const r = rng(3);
  let h = `<div class="pv-grid" style="grid-template-columns:repeat(12,1fr)">`;
  for (let i = 0; i < 48; i++) { const v = r(); h += `<div style="background:${seq(v * v)}"></div>`; }
  return h + "</div>";
}
function previewTokenizer(): string {
  const vals = [[1.3, 1.2, 1.2], [5.9, 2.1, 1.4], [7.8, 3.0, 1.6], [6.6, 2.6, 1.5]], cols = ["var(--s1)", "var(--s2)", "var(--s3)"];
  let s = `<svg viewBox="0 0 300 110" width="100%" height="100%" preserveAspectRatio="xMidYMid meet"><line x1="20" x2="290" y1="100" y2="100" stroke="var(--axis)"/>`;
  vals.forEach((g, gi) => g.forEach((v, i) => { const hh = v * 11; s += `<rect x="${30 + gi * 68 + i * 14}" y="${100 - hh}" width="12" height="${hh}" rx="3" fill="${cols[i]}"/>`; }));
  return s + "</svg>";
}
function previewLens(): string {
  const r = rng(3);
  let l = `<div class="pv-grid" style="grid-template-columns:repeat(8,1fr)">`;
  for (let y = 0; y < 4; y++) for (let x = 0; x < 8; x++) { const v = Math.min(1, y * 0.25 * (x / 7) + r() * 0.15); l += `<div style="background:${seq(v)}"></div>`; }
  return l + "</div>";
}
function previewSteering(): string {
  let p = "M10,90";
  for (let x = 0; x <= 14; x++) { const y = 90 - Math.min(70, x * 7) + (x > 10 ? (x - 10) * 12 : 0); p += ` L${10 + x * 20},${y}`; }
  return `<svg viewBox="0 0 300 110" width="100%" height="100%" preserveAspectRatio="xMidYMid meet"><rect x="230" y="0" width="80" height="110" fill="rgba(220,60,61,.10)"/><path d="${p}" fill="none" stroke="var(--s1)" stroke-width="2"/></svg>`;
}

const TOOLS = [
  { route: "tokenizer", title: "Tokenizer cost lab", pv: previewTokenizer, text: "The same sentence in English, Hindi, Tamil and Bengali through three tokenizers: see who pays more tokens per word." },
  { route: "attention", title: "Attention head explorer", pv: previewAttention, text: "All 144 heads as a grid of heatmaps, with automatic induction-head detection on repeated random tokens." },
  { route: "logit-lens", title: "Logit lens", pv: previewLens, text: "Decode the residual stream at every layer and watch the answer appear, with probabilities." },
  { route: "steering", title: "Steering lab", pv: previewSteering, text: "Build a vector from a contrast pair like \"Love\" − \"Hate\", add it mid-forward-pass, and compare outputs side by side." },
];

const FINDINGS = [
  { id: "e1", label: "E1 · TOKENS" },
  { id: "e2", label: "E2 · INDUCTION" },
  { id: "e3", label: "E3 · STEERING" },
] as const;

/** Headline = first **bold** run of the finding; body = finding without markup. */
function teaser(finding: string): { big: string; body: string } {
  const m = finding.match(/\*\*(.+?)\*\*/);
  return { big: m ? m[1] : "", body: finding.replace(/\*\*/g, "") };
}

export function mount(el: HTMLElement): () => void {
  el.innerHTML = `
  <section class="card hero">
    <div class="eyebrow">GPT-2 SMALL · 124M · TRANSFORMERLENS</div>
    <h1>See what's happening inside a real language model.</h1>
    <p class="sub">Four live instruments that read the activations of GPT-2 small as it runs: what tokens cost, where attention goes, how a prediction forms layer by layer, and how to push the model with a single vector.</p>
    <div class="toolbar" style="margin:22px 0 0">
      <a class="btn" href="#/attention">Open attention explorer</a>
      <a class="btn ghost" href="#/findings">Read the findings →</a>
    </div>
  </section>
  <div class="tools">${TOOLS.map((t) => `
    <a class="card tool" href="#/${t.route}">
      <div class="preview" aria-hidden="true">${t.pv()}</div>
      <h2>${t.title}</h2>
      <p class="muted" style="margin:0">${t.text}</p>
      <span class="go">Open tool →</span>
    </a>`).join("")}</div>
  <div class="card-head" style="margin:30px 0 0"><h2>Latest findings</h2><a class="muted" href="#/findings" style="font-size:12px">All experiments →</a></div>
  <div class="find-row">${FINDINGS.map((f) => `
    <a class="card find" href="#/findings" data-id="${f.id}"><div class="eyebrow">${f.label}</div><div class="big faint">…</div><div class="muted body">Loading…</div></a>`).join("")}</div>`;

  const ctrl = new AbortController();
  FINDINGS.forEach((f) => {
    const card = el.querySelector<HTMLElement>(`.find[data-id="${f.id}"]`)!;
    api.result(f.id, ctrl.signal).then(
      (r) => {
        const t = teaser(r.finding);
        card.querySelector(".big")!.className = "big";
        card.querySelector(".big")!.textContent = t.big || r.title;
        card.querySelector(".body")!.innerHTML = esc(t.body);
      },
      () => {
        if (ctrl.signal.aborted) return;
        card.querySelector(".big")!.textContent = "Not run yet";
        card.querySelector(".body")!.textContent = "Run the experiment script to produce this result.";
      },
    );
  });
  return () => ctrl.abort();
}
