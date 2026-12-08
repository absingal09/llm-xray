// Tokenizer cost lab (TOOL 01). Owned by subagent B.
import * as d3 from "d3";
import { api } from "../../api/client";
import type { CompareResponse, SentencesResponse, Token, TokenizeResponse, TokenizerInfo } from "../../api/types";
import { TOKENIZER_COLOR, showToken } from "../../lib/color";
import { esc, tooltip } from "../../lib/tooltip";
import "./tokenizer.css";

const CONTEXT = 1024; // GPT-2 context window, for the callout

interface Chip { text: string; tip: string; byte: boolean }

/** Turn API tokens into display chips; consecutive byte-fallback tokens sharing offsets show their character once. */
export function toChips(tokens: Token[], text: string): Chip[] {
  const out: Chip[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.is_byte_fallback) {
      let j = i;
      while (j + 1 < tokens.length && tokens[j + 1].is_byte_fallback && tokens[j + 1].start === t.start && tokens[j + 1].end === t.end) j++;
      const group = tokens.slice(i, j + 1);
      const ch = text.slice(t.start, t.end);
      out.push({
        text: showToken(ch || t.text),
        byte: true,
        tip: `<b>${esc(showToken(ch || t.text))}</b> &nbsp;${group.length} byte${group.length > 1 ? "s" : ""}<br>` +
          `ids ${group.map((g) => g.id).join(", ")}<br>` +
          `<span class="faint">${group.map((g) => esc(g.text)).join(" ")}<br>chars ${t.start}–${t.end}</span>`,
      });
      i = j;
    } else {
      out.push({
        text: showToken(t.text),
        byte: false,
        tip: `<b>${esc(showToken(t.text))}</b><br>id ${t.id}<br><span class="faint">chars ${t.start}–${t.end}</span>`,
      });
    }
  }
  return out;
}

const fmt1 = (n: number) => n.toFixed(1);

export function mount(el: HTMLElement): () => void {
  const ctrl = new AbortController();
  const tip = tooltip();
  const cleanups: (() => void)[] = [];
  const cache = new Map<string, TokenizeResponse>();
  const compareCache = new Map<string, CompareResponse>();

  let tokenizers: TokenizerInfo[] = [];
  let sentences: SentencesResponse | null = null;
  let tokId = "gpt2";
  let setId = "";
  let sentIdx = 0;
  let custom = "";
  let gen = 0; // generation counter: ignore stale responses
  let typingTimer: number | undefined;

  el.innerHTML = `<div class="tk-page">
    <div class="page-head">
      <div><div class="eyebrow">TOOL 01</div><h1>Tokenizer cost lab</h1>
        <p class="sub">One sentence, four languages, three tokenizers. Every coloured chip is one token the model has to pay for.</p></div>
      <div class="seg" id="tk-seg" role="tablist" aria-label="Tokenizer"></div>
    </div>
    <div id="tk-err"></div>
    <div class="toolbar">
      <select class="select" id="tk-set" aria-label="Sentence set"></select>
      <select class="select" id="tk-sent" aria-label="Sentence"></select>
      <input class="input" id="tk-text" placeholder="…or type any text (up to 2000 characters)" maxlength="2000" aria-label="Custom text">
      <button class="btn ghost" id="tk-clear" style="display:none">Back to set</button>
      <span class="legend"><span><span class="swatch" style="background:rgba(51,140,237,.5)"></span>token</span><span><span class="swatch" style="outline:1px dashed #e76624;outline-offset:-1px"></span>raw byte fallback</span></span>
    </div>
    <div class="grid-2" id="tk-langs"></div>
    <div class="tk-grid-bottom" id="tk-bottom">
      <div class="card">
        <div class="card-head"><h2>Tokens per word</h2><div class="legend" id="tk-legend"></div></div>
        <div class="tk-chart" id="tk-bars"></div>
      </div>
      <div class="card">
        <div class="card-head"><h2>Cost vs English</h2><span class="meta" id="tk-cost-meta"></span></div>
        <div id="tk-table"></div>
        <p class="callout" id="tk-callout" style="margin-top:16px; font-size:13px"></p>
      </div>
    </div>
  </div>`;

  const $ = <T extends HTMLElement>(id: string) => el.querySelector<T>("#" + id)!;
  const seg = $("tk-seg"), setSel = $<HTMLSelectElement>("tk-set"), sentSel = $<HTMLSelectElement>("tk-sent");
  const textIn = $<HTMLInputElement>("tk-text"), clearBtn = $("tk-clear"), langsEl = $("tk-langs");
  const errEl = $("tk-err");

  const showError = (what: string, e: unknown) => {
    if (ctrl.signal.aborted) return;
    const msg = e instanceof Error ? e.message : String(e);
    errEl.innerHTML = `<div class="tk-error"><b>${esc(what)}</b><br><span class="faint">Is the API running? Check that the backend (or the stub) is up on the proxied port, then reload.</span><code>${esc(msg)}</code></div>`;
  };
  const clearError = () => { errEl.innerHTML = ""; };
  const availableIds = () => tokenizers.filter((t) => t.available).map((t) => t.id);
  const tokLabel = (id: string) => tokenizers.find((t) => t.id === id)?.label ?? id;
  const curSet = () => sentences!.sets.find((s) => s.id === setId)!;

  // ---------- controls ----------
  function renderSeg() {
    seg.innerHTML = tokenizers.map((t) =>
      `<span role="tab" data-id="${esc(t.id)}" class="${t.id === tokId ? "on" : ""}${t.available ? "" : " disabled"}" ` +
      `aria-selected="${t.id === tokId}" ${t.available ? "" : `aria-disabled="true"`} ` +
      `title="${esc(t.available ? `${t.hf_id} · vocab ${t.vocab_size.toLocaleString()}` : t.note || "Tokenizer unavailable on this machine")}">${esc(t.label)}</span>`).join("");
  }
  seg.addEventListener("click", (e) => {
    const s = (e.target as HTMLElement).closest<HTMLElement>("span[data-id]");
    if (!s || s.classList.contains("disabled") || s.dataset.id === tokId) return;
    tokId = s.dataset.id!;
    renderSeg();
    refreshCards();
  });

  function fillSentenceSelect() {
    const s = curSet();
    sentSel.innerHTML = s.sentences.map((x, i) => `<option value="${i}">${i + 1}. ${esc(x.text.en.length > 46 ? x.text.en.slice(0, 45) + "…" : x.text.en)}</option>`).join("");
    sentSel.value = String(sentIdx);
  }
  setSel.addEventListener("change", () => {
    setId = setSel.value; sentIdx = 0; fillSentenceSelect(); refreshAll();
  });
  sentSel.addEventListener("change", () => { sentIdx = Number(sentSel.value); refreshCards(); });
  textIn.addEventListener("input", () => {
    window.clearTimeout(typingTimer);
    typingTimer = window.setTimeout(() => { custom = textIn.value; refreshCards(); }, 350);
  });
  clearBtn.addEventListener("click", () => { textIn.value = ""; custom = ""; refreshCards(); });
  cleanups.push(() => window.clearTimeout(typingTimer));

  // ---------- language cards ----------
  async function tokenize(text: string): Promise<TokenizeResponse> {
    const hit = cache.get(text);
    if (hit) return hit;
    const r = await api.tokenize({ text, tokenizer_ids: availableIds() }, ctrl.signal);
    cache.set(text, r);
    return r;
  }

  function cardHtml(name: string, tag: string, id: string, extraCls = "") {
    return `<div class="card lang-card is-loading ${extraCls}" id="${id}"><div class="card-head"><h3>${esc(name)}</h3><span class="lang-tag">${esc(tag)}</span></div>
      <div class="tok-text"></div><div class="stats"></div><div class="others"></div></div>`;
  }

  function paintCard(cardId: string, text: string, r: TokenizeResponse) {
    const card = $(cardId);
    const res = r.results.find((x) => x.tokenizer_id === tokId) ?? r.results[0];
    if (!res) return;
    const chips = toChips(res.tokens, text);
    const latin = !/[^\u0000-ɏ]/.test(text);
    const box = card.querySelector<HTMLElement>(".tok-text")!;
    box.classList.toggle("latin", latin);
    box.innerHTML = chips.map((c, i) => `<span class="tok ${i % 2 ? "b" : "a"}${c.byte ? " byte" : ""}" data-i="${i}">${esc(c.text)}</span>`).join("<wbr>");
    box.onmousemove = (e) => {
      const t = (e.target as HTMLElement).closest<HTMLElement>(".tok");
      if (t) tip.show(e, chips[Number(t.dataset.i)].tip); else tip.hide();
    };
    box.onmouseleave = () => tip.hide();
    const nBytes = res.tokens.filter((t) => t.is_byte_fallback).length;
    card.querySelector<HTMLElement>(".stats")!.innerHTML =
      `<span><b>${res.n_tokens}</b>tokens</span><span><b>${r.n_words}</b>words</span><span><b>${fmt1(res.tokens_per_word)}</b>tokens / word</span>` +
      (nBytes ? `<span><b>${nBytes}</b>raw bytes</span>` : "");
    const others = r.results.filter((x) => x.tokenizer_id !== res.tokenizer_id);
    card.querySelector<HTMLElement>(".others")!.innerHTML = others.length
      ? "Same text: " + others.map((x) => `<b>${esc(tokLabel(x.tokenizer_id))}</b> ${x.n_tokens}`).join(" · ") : "";
    card.classList.remove("is-loading");
  }

  async function refreshCards() {
    if (!sentences || !tokenizers.length) return;
    const my = ++gen;
    tip.hide();
    const isCustom = custom.trim().length > 0;
    clearBtn.style.display = isCustom ? "" : "none";
    sentSel.disabled = setSel.disabled = isCustom;
    const jobs: { cardId: string; text: string }[] = [];
    if (isCustom) {
      langsEl.style.gridTemplateColumns = "minmax(0,1fr)";
      langsEl.innerHTML = cardHtml("Custom text", "YOUR INPUT", "tk-card-custom");
      jobs.push({ cardId: "tk-card-custom", text: custom });
    } else {
      langsEl.style.gridTemplateColumns = "";
      const sent = curSet().sentences[sentIdx];
      langsEl.innerHTML = sentences.languages.map((l) => cardHtml(l.name, l.code.toUpperCase(), `tk-card-${l.code}`)).join("");
      sentences.languages.forEach((l) => jobs.push({ cardId: `tk-card-${l.code}`, text: sent.text[l.code] }));
    }
    try {
      await Promise.all(jobs.map(async (j) => {
        const r = await tokenize(j.text);
        if (my === gen && !ctrl.signal.aborted) paintCard(j.cardId, j.text, r);
      }));
      if (my === gen) clearError();
    } catch (e) {
      if (my === gen && !ctrl.signal.aborted) {
        langsEl.innerHTML = `<div class="card tk-empty" style="grid-column:1/-1">Could not tokenize this text.</div>`;
        showError("Tokenizing failed", e);
      }
    }
  }

  // ---------- comparison chart + table ----------
  const barsEl = $("tk-bars"), tableEl = $("tk-table"), calloutEl = $("tk-callout");

  async function refreshCompare() {
    if (!sentences) return;
    const ids = availableIds();
    try {
      let r = compareCache.get(setId);
      if (!r) {
        r = await api.compare({ set_id: setId, tokenizer_ids: ids }, ctrl.signal);
        compareCache.set(setId, r);
      }
      if (setId !== r.set_id) return;
      drawCompare(r);
      clearError();
    } catch (e) {
      if (ctrl.signal.aborted) return;
      barsEl.innerHTML = `<div class="tk-empty">No comparison available.</div>`;
      tableEl.innerHTML = "";
      calloutEl.innerHTML = "";
      showError("Comparison failed", e);
    }
  }

  function drawCompare(r: CompareResponse) {
    const langs = sentences!.languages;
    const toks = tokenizers.filter((t) => t.available);
    const val = (lang: string, tid: string) => r.rows.find((x) => x.language === lang && x.tokenizer_id === tid);
    $("tk-cost-meta").textContent = `total tokens over ${r.n_sentences} sentences`;
    $("tk-legend").innerHTML = toks.map((t) => `<span><span class="swatch" style="background:${TOKENIZER_COLOR[t.id] ?? "var(--s4)"}"></span>${esc(t.label)}</span>`).join("");

    // grouped bars
    const W = 640, H = 300, m = { l: 40, r: 10, t: 22, b: 30 }, iw = W - m.l - m.r, ih = H - m.t - m.b;
    const all = r.rows.map((x) => x.tokens_per_word);
    const maxV = Math.max(...all, 1);
    const y = d3.scaleLinear().domain([0, maxV]).nice(5).range([ih, 0]);
    const x0 = d3.scaleBand<string>().domain(langs.map((l) => l.code)).range([0, iw]).paddingInner(0.28).paddingOuter(0.14);
    const x1 = d3.scaleBand<string>().domain(toks.map((t) => t.id)).range([0, x0.bandwidth()]).paddingInner(2 / Math.max(1, x0.bandwidth() / toks.length));
    const maxRow = r.rows.reduce((a, b) => (b.tokens_per_word > a.tokens_per_word ? b : a));
    let s = "";
    y.ticks(5).forEach((v) => {
      s += `<line x1="${m.l}" x2="${W - m.r}" y1="${m.t + y(v)}" y2="${m.t + y(v)}" stroke="var(--grid)"/><text x="${m.l - 8}" y="${m.t + y(v) + 4}" text-anchor="end">${v}</text>`;
    });
    s += `<text x="0" y="10" text-anchor="start" style="font-size:10px">tokens/word</text>`;
    langs.forEach((l) => {
      toks.forEach((t) => {
        const row = val(l.code, t.id);
        if (!row) return;
        const bx = m.l + x0(l.code)! + x1(t.id)!, bw = x1.bandwidth();
        const top = m.t + y(row.tokens_per_word), base = m.t + ih, rr = Math.min(4, bw / 2, base - top);
        const isMax = row === maxRow;
        s += `<path class="bar" data-l="${esc(l.code)}" data-t="${esc(t.id)}" d="M${bx},${base} V${top + rr} Q${bx},${top} ${bx + rr},${top} H${bx + bw - rr} Q${bx + bw},${top} ${bx + bw},${top + rr} V${base}Z" fill="${TOKENIZER_COLOR[t.id] ?? "var(--s4)"}"/>`;
        if (isMax) s += `<text class="lab" x="${bx + bw / 2}" y="${top - 6}" text-anchor="middle">${fmt1(row.tokens_per_word)}</text>`;
      });
      s += `<text x="${m.l + x0(l.code)! + x0.bandwidth() / 2}" y="${H - 8}" text-anchor="middle">${esc(l.name)}</text>`;
    });
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${m.t + ih}" y2="${m.t + ih}" stroke="var(--axis)"/>`;
    barsEl.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Tokens per word by language and tokenizer">${s}</svg>`;
    const svg = barsEl.querySelector("svg")!;
    svg.addEventListener("mousemove", (e) => {
      const b = (e.target as Element).closest<SVGElement>(".bar");
      svg.querySelectorAll(".bar.hot").forEach((n) => n.classList.remove("hot"));
      if (!b) { tip.hide(); svg.classList.remove("hovering"); return; }
      b.classList.add("hot"); svg.classList.add("hovering");
      const row = val(b.dataset.l!, b.dataset.t!)!;
      const lname = langs.find((l) => l.code === row.language)!.name;
      const rel = row.language === "en" ? "baseline" : `${fmt1(row.ratio_vs_en)}× English`;
      tip.show(e, `<b>${esc(lname)} · ${esc(tokLabel(row.tokenizer_id))}</b><br>${fmt1(row.tokens_per_word)} tokens/word<br><span class="faint">${rel} · ${row.n_tokens} tokens / ${row.n_words} words</span>`);
    });
    svg.addEventListener("mouseleave", () => { tip.hide(); svg.classList.remove("hovering"); svg.querySelectorAll(".bar.hot").forEach((n) => n.classList.remove("hot")); });

    // table
    tableEl.innerHTML = `<table class="data"><thead><tr><th>Language</th>${toks.map((t) => `<th class="num">${esc(t.label)}</th>`).join("")}</tr></thead><tbody>` +
      langs.map((l) => `<tr><td>${esc(l.name)}</td>${toks.map((t) => {
        const row = val(l.code, t.id);
        return `<td class="num">${row ? (l.code === "en" ? "1.00×" : `${fmt1(row.ratio_vs_en)}×`) : "–"}</td>`;
      }).join("")}</tr>`).join("") + `</tbody></table>`;

    // callout, computed from the data: worst language for the first tokenizer vs the best tokenizer for it
    const first = toks.find((t) => t.id === "gpt2") ?? toks[0];
    const nonEn = langs.filter((l) => l.code !== "en");
    const worst = nonEn.map((l) => val(l.code, first.id)).filter((x): x is NonNullable<typeof x> => !!x)
      .reduce((a, b) => (b.ratio_vs_en > a.ratio_vs_en ? b : a));
    const wl = langs.find((l) => l.code === worst.language)!.name;
    const best = toks.map((t) => val(worst.language, t.id)).filter((x): x is NonNullable<typeof x> => !!x)
      .reduce((a, b) => (b.ratio_vs_en < a.ratio_vs_en ? b : a));
    const sameTok = best.tokenizer_id === first.id;
    calloutEl.innerHTML = `<b>Read it as a price tag.</b> With ${esc(first.label)}'s tokenizer, a ${esc(wl)} user fills the ${CONTEXT.toLocaleString()}-token context window <b>${fmt1(worst.ratio_vs_en)}×</b> faster than an English user saying the same thing` +
      (sameTok ? "." : `; with ${esc(tokLabel(best.tokenizer_id))} the premium drops to ${fmt1(best.ratio_vs_en)}×.`);
  }

  function refreshAll() { refreshCards(); refreshCompare(); }

  // ---------- boot ----------
  Promise.all([api.tokenizers(ctrl.signal), api.sentences(ctrl.signal)]).then(([tk, se]) => {
    if (ctrl.signal.aborted) return;
    tokenizers = tk.tokenizers; sentences = se;
    tokId = tokenizers.find((t) => t.available)?.id ?? tokenizers[0]?.id ?? "gpt2";
    setId = se.sets[0].id;
    setSel.innerHTML = se.sets.map((s) => `<option value="${esc(s.id)}">Sentence set: ${esc(s.label)}</option>`).join("");
    renderSeg();
    fillSentenceSelect();
    refreshAll();
  }, (e) => {
    showError("Could not load tokenizers and sentences", e);
    langsEl.innerHTML = `<div class="card tk-empty" style="grid-column:1/-1">Nothing to show until the API responds.</div>`;
    $("tk-bottom").style.display = "none";
  });

  return () => {
    ctrl.abort();
    cleanups.forEach((c) => c());
    tip.destroy();
    el.innerHTML = "";
  };
}
