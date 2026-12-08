# LLM X-ray — Style guide

Every page and chart in the app follows this file. The approved reference is `mockups/` (open `mockups/gallery.html`); when this file and the mockups disagree, this file wins. The tokens below live in `frontend/src/styles/tokens.css` — **use the CSS variables, never raw hex in tool code.**

## 1. Principles
- **Dark, quiet chrome; the data is the only colour.** Surfaces are near-black greys; colour is reserved for marks, the accent, and status.
- **Readable at a glance.** Every chart has a title, a one-line meta (units / sample size) and a legend or direct label. A reader should get the point without hovering.
- **Real numbers, honestly labelled.** Show units (`tokens / word`, `%`, `α`), sample sizes, and which layer/head/tokenizer a number came from.

## 2. Colour tokens

| Token | Value | Use |
|---|---|---|
| `--page` | `#0b0b0b` | app background, sidebar |
| `--surface-1` | `#141414` | cards |
| `--surface-2` | `#191919` | inputs, chart wells, previews |
| `--surface-3` | `#222222` | selected segment, slider rail, bar tracks |
| `--ink-1` | `#efefef` | primary text, values |
| `--ink-2` | `#9c9c9c` | secondary text, axis labels, legends |
| `--ink-3` | `#6b6b6b` | tertiary text, meta, row/col labels |
| `--grid` | `#303030` | gridlines (hairline) |
| `--axis` | `#474747` | baselines / axis lines, zero markers |
| `--border` | `rgba(255,255,255,.08)` | card borders |
| `--border-strong` | `rgba(255,255,255,.16)` | inputs, hover borders, table header rule |
| `--accent` | `#338ced` | primary buttons, active nav, eyebrow text, focus |
| `--accent-soft` | `rgba(51,140,237,.14)` | active nav bg, accent chips |

**Categorical series (fixed order, never cycled):** `--s1 #338ced` blue · `--s2 #e76624` orange · `--s3 #00a888` aqua · `--s4 #d28e05` yellow.
- Tokenizers are always: **GPT-2 = s1, Qwen2.5 = s2, Sarvam-1 = s3.** A colour follows its entity on every page, including when a filter hides others.
- Max 3 series in any chart where all pairs touch (scatter, overlapping lines). 4 only for bars/legend-separated lines.

**Sequential (magnitude — attention weights, probabilities, scores):** one blue ramp, dark → bright: `#191919 → #0e3d7e → #338ced → #cce3fd`. Use the shared `seq(t)` helper in `frontend/src/lib/color.ts`. For attention/probability apply `seq(Math.sqrt(v))` so small weights stay visible; state this in the legend scale. Always show a gradient legend with its min/max and unit.

**Diverging (sentiment −1…+1):** red `#eb6263` ↔ grey `#383838` ↔ blue `#338ced`. Grey is the neutral midpoint.

**Highlight / flag:** orange `#e76624` 1.5px ring = "detected / notable" (e.g. induction heads). White `#efefef` 2px ring = "selected".

**Status (reserved, always with a label):** good `#0aac23`, warning `#fbb315`, critical `#dc3c3d`. "Breakdown" regions use `rgba(220,60,61,.10)` fill with a `#eb6263` text label.

Text on a coloured fill: `#0b0b0b` when the fill is light (seq value > ~0.45, yellow), otherwise `#efefef`.

## 3. Typography
- **UI:** `--sans` = `"Inter", system-ui, -apple-system, "Segoe UI", sans-serif`. Base 14px / 1.5.
- **Code, tokens, layer/head ids, numbers in tables of model internals:** `--mono` = `"JetBrains Mono", "Cascadia Code", ui-monospace, Consolas, monospace`.
- Scale: h1 26px/650/-0.02em · h2 16px/600 · h3 13px/600 · body 14px · meta 12px · axis labels 11px · grid labels 10px mono.
- Eyebrow above every h1: 12px mono, accent colour, uppercase (`TOOL 01`, `E2 · INDUCTION HEADS`).
- Numbers that align in columns use `font-variant-numeric: tabular-nums`. Hero numbers do not.
- Tokens are displayed with leading spaces shown as `·` (middle dot) and newlines as `↵`.

## 4. Layout
- App shell: 232px fixed sidebar + main column, main padding `28px 40px 60px`, max-width 1240px (1320px for the grid-heavy tools: attention, logit lens, steering).
- Page head: eyebrow → h1 → one-sentence `.sub` (max 680px) on the left; the tool's primary mode switch (segmented control) on the right.
- Toolbar row directly below the head: input(s) → primary button → secondary buttons → legend/chips pushed right. All filters/controls for a page sit in this one row (or one control card for steering).
- Content in **cards** (`--surface-1`, 1px `--border`, radius 10px, padding 18px 20px). Card head: h2 left, 12px `--ink-3` meta right.
- Gaps: 16px between cards; 10px inside toolbars; 4px spacing unit throughout.
- Grids use `minmax(0,1fr)` columns and `min-width:0` children so long token strings wrap instead of overflowing.
- Target width 1440px; must not break at 1280px. No mobile layout required.

## 5. Components (class names from `tokens.css`)
`.card`, `.card-head`, `.btn` (accent) / `.btn.ghost`, `.input` (mono), `.select`, `.seg` + `span.on` (segmented control), `.chip` / `.chip.accent`, `.legend` + `.swatch`, `.tooltip`, `table.data` (+ `.num`), `.callout`, `.stat` (`.label`, `.value`, `.delta`), `.tok` (`.a`/`.b` alternating tint, `.byte` dashed orange outline for byte-fallback tokens).
- Token chips alternate two tints (blue 22% / aqua 22%), never the full categorical palette; join chips with `<wbr>` so they wrap.
- Buttons: 8px radius, 13px/600. Loading state: button disabled + label "Running…"; long jobs (>1s) show an inline progress line in the card head.
- Errors: inline in the card, `--critical` left border, plain-language message + the API error text in mono.
- Empty state: centred `--ink-3` text explaining what to do ("Type a prompt and press Run").

## 6. Charts (D3)
- **Marks:** bars with 4px rounded data-end, square at baseline, 2px gap between grouped bars; lines 2px; point markers r=3.5 with a 2px `--surface-1` ring; uncertainty as a 15% opacity band of the series colour.
- **Axes:** gridlines `--grid` hairline, horizontal only for bar/line charts; baseline `--axis`; tick labels 11px `--ink-2`; no axis box, no tick marks. Start bar axes at 0. **Never use two y-axes** — two measures means two charts side by side (as in the steering lab).
- **Labels:** direct-label the key value(s) only (e.g. the max bar, the last point), in `--ink-1`; never a number on every mark. Legends top-right of the card head for ≥2 series.
- **Heatmaps:** square cells, 2–5px gap for small multiples, causal-masked cells drawn as `#0e0e0e`; row/col labels in 10px mono `--ink-3`. Grids of mini-heatmaps use `<canvas>` with `image-rendering: pixelated`; enlarged views can be SVG/canvas with token labels on both axes (x labels rotated −90°).
- **Interaction (required on every chart):** hover tooltip per mark (bar, cell, point) showing the entity, the exact value with units, and context (e.g. `Tamil · GPT-2 — 7.8 tokens/word — 6.0× English`). Hit areas at least the mark size; cursor pointer on clickable marks. Transitions 150–250ms ease-out; no animation on first paint over 300ms.
- **Reference lines/regions:** dashed `--axis` (`3 3`) with a short 11px label (e.g. `English = 1×`, `first appears · L6`, `α = +6`).
- Responsive: charts use `viewBox` + `width:100%`, re-render on resize.

## 7. Copy
- Sentence case everywhere. Short, concrete, no hype. British/US spelling consistent with the mockups (US is fine).
- Name model internals precisely: `L5H5`, `resid_pre`, `α`, `ln_final`.
- Every Findings section: Hypothesis → Method → Chart → one-paragraph Finding with the headline numbers in **bold**.
