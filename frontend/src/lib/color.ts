// Shared colour helpers (STYLE.md §2). FROZEN.

/** Categorical series colours, fixed order. */
export const SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05"] as const;

/** Fixed colour per tokenizer, everywhere in the app. */
export const TOKENIZER_COLOR: Record<string, string> = {
  gpt2: SERIES[0],
  "qwen2.5": SERIES[1],
  "sarvam-1": SERIES[2],
};

export const INK = { 1: "#efefef", 2: "#9c9c9c", 3: "#6b6b6b" } as const;
export const GRID = "#303030";
export const AXIS = "#474747";
export const FLAG = "#e76624"; // "detected / notable" ring
export const SELECT = "#efefef"; // "selected" ring
export const MASKED = "#0e0e0e"; // causal-masked heatmap cell
export const BREAKDOWN_FILL = "rgba(220,60,61,.10)";
export const BREAKDOWN_TEXT = "#eb6263";

const STOPS: [number, [number, number, number]][] = [
  [0, [25, 25, 25]],
  [0.33, [14, 61, 126]],
  [0.75, [51, 140, 237]],
  [1, [204, 227, 253]],
];

/** Sequential blue ramp, t in [0,1] → rgb triple. */
export function seqRGB(t: number): [number, number, number] {
  t = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  for (let i = 1; i < STOPS.length; i++) {
    const [t1, c1] = STOPS[i];
    const [t0, c0] = STOPS[i - 1];
    if (t <= t1) {
      const k = (t - t0) / (t1 - t0);
      return [0, 1, 2].map((j) => Math.round(c0[j] + (c1[j] - c0[j]) * k)) as [number, number, number];
    }
  }
  return STOPS[STOPS.length - 1][1];
}

/** Sequential blue ramp as a CSS colour. For attention/probabilities use seq(Math.sqrt(v)). */
export function seq(t: number): string {
  const [r, g, b] = seqRGB(t);
  return `rgb(${r},${g},${b})`;
}

/** Text colour to use on top of seq(t). */
export function inkOnSeq(t: number): string {
  return t > 0.68 ? "#0b0b0b" : "#efefef";
}

/** Diverging sentiment colour, v in [-1,1]: red ↔ grey ↔ blue. */
export function diverging(v: number): string {
  v = Math.max(-1, Math.min(1, v));
  const mid = [56, 56, 56], neg = [235, 98, 99], pos = [51, 140, 237];
  const end = v < 0 ? neg : pos, k = Math.abs(v);
  const c = mid.map((m, i) => Math.round(m + (end[i] - m) * k));
  return `rgb(${c.join(",")})`;
}

/** CSS gradient string for a sequential legend bar. */
export const SEQ_GRADIENT = "linear-gradient(90deg, rgb(25,25,25), rgb(14,61,126), rgb(51,140,237), rgb(204,227,253))";

/** Display a token: leading/inner spaces as middle dot, newlines as ↵. */
export function showToken(t: string): string {
  return t.replace(/ /g, "·").replace(/\n/g, "↵");
}
