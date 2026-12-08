// API contract — source of truth (PLAN.md §2). FROZEN: change requests go in your NOTES.md.
// Python mirror: backend/app/schemas.py

export interface ApiError { error: string; detail?: string | null }

export interface Health {
  status: "ok"; stub: boolean; model: string; device: string;
  n_layers: number; n_heads: number; d_model: number; n_ctx: number;
}

// ---------- tokenizer lab ----------
export type TokenizerId = "gpt2" | "qwen2.5" | "sarvam-1" | (string & {});
export type LangCode = "en" | "hi" | "ta" | "bn" | (string & {});

export interface TokenizerInfo { id: TokenizerId; label: string; hf_id: string; vocab_size: number; available: boolean; note?: string | null }
export interface TokenizersResponse { tokenizers: TokenizerInfo[] }

export interface Language { code: LangCode; name: string }
export interface Sentence { id: string; text: Record<LangCode, string> }
export interface SentenceSet { id: string; label: string; sentences: Sentence[] }
export interface SentencesResponse { languages: Language[]; sets: SentenceSet[] }

export interface TokenizeRequest { text: string; tokenizer_ids: TokenizerId[] }
export interface Token { id: number; text: string; start: number; end: number; is_byte_fallback: boolean }
export interface TokenizeResult { tokenizer_id: TokenizerId; n_tokens: number; tokens_per_word: number; tokens: Token[] }
export interface TokenizeResponse { text: string; n_words: number; results: TokenizeResult[] }

export interface CompareRequest { set_id: string; tokenizer_ids: TokenizerId[] }
export interface CompareRow { language: LangCode; tokenizer_id: TokenizerId; n_tokens: number; n_words: number; tokens_per_word: number; ratio_vs_en: number }
export interface CompareResponse { set_id: string; n_sentences: number; rows: CompareRow[] }

// ---------- attention ----------
export interface AttentionRequest { prompt?: string; random_repeat?: { seq_len: number; seed: number } }
/** patterns[layer][head][query][key], lower-triangular, rows sum to 1. tokens[0] is BOS. */
export interface AttentionResponse { tokens: string[]; n_layers: number; n_heads: number; patterns: number[][][][] }

export interface InductionRequest { seq_len?: number; n_batches?: number; seed?: number; threshold?: number }
export interface HeadScore { layer: number; head: number; score: number }
export interface InductionResponse { scores: number[][]; threshold: number; induction_heads: HeadScore[]; seq_len: number; n_batches: number }

// ---------- logit lens ----------
export interface LogitLensRequest { prompt: string; top_k?: number; track_token?: string | null }
export interface TokenProb { token: string; id: number; prob: number }
export interface TrackedToken { token: string; id: number; probs: number[][]; warning?: string | null }
/** track: when track_token is null the backend tracks the final layer's top-1 at the last position.
 * layers: 13 labels "embed","L0".."L11" ("Lk" = after block k). top[row][pos][k]. */
export interface LogitLensResponse { tokens: string[]; layers: string[]; top: TokenProb[][][]; track?: TrackedToken | null }

// ---------- steering ----------
export interface SteeringRequest { prompt: string; positive: string; negative: string; layer: number; alpha: number; max_new_tokens?: number; seed?: number }
/** nll: mean per-token NLL (nats) of the continuation under the unsteered model — fluency; breakdown if > normal.nll + 2. */
export interface Generation { text: string; sentiment: number; repetition: number; nll?: number | null }
export interface SteeringResponse { layer: number; alpha: number; vector_norm: number; normal: Generation; steered: Generation }

export interface SweepRequest { prompt: string; positive: string; negative: string; layer: number; alphas: number[]; n_samples?: number; max_new_tokens?: number; seed?: number }
export interface SweepPoint { alpha: number; sentiment_mean: number; sentiment_sd: number; repetition_mean: number; nll_mean?: number | null }
export interface SweepResponse { layer: number; points: SweepPoint[] }

// ---------- experiment results (static /results/eN.json) ----------
export interface ExperimentResult<D = unknown> {
  id: "e1" | "e2" | "e3"; title: string; hypothesis: string; method: string;
  /** Markdown-light: **bold** only. */
  finding: string;
  run_at: string; commit: string; runtime_s: number; data: D;
}
export interface E1Data { tokenizers: { id: TokenizerId; label: string }[]; languages: Language[]; n_sentences: number; rows: CompareRow[]; [k: string]: unknown }
export interface E2Data { seq_len: number; n_batches: number; threshold: number; scores: number[][]; induction_heads: HeadScore[]; per_layer_max: number[]; prev_token_scores: number[][]; [k: string]: unknown }
export interface E3Point { alpha: number; sentiment_mean: number; sentiment_sd: number; repetition_mean: number; breakdown_frac: number }
export interface E3Data { layer: number; positive: string; negative: string; n_prompts: number; n_seeds: number; points: E3Point[];
  breakdown_alpha: { neg: number | null; pos: number | null }; examples: { alpha: number; text: string }[]; [k: string]: unknown }
