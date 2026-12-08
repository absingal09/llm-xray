// Typed fetch wrappers for every endpoint in PLAN.md §2. FROZEN.
import type * as T from "./types";

export class ApiRequestError extends Error {
  constructor(public status: number, public body: T.ApiError) {
    super(body.error + (body.detail ? `: ${body.detail}` : ""));
  }
}

async function req<R>(method: "GET" | "POST", path: string, body?: unknown, signal?: AbortSignal): Promise<R> {
  const res = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal,
  });
  if (!res.ok) {
    let err: T.ApiError = { error: `HTTP ${res.status}` };
    try { err = await res.json(); } catch { /* non-JSON error */ }
    throw new ApiRequestError(res.status, err);
  }
  return res.json() as Promise<R>;
}

export const api = {
  health: (s?: AbortSignal) => req<T.Health>("GET", "/api/health", undefined, s),
  tokenizers: (s?: AbortSignal) => req<T.TokenizersResponse>("GET", "/api/tokenizers", undefined, s),
  sentences: (s?: AbortSignal) => req<T.SentencesResponse>("GET", "/api/sentences", undefined, s),
  tokenize: (b: T.TokenizeRequest, s?: AbortSignal) => req<T.TokenizeResponse>("POST", "/api/tokenize", b, s),
  compare: (b: T.CompareRequest, s?: AbortSignal) => req<T.CompareResponse>("POST", "/api/tokenize/compare", b, s),
  attention: (b: T.AttentionRequest, s?: AbortSignal) => req<T.AttentionResponse>("POST", "/api/attention", b, s),
  induction: (b: T.InductionRequest, s?: AbortSignal) => req<T.InductionResponse>("POST", "/api/attention/induction", b, s),
  logitLens: (b: T.LogitLensRequest, s?: AbortSignal) => req<T.LogitLensResponse>("POST", "/api/logit-lens", b, s),
  steer: (b: T.SteeringRequest, s?: AbortSignal) => req<T.SteeringResponse>("POST", "/api/steering/generate", b, s),
  sweep: (b: T.SweepRequest, s?: AbortSignal) => req<T.SweepResponse>("POST", "/api/steering/sweep", b, s),
  // Static experiment results written by experiments/eN_.../run.py
  result: <D>(id: "e1" | "e2" | "e3", s?: AbortSignal) =>
    fetch(`/results/${id}.json`, { signal: s }).then((r) => {
      if (!r.ok) throw new ApiRequestError(r.status, { error: `results/${id}.json not found — run the experiment` });
      return r.json() as Promise<T.ExperimentResult<D>>;
    }),
};
