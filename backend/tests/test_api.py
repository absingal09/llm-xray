import math

import pytest
import torch

from app import schemas as S
from app import model as M
from app.services import logit_lens as LL

TOKS = ["gpt2", "qwen2.5", "sarvam-1"]


def test_health(timed):
    r = timed("health", "get", "/api/health")
    assert r.status_code == 200
    h = S.Health(**r.json())
    assert not h.stub and h.n_layers == 12 and h.n_heads == 12 and h.d_model == 768 and h.n_ctx == 1024
    print("device", h.device)


def test_tokenizers_and_sentences(timed):
    r = timed("tokenizers", "get", "/api/tokenizers")
    assert r.status_code == 200
    t = S.TokenizersResponse(**r.json())
    assert [x.id for x in t.tokenizers] == TOKS
    assert all(x.available for x in t.tokenizers), t
    print({x.id: x.vocab_size for x in t.tokenizers})
    r = timed("sentences", "get", "/api/sentences")
    assert r.status_code == 200
    s = S.SentencesResponse(**r.json())
    assert s.sets[0].id == "everyday" and len(s.languages) == 4


def test_tokenize_english(timed):
    r = timed("tokenize", "post", "/api/tokenize", json={"text": "The quick brown fox", "tokenizer_ids": TOKS})
    assert r.status_code == 200
    d = S.TokenizeResponse(**r.json())
    assert d.n_words == 4
    g = d.results[0]
    assert g.tokenizer_id == "gpt2" and [t.text for t in g.tokens] == ["The", " quick", " brown", " fox"]
    assert [(t.start, t.end) for t in g.tokens] == [(0, 3), (3, 9), (9, 15), (15, 19)]
    assert g.tokens_per_word == 1.0 and not any(t.is_byte_fallback for t in g.tokens)


def test_tokenize_tamil_byte_fallback():
    from fastapi.testclient import TestClient
    from app.main import app
    text = "வணக்கம் உலகம்"
    c = TestClient(app)
    d = S.TokenizeResponse(**c.post("/api/tokenize", json={"text": text, "tokenizer_ids": TOKS}).json())
    gpt = d.results[0]
    assert any(t.is_byte_fallback for t in gpt.tokens)
    for t in gpt.tokens:
        assert 0 <= t.start <= t.end <= len(text)
        if t.is_byte_fallback:
            assert "\\x" in t.text
    assert gpt.n_tokens > d.results[2].n_tokens  # Sarvam is far cheaper than GPT-2 on Tamil
    for r in d.results:
        assert all(0 <= t.start < t.end <= len(text) for t in r.tokens)


def test_tokenize_errors(client):
    r = client.post("/api/tokenize", json={"text": "hi", "tokenizer_ids": ["nope"]})
    assert r.status_code == 400 and "error" in r.json()
    r = client.post("/api/tokenize", json={"text": "x" * 2001, "tokenizer_ids": ["gpt2"]})
    assert r.status_code == 422
    r = client.post("/api/tokenize/compare", json={"set_id": "zzz", "tokenizer_ids": ["gpt2"]})
    assert r.status_code == 404


def test_compare(timed):
    r = timed("tokenize_compare", "post", "/api/tokenize/compare", json={"set_id": "everyday", "tokenizer_ids": TOKS})
    assert r.status_code == 200
    d = S.CompareResponse(**r.json())
    assert d.n_sentences == 12 and len(d.rows) == 12
    for row in d.rows:
        if row.language == "en":
            assert row.ratio_vs_en == 1.0
    print("COMPARE")
    for row in d.rows:
        print(f"  {row.tokenizer_id:9s} {row.language} tokens={row.n_tokens:5d} words={row.n_words:4d} "
              f"tpw={row.tokens_per_word:.3f} ratio={row.ratio_vs_en:.3f}")


def test_attention_prompt(timed):
    r = timed("attention", "post", "/api/attention", json={"prompt": "When Mary and John went to the store, John gave a drink to"})
    assert r.status_code == 200
    d = S.AttentionResponse(**r.json())
    n = len(d.tokens)
    assert d.tokens[0] == "<|endoftext|>" and d.n_layers == 12 and d.n_heads == 12
    p = torch.tensor(d.patterns)
    assert p.shape == (12, 12, n, n)
    assert torch.allclose(p.sum(-1), torch.ones(12, 12, n), atol=5e-3)
    assert float(torch.triu(p, diagonal=1).abs().max()) == 0.0  # causal


def test_attention_random_repeat():
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    a = c.post("/api/attention", json={"random_repeat": {"seq_len": 20, "seed": 0}}).json()
    assert len(a["tokens"]) == 41 and a["tokens"][1:21] == a["tokens"][21:]
    b = c.post("/api/attention", json={"random_repeat": {"seq_len": 20, "seed": 0}}).json()
    assert a["tokens"] == b["tokens"]


def test_attention_errors(client):
    long = " word" * 70
    assert client.post("/api/attention", json={"prompt": long}).status_code == 400
    assert client.post("/api/attention", json={"prompt": " word" * 64}).status_code == 200  # exactly 64 tokens
    assert client.post("/api/attention", json={}).status_code == 400
    assert client.post("/api/logit-lens", json={"prompt": long}).status_code == 400


def test_induction(timed):
    r = timed("induction", "post", "/api/attention/induction",
              json={"seq_len": 50, "n_batches": 32, "seed": 0, "threshold": 0.4})
    assert r.status_code == 200
    d = S.InductionResponse(**r.json())
    assert len(d.scores) == 12 and len(d.scores[0]) == 12
    assert len(d.induction_heads) >= 1, "no induction head >= 0.4"
    assert d.induction_heads == sorted(d.induction_heads, key=lambda h: -h.score)
    print("INDUCTION HEADS", [(h.layer, h.head, h.score) for h in d.induction_heads])


def test_induction_matches_cached_reference():
    """Cross-check the hook-based scorer against a plain run_with_cache computation."""
    from fastapi.testclient import TestClient
    from app.main import app
    L, B = 20, 3
    d = TestClient(app).post("/api/attention/induction", json={"seq_len": L, "n_batches": B, "seed": 5}).json()
    model = M.get_model()
    g = torch.Generator().manual_seed(5)
    r = torch.randint(1000, 30000, (B, L), generator=g)
    toks = torch.cat([torch.full((B, 1), model.tokenizer.bos_token_id), r, r], 1).to(model.cfg.device)
    with torch.inference_mode(), M.LOCK:
        _, cache = model.run_with_cache(toks, names_filter=lambda n: n.endswith("hook_pattern"))
    for (l, h) in [(5, 5), (5, 1), (0, 0), (7, 10)]:
        pat = cache[f"blocks.{l}.attn.hook_pattern"][:, h]
        ref = torch.stack([pat[:, i, i - L + 1] for i in range(L + 1, 2 * L + 1)], 1).mean().item()
        assert abs(ref - d["scores"][l][h]) < 1e-3


def test_logit_lens(timed):
    r = timed("logit_lens", "post", "/api/logit-lens",
              json={"prompt": "The Eiffel Tower is in the city of", "top_k": 5, "track_token": " Paris"})
    assert r.status_code == 200
    d = S.LogitLensResponse(**r.json())
    P = len(d.tokens)
    assert d.layers == ["embed"] + [f"L{i}" for i in range(12)] and len(d.top) == 13
    assert len(d.top[0]) == P and len(d.top[0][0]) == 5
    assert d.track and d.track.id == 6342 and d.track.warning is None
    assert len(d.track.probs) == 13 and len(d.track.probs[0]) == P
    # last row equals the model's real output
    model = M.get_model()
    with torch.inference_mode(), M.LOCK:
        toks = model.to_tokens("The Eiffel Tower is in the city of")
        real = torch.softmax(model(toks)[0].float(), -1)
        real_top = real.topk(5, -1)
    for pos in range(P):
        ids = [t.id for t in d.top[12][pos]]
        assert ids == real_top.indices[pos].tolist()
        for t, p in zip(d.top[12][pos], real_top.values[pos].tolist()):
            assert abs(t.prob - p) < 1e-3
    assert abs(d.track.probs[12][-1] - float(real[-1, 6342])) < 1e-3
    print("LOGIT LENS final top", [(t.token, t.prob) for t in d.top[12][-1]], "Paris", d.track.probs[12][-1])
    # multi-token tracking warns
    r = timed("logit_lens_multi", "post", "/api/logit-lens", json={"prompt": "Hello", "track_token": " Eiffel Tower"})
    assert r.json()["track"]["warning"]


def test_steering_deterministic_and_alpha0(timed):
    body = {"prompt": "I think that this movie is", "positive": "Love", "negative": "Hate", "layer": 6,
            "alpha": 6.0, "max_new_tokens": 30, "seed": 42}
    a = timed("steering_generate", "post", "/api/steering/generate", json=body)
    assert a.status_code == 200
    a = a.json()
    S.SteeringResponse(**a)
    b = timed("steering_generate_2", "post", "/api/steering/generate", json=body).json()
    assert a == b
    assert a["normal"]["text"] != a["steered"]["text"]
    assert a["vector_norm"] > 0
    z = timed("steering_generate_alpha0", "post", "/api/steering/generate", json={**body, "alpha": 0.0}).json()
    assert z["normal"] == z["steered"]
    assert z["normal"] == a["normal"]  # normal output does not depend on alpha
    print("STEER", a)


def test_steering_errors(client):
    base = {"prompt": "Hello", "layer": 6, "alpha": 1.0}
    assert client.post("/api/steering/generate", json={**base, "layer": 12}).status_code == 422
    assert client.post("/api/steering/generate", json={**base, "alpha": 31}).status_code == 422
    assert client.post("/api/steering/generate", json={**base, "prompt": "  "}).status_code == 400
    assert client.post("/api/steering/generate", json={**base, "prompt": "word " * 990}).status_code == 400


def test_sweep(timed):
    body = {"prompt": "I think that this movie is", "layer": 6, "alphas": [-8, 0, 8], "n_samples": 3,
            "max_new_tokens": 20, "seed": 0}
    r = timed("steering_sweep_3alphas_x3", "post", "/api/steering/sweep", json=body)
    assert r.status_code == 200
    d = S.SweepResponse(**r.json())
    assert [p.alpha for p in d.points] == [-8, 0, 8]
    assert all(-1 <= p.sentiment_mean <= 1 and 0 <= p.repetition_mean <= 1 for p in d.points)
    print("SWEEP", d.points)


def test_repetition_metric():
    from app.services.steering import repetition
    assert repetition([1, 2]) == 0.0
    assert repetition([1, 2, 3, 4]) == 0.0
    assert math.isclose(repetition([1, 1, 1, 1, 1]), 1 - 1 / 3)


# ---- added at merge (Phase 3) ----
def test_logit_lens_default_track(client):
    r = client.post("/api/logit-lens", json={"prompt": "Paris is the capital of", "top_k": 3})
    assert r.status_code == 200
    d = r.json()
    assert d["track"] is not None
    assert d["track"]["id"] == d["top"][-1][-1][0]["id"]  # final-layer top-1 at the last position
    assert len(d["track"]["probs"]) == 13


def test_steering_nll_flags_gibberish(client):
    base = {"prompt": "I think my neighbour is", "positive": "Love", "negative": "Hate", "layer": 6,
            "max_new_tokens": 30, "seed": 1}
    calm = client.post("/api/steering/generate", json={**base, "alpha": 0.0}).json()
    wild = client.post("/api/steering/generate", json={**base, "alpha": -8.0}).json()
    assert calm["normal"]["nll"] is not None and calm["steered"]["nll"] == calm["normal"]["nll"]
    # strong steering produces text the unsteered model finds far less likely
    assert wild["steered"]["nll"] > wild["normal"]["nll"] + 2.0, (wild["steered"], wild["normal"])


def test_batched_sweep_matches_single_generation(client):
    """generate_batch row i must equal generate_ids with the same alpha and seed (rows are independent)."""
    from app import model as M
    from app.services import steering as B
    m = M.get_model()
    toks = m.to_tokens("I think my neighbour is")
    vec = B.steering_vector(m, "Love", "Hate", 6)
    with M.LOCK:
        batch = B.generate_batch(m, toks, vec, [0.0, 0.5, -1.5], [3, 4, 5], 6, 12)
        single = [B.generate_ids(m, toks, vec, a, 6, 12, s) for a, s in [(0.0, 3), (0.5, 4), (-1.5, 5)]]
    assert batch == single


def test_oom_returns_503():
    """CUDA OOM must surface as a clear 503, not a bare 500 (shared 4 GB GPU)."""
    import asyncio
    from app.main import unhandled_error
    r = asyncio.run(unhandled_error(None, RuntimeError("CUDA out of memory. Tried to allocate 20 MiB")))
    assert r.status_code == 503 and b"GPU is out of memory" in r.body
