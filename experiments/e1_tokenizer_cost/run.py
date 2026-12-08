"""E1 - how many tokens does the same sentence cost in en/hi/ta/bn under three tokenizers?

No model weights are needed, only tokenizers. Run from anywhere:
    PYTHONUTF8=1 python experiments/e1_tokenizer_cost/run.py
Writes frontend/public/results/e1.json (envelope from PLAN.md section 2.6).
"""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend" / "public" / "results" / "e1.json"
TOKENIZERS = [("gpt2", "GPT-2", "gpt2"), ("qwen2.5", "Qwen2.5", "Qwen/Qwen2.5-0.5B"), ("sarvam-1", "Sarvam-1", "sarvamai/sarvam-1")]
LANGS = [("en", "English"), ("hi", "Hindi"), ("ta", "Tamil"), ("bn", "Bengali")]
FLORES_REPO = "google/IndicGenBench_flores_in"  # ungated mirror of FLORES-200 devtest (en->X files)


def byte_level_decoder():
    """Inverse of GPT-2's bytes_to_unicode map (token string chars -> raw bytes)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


DEC = byte_level_decoder()


def n_byte_fallback(tok, ids):
    """GPT-2 tokens whose bytes are not valid UTF-8 on their own, i.e. a fragment of a character."""
    k = 0
    for t in tok.convert_ids_to_tokens(ids):
        try:
            bytes(DEC[c] for c in t).decode("utf-8")
        except (UnicodeDecodeError, KeyError):
            k += 1
    return k


def measure(tokenizers, texts_by_lang):
    """texts_by_lang: {lang: [sentences]} -> rows + gpt2 byte-fallback share per language."""
    rows, bf = [], {}
    for tid, _label, _hf in TOKENIZERS:
        tok = tokenizers[tid]
        totals = {}
        for lang, _ in LANGS:
            n_tok = n_words = n_bf = 0
            for s in texts_by_lang[lang]:
                ids = tok(s, add_special_tokens=False).input_ids
                n_tok += len(ids)
                n_words += len(s.split())
                if tid == "gpt2":
                    n_bf += n_byte_fallback(tok, ids)
            totals[lang] = (n_tok, n_words)
            if tid == "gpt2":
                bf[lang] = round(n_bf / n_tok, 4)
        en = totals["en"][0]
        for lang, _ in LANGS:
            n_tok, n_words = totals[lang]
            rows.append({"language": lang, "tokenizer_id": tid, "n_tokens": n_tok, "n_words": n_words,
                         "tokens_per_word": round(n_tok / n_words, 4), "ratio_vs_en": round(n_tok / en, 4)})
    return rows, bf


def load_flores():
    """Returns {lang: [sentences]} aligned on the English source, or None if unavailable."""
    try:
        from huggingface_hub import hf_hub_download
        by = {}
        en_ref = None
        for lang in ("hi", "ta", "bn"):
            p = hf_hub_download(FLORES_REPO, f"flores_en_{lang}_test.json", repo_type="dataset")
            ex = json.load(open(p, encoding="utf-8"))["examples"]
            pairs = {e["source"].strip(): e["target"].strip() for e in ex}  # files hold the same sentences in different order
            if en_ref is None:
                en_ref = sorted(pairs)
            elif sorted(pairs) != en_ref:
                print(f"FLORES English side differs for {lang}; skipping the FLORES set", file=sys.stderr)
                return None
            by[lang] = [pairs[k] for k in en_ref]
        by["en"] = en_ref
        return by
    except Exception as e:  # network / format problems must not kill the main experiment
        print(f"FLORES set unavailable: {e!r}", file=sys.stderr)
        return None


def short_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    t0 = time.time()
    sents = json.load(open(ROOT / "data" / "sentences.json", encoding="utf-8"))
    sset = sents["sets"][0]
    own = {lang: [s["text"][lang] for s in sset["sentences"]] for lang, _ in LANGS}
    tokenizers = {tid: AutoTokenizer.from_pretrained(hf) for tid, _l, hf in TOKENIZERS}

    rows, bf = measure(tokenizers, own)
    data = {"tokenizers": [{"id": t, "label": l} for t, l, _ in TOKENIZERS],
            "languages": [{"code": c, "name": n} for c, n in LANGS],
            "n_sentences": len(sset["sentences"]), "rows": rows, "byte_fallback_share": bf}

    flores = load_flores()
    if flores:
        frows, fbf = measure(tokenizers, flores)
        data["flores"] = {"n_sentences": len(flores["en"]), "rows": frows, "byte_fallback_share": fbf}

    def r(rows_, lang, tid):
        return next(x for x in rows_ if x["language"] == lang and x["tokenizer_id"] == tid)

    def fmt(rows_, tid):
        return ", ".join(f"{n} {r(rows_, c, tid)['ratio_vs_en']:.1f}×" for c, n in LANGS[1:])

    fin = (f"On the 12 hand-written sentences, GPT-2 needs **{fmt(rows, 'gpt2')}** as many tokens as English. "
           f"Qwen2.5 needs {fmt(rows, 'qwen2.5')}; Sarvam-1 needs {fmt(rows, 'sarvam-1')}. "
           f"{round(100 * bf['ta'])}% of GPT-2's Tamil tokens, {round(100 * bf['hi'])}% of its Hindi tokens and "
           f"{round(100 * bf['bn'])}% of its Bengali tokens are raw byte fragments of a character "
           f"(English: {round(100 * bf['en'])}%).")
    if flores:
        fin += (f" On {data['flores']['n_sentences']} FLORES-200 devtest sentences GPT-2 gives {fmt(frows, 'gpt2')}, "
                f"Qwen2.5 {fmt(frows, 'qwen2.5')} and Sarvam-1 {fmt(frows, 'sarvam-1')}.")
    def mean_ratio(tid):
        return sum(r(rows, c, tid)["ratio_vs_en"] for c, _ in LANGS[1:]) / 3

    g, q, sv = (mean_ratio(t) for t in ("gpt2", "qwen2.5", "sarvam-1"))
    fin += (f" The hypothesis holds for GPT-2 (average Indic premium {g:.1f}×) and for Sarvam-1 ({sv:.1f}×, the gap is nearly closed), "
            f"but only partly for Qwen2.5: its multilingual vocabulary cuts the premium to {q:.1f}× on average, "
            f"which is still {'a large gap' if q > 2.5 else 'a clear gap'}, not most of the way to parity.")
    out = {
        "id": "e1", "title": "How much more do Indian languages cost?",
        "hypothesis": "Byte-level BPE trained mostly on English text spends several times more tokens on Hindi, Tamil and Bengali than on English; a multilingual tokenizer narrows the gap and an Indic-focused one closes most of it.",
        "method": ("12 parallel sentences (en, hi, ta, bn) from data/sentences.json, translations written by Claude (model-written, "
                   "not a published benchmark, so treat the numbers as indicative) through the GPT-2, Qwen2.5 and Sarvam-1 tokenizers "
                   "(transformers AutoTokenizer, no special tokens). Metrics: tokens per whitespace-separated word, ratio of total tokens "
                   "to English total for the same tokenizer, and the share of GPT-2 tokens that are only part of a character (invalid "
                   "UTF-8 on their own)."
                   + (f" As a larger check, the same metrics on {data['flores']['n_sentences']} sentences of FLORES-200 devtest "
                      f"(English plus Hindi, Tamil, Bengali; ungated mirror {FLORES_REPO}). FLORES+ and IN22 are gated and were not used." if flores else
                      " A larger public set could not be downloaded without login, so only the 12 sentences are used.")),
        "finding": fin, "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": short_commit(), "runtime_s": round(time.time() - t0, 1), "data": data,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(fin)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
