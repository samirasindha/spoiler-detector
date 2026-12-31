"""
Spoiler Detector, phase 5: zero-shot LLM vs our small fine-tuned models.
POST-TEST ANALYSIS for our models (saved test scores reused); LLM scored once
on a fixed sample (results/llm_sample.json: book-split TEST, seed 0,
150 reviews with a spoiler + 150 without). Same sentences for every model.
LLM setup (fixed before running): book title + numbered sentences, 0 to 100
per sentence, structured JSON, temperature 0, zero-shot. Answers cached in
results/llm_cache_<model>.jsonl.

Usage
  python llm_compare.py --backend ollama --limit 5          (timing test, free)
  python llm_compare.py --backend ollama --time-minilm      (full run, free)
  python llm_compare.py --dry-run                           (fake answers)
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

SPLIT = "book"
N_EACH = 150
SEED = 0
N_BOOT = 1000
MODELS = ["svm", "han", "minilm", "minilm_blurb", "minilm_blurb_shuffled"]

PROMPT = """You are helping a reader avoid spoilers in book reviews on Goodreads.
Book: {title}

Below are the sentences of one review, numbered. For EACH sentence, give a number
from 0 to 100: how likely it is that the sentence reveals a spoiler, meaning an
important plot event, twist, ending, death or similar that a reader would not
want to know before reading the book. General opinions, praise, writing style
and the basic setup are not spoilers.

Return only a JSON list of {n} integers, one per sentence, in order.

{sentences}"""


def load_test(split):
    revs = []
    with open("data/subset_reviews.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r[f"split_{split}"] == "test":
                revs.append(r)
    return revs


def get_sample(revs, n_each):
    path = Path("results/llm_sample.json")
    if path.exists():
        return json.load(open(path))["review_index"]
    with_sp = [i for i, r in enumerate(revs) if any(l for l, _ in r["review_sentences"])]
    without = [i for i, r in enumerate(revs) if not any(l for l, _ in r["review_sentences"])]
    rng = random.Random(SEED)
    sample = sorted(rng.sample(with_sp, n_each) + rng.sample(without, n_each))
    Path("results").mkdir(exist_ok=True)
    json.dump({"split": SPLIT, "seed": SEED, "n_each": n_each, "review_index": sample},
              open(path, "w"), indent=2)
    return sample


def parse_scores(text, n):
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", text, re.S)
        obj = json.loads(m.group(0))
    vals = obj["scores"] if isinstance(obj, dict) else obj
    vals = [float(v) for v in vals]
    if len(vals) != n:
        raise ValueError(f"expected {n} scores, got {len(vals)}")
    return vals


def ask_gemini(client, model, prompt, n):
    from google.genai import types
    t0 = time.time()
    resp = client.models.generate_content(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json",
                                           response_schema=list[int], temperature=0))
    latency = time.time() - t0
    u = resp.usage_metadata
    usage = {"in": u.prompt_token_count or 0, "out": u.candidates_token_count or 0,
             "think": getattr(u, "thoughts_token_count", 0) or 0}
    return parse_scores(resp.text, n), usage, latency


OLLAMA_SCHEMA = {"type": "object", "required": ["scores"],
                 "properties": {"scores": {"type": "array",
                                           "items": {"type": "integer", "minimum": 0, "maximum": 100}}}}


def ask_ollama(url, model, prompt, n):
    import requests
    t0 = time.time()
    r = requests.post(f"{url}/api/chat", timeout=600, json={
        "model": model, "stream": False, "think": False, "format": {**OLLAMA_SCHEMA, "properties": {"scores": {**OLLAMA_SCHEMA["properties"]["scores"], "minItems": n, "maxItems": n}}},
        "options": {"temperature": 0, "num_ctx": 4096},
        "messages": [{"role": "user", "content": prompt +
                      '\n\nAnswer as JSON: {"scores": [one integer per sentence]}'}]})
    r.raise_for_status()
    d = r.json()
    usage = {"in": d.get("prompt_eval_count", 0), "out": d.get("eval_count", 0), "think": 0}
    return parse_scores(d["message"]["content"], n), usage, time.time() - t0


def fake_answer(sents, rng):
    time.sleep(0.01)
    return ([min(100, max(0, 60 * l + rng.gauss(20, 25))) for l, _ in sents],
            {"in": 40 * len(sents) + 150, "out": 4 * len(sents), "think": 0}, 0.01)


def per_review_auc(y, s, rid, ids):
    out = {}
    for i in ids:
        m = rid == i
        if 0 < y[m].sum() < m.sum():
            out[i] = roc_auc_score(y[m], s[m])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gemini", "ollama"], default="gemini")
    ap.add_argument("--model", default=None, help="default: gemini-3.8-flash or qwen3:4b")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--price-in", type=float, default=0.75, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=3.75, help="USD per 1M output tokens")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--time-minilm", action="store_true")
    ap.add_argument("--n-each", type=int, default=N_EACH, help=argparse.SUPPRESS)
    ap.add_argument("--limit", type=int, default=None, help="ask only this many new reviews (timing test)")
    args = ap.parse_args()
    if args.model is None:
        args.model = "qwen3:4b" if args.backend == "ollama" else "gemini-3.8-flash"
    if args.backend == "ollama" and "--price-in" not in " ".join(__import__("sys").argv):
        args.price_in = args.price_out = 0.0

    revs = load_test(SPLIT)
    sample = get_sample(revs, args.n_each)
    books = json.load(open("data/books_subset.json", encoding="utf-8"))
    tag = "dryrun" if args.dry_run else args.model.replace(":", "-").replace("/", "-")
    cache_path = Path(f"results/llm_cache_{tag}.jsonl")
    cache = {}
    if cache_path.exists():
        for line in open(cache_path):
            c = json.loads(line)
            cache[c["review_index"]] = c

    client = None
    if not args.dry_run and args.backend == "gemini":
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    rng = random.Random(SEED)

    todo = [i for i in sample if i not in cache]
    if args.limit:
        todo = todo[:args.limit]
    print(f"Sample: {len(sample)} reviews ({len(cache)} cached, {len(todo)} to ask), model {tag}")
    failed = []
    with open(cache_path, "a") as f:
        for k, i in enumerate(todo, 1):
            r = revs[i]
            sents = r["review_sentences"]
            title = books.get(r["book_id"], {}).get("title", "(unknown title)")
            numbered = "\n".join(f"{j + 1}. {s}" for j, (_, s) in enumerate(sents))
            prompt = PROMPT.format(title=title, n=len(sents), sentences=numbered)
            for attempt in range(3):
                try:
                    if args.dry_run:
                        scores, usage, latency = fake_answer(sents, rng)
                    elif args.backend == "ollama":
                        scores, usage, latency = ask_ollama(args.ollama_url, args.model, prompt, len(sents))
                    else:
                        scores, usage, latency = ask_gemini(client, args.model, prompt, len(sents))
                    rec = {"review_index": i, "scores": scores, "usage": usage, "latency": latency,
                           "attempts": attempt + 1}
                    f.write(json.dumps(rec) + "\n"); f.flush()
                    cache[i] = rec
                    break
                except Exception as e:
                    print(f"  review {i} try {attempt + 1} failed: {str(e)[:120]}")
                    time.sleep(2 * (attempt + 1))
            else:
                failed.append(i)
                if k == 1:
                    raise SystemExit("The first review failed 3 times; stopping. "
                                     "Check that Ollama is running and the model name is right.")
            if k % 25 == 0:
                print(f"  {k}/{len(todo)} done", flush=True)

    used = [i for i in sample if i in cache]
    if args.limit:
        lat = np.mean([cache[i]["latency"] for i in used])
        print(f"Timing test: {len(used)} reviews cached, {lat:.1f} s per review on average. "
              f"The full {len(sample)} would take about {lat * len(sample) / 60:.0f} min.")
        return
    if failed:
        print(f"WARNING: {len(failed)} reviews failed and are left out of the comparison: {failed}")

    llm_s, ys, rids = [], [], []
    for i in used:
        llm_s += cache[i]["scores"]
        ys += [int(l) for l, _ in revs[i]["review_sentences"]]
        rids += [i] * len(revs[i]["review_sentences"])
    y = np.array(ys); rid = np.array(rids)
    scores = {"llm": np.array(llm_s, dtype=float)}
    for m in MODELS:
        f = Path(f"results/scores/{m}_{SPLIT}.npz")
        if f.exists():
            z = np.load(f)
            sel = np.concatenate([np.flatnonzero(z["rid"] == i) for i in used])
            assert np.array_equal(z["y"][sel], y), f"{m}: saved labels do not match"
            scores[m] = z["s"][sel]

    print(f"\nSample: {len(used)} reviews, {len(y)} sentences, {int(y.sum())} spoilers")
    per = {m: per_review_auc(y, s, rid, used) for m, s in scores.items()}
    valid = sorted(per["llm"])
    point = {m: (roc_auc_score(y, s), np.mean([per[m][i] for i in valid])) for m, s in scores.items()}
    for m, (a, d) in point.items():
        print(f"  {m:22s} AUC {a:.3f}   AUC(d.) {d:.3f}")

    groups = {i: np.flatnonzero(rid == i) for i in used}
    rng_b = np.random.default_rng(SEED)
    boots = {m: ([], []) for m in scores}
    for _ in range(N_BOOT):
        pick = [used[j] for j in rng_b.integers(0, len(used), len(used))]
        idx = np.concatenate([groups[i] for i in pick])
        vp = [i for i in pick if i in per["llm"]]
        for m, s in scores.items():
            boots[m][0].append(roc_auc_score(y[idx], s[idx]))
            boots[m][1].append(np.mean([per[m][i] for i in vp]))
    report = {"model": tag, "n_reviews": len(used), "n_sentences": int(len(y)), "failed": failed,
              "metrics": {m: {"auc": round(a, 4), "auc_d": round(d, 4)} for m, (a, d) in point.items()},
              "llm_minus": {}}
    print("\nLLM minus each model (95% paired CI)")
    for m in scores:
        if m == "llm":
            continue
        report["llm_minus"][m] = {}
        for k, name in ((0, "auc"), (1, "auc_d")):
            diff = np.array(boots["llm"][k]) - np.array(boots[m][k])
            lo, hi = np.percentile(diff, [2.5, 97.5])
            d = point["llm"][k] - point[m][k]
            verdict = "clear" if lo > 0 or hi < 0 else "not clear"
            report["llm_minus"][m][name] = {"diff": round(float(d), 4),
                                            "ci": [round(float(lo), 4), round(float(hi), 4)], "verdict": verdict}
            print(f"  vs {m:22s} {name:5s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {verdict}")

    tin = sum(cache[i]["usage"]["in"] for i in used)
    tout = sum(cache[i]["usage"]["out"] + cache[i]["usage"]["think"] for i in used)
    cost = tin / 1e6 * args.price_in + tout / 1e6 * args.price_out
    lat = np.mean([cache[i]["latency"] for i in used])
    report["llm_cost"] = {"input_tokens": tin, "output_tokens_incl_thinking": tout,
                          "price_in": args.price_in, "price_out": args.price_out,
                          "usd_total": round(cost, 4), "usd_per_1000_reviews": round(cost / len(used) * 1000, 3),
                          "seconds_per_review": round(float(lat), 3)}
    print(f"\nLLM tokens: {tin} in, {tout} out. Cost ${cost:.4f} "
          f"(${cost / len(used) * 1000:.2f} per 1,000 reviews). {lat:.2f} s per review.")

    if args.time_minilm and not args.dry_run:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import finetune
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        path = f"models/minilm_neighbors_{SPLIT}"
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(dev)
        exs = finetune.examples([revs[i] for i in used], "neighbors")
        finetune.predict(model, tok, exs[:64], dev)
        t0 = time.time()
        finetune.predict(model, tok, exs, dev)
        secs = (time.time() - t0) / len(used)
        report["minilm_seconds_per_review"] = round(secs, 4)
        print(f"MiniLM (neighbors) on this Mac ({dev}): {secs:.4f} s per review, $0.")

    out = f"results/llm_{tag}.json"
    json.dump(report, open(out, "w"), indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
