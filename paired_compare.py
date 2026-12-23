"""
Spoiler Detector: paired comparison of models on the SAME test reviews.
POST-TEST ANALYSIS: no model is changed. Saved models are re-scored on test so
each pair can be compared review by review.

Models: svm (retrained, frozen C=0.01), han, minilm (neighbors),
        minilm_blurb, minilm_blurb_shuffled. Choose with --models.
Paired bootstrap over test reviews (1,000 resamples, seed 0), same resamples for
every model. Difference = A minus B with 95% CI; "clear" = CI excludes 0.

Usage
  python paired_compare.py --split random
  python paired_compare.py --split book --models minilm minilm_blurb minilm_blurb_shuffled --tag phase4
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

N_BOOT = 1000
BOOT_SEED = 0
ALL_MODELS = ["svm", "han", "minilm", "minilm_blurb", "minilm_blurb_shuffled"]
CONTEXT = {"minilm": "neighbors", "minilm_blurb": "blurb", "minilm_blurb_shuffled": "blurb_shuffled"}


def score_svm(split):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.svm import LinearSVC
    from svm_baseline import flatten, load
    data = load("data/subset_reviews.jsonl", f"split_{split}")
    tr_x, tr_y, _ = flatten(data["train"])
    te_x, te_y, te_r = flatten(data["test"])
    vec = CountVectorizer(max_features=20_000, lowercase=True)
    clf = LinearSVC(C=0.01, class_weight="balanced", max_iter=5000, random_state=0)
    clf.fit(vec.fit_transform(tr_x), tr_y)
    return te_y, clf.decision_function(vec.transform(te_x)), te_r


def score_han(split, device):
    import torch
    import han
    data = han.load("data/subset_reviews.jsonl", f"split_{split}")
    itos, stoi = han.build_vocab(data["train"])
    model = han.HAN(han.load_embeddings(itos, "data/fasttext_subset.npz")).to(device)
    model.load_state_dict(torch.load(f"models/han_{split}.pt", map_location=device))
    return han.predict(model, han.encode(data["test"], stoi), device)


def score_minilm(split, device, context):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import finetune
    path = f"models/minilm_{context}_{split}"
    data = finetune.load("data/subset_reviews.jsonl", f"split_{split}")
    blurbs, max_len = None, finetune.MAX_LEN
    if context.startswith("blurb"):
        blurbs = finetune.load_blurbs("data/books_subset.json", context == "blurb_shuffled")
        max_len = finetune.MAX_LEN_BLURB
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
    return finetune.predict(model, tok, finetune.examples(data["test"], context, blurbs), device, max_len)


def logged_auc(model, split):
    if model in CONTEXT:
        p = Path(f"results/minilm_{CONTEXT[model]}_{split}.json")
    else:
        p = Path(f"results/{model}_{split}.json")
    return json.load(open(p))["test"]["auc"] if p.exists() else None


def per_review_auc(y, s, rid, n):
    out = np.full(n, np.nan)
    order = np.argsort(rid, kind="stable")
    bounds = np.searchsorted(rid[order], np.arange(n + 1))
    for i in range(n):
        idx = order[bounds[i]:bounds[i + 1]]
        if 0 < y[idx].sum() < len(idx):
            out[i] = roc_auc_score(y[idx], s[idx])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["random", "book"], required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--models", nargs="+", default=["svm", "han", "minilm"], choices=ALL_MODELS)
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    args = ap.parse_args()
    split = args.split
    MODELS = args.models
    outdir = Path("results/scores")
    outdir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device is None:
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    scores = {}
    for m in MODELS:
        f = outdir / f"{m}_{split}.npz"
        if not f.exists():
            print(f"Scoring test with {m} ({split})...", flush=True)
            if m == "svm":
                y, s, rid = score_svm(split)
            elif m == "han":
                y, s, rid = score_han(split, device)
            else:
                y, s, rid = score_minilm(split, device, CONTEXT[m])
            np.savez(f, y=np.asarray(y), s=np.asarray(s, dtype=np.float32), rid=np.asarray(rid))
        z = np.load(f)
        scores[m] = (z["y"], z["s"], z["rid"])
        print(f"  {m:6s} re-scored AUC {roc_auc_score(z['y'], z['s']):.4f} "
              f"(logged {logged_auc(m, split)})")

    y0, _, rid0 = scores[MODELS[0]]
    for m in MODELS[1:]:
        assert np.array_equal(scores[m][0], y0) and np.array_equal(scores[m][2], rid0), \
            f"{m} test sentences are not aligned with {MODELS[0]}"
    y, rid = y0, rid0
    n = int(rid.max()) + 1

    order = np.argsort(rid, kind="stable")
    bounds = np.searchsorted(rid[order], np.arange(n + 1))
    groups = [order[bounds[i]:bounds[i + 1]] for i in range(n)]
    per = {m: per_review_auc(y, scores[m][1], rid, n) for m in MODELS}
    valid = ~np.isnan(per[MODELS[0]])

    rng = np.random.default_rng(BOOT_SEED)
    boot_auc = {m: [] for m in MODELS}
    boot_aucd = {m: [] for m in MODELS}
    print(f"Paired bootstrap, {N_BOOT} resamples over {n} test reviews...", flush=True)
    for _ in range(N_BOOT):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([groups[i] for i in pick])
        vpick = pick[valid[pick]]
        for m in MODELS:
            boot_auc[m].append(roc_auc_score(y[idx], scores[m][1][idx]))
            boot_aucd[m].append(per[m][vpick].mean())

    point_auc = {m: roc_auc_score(y, scores[m][1]) for m in MODELS}
    point_aucd = {m: np.nanmean(per[m]) for m in MODELS}
    report = {"split": split, "n_reviews": n, "comparisons": []}
    print(f"\n[{split} split] difference = A minus B, 95% paired CI")
    for a, b in combinations(MODELS, 2):
        row = {"A": a, "B": b}
        for metric, point, boot in (("auc", point_auc, boot_auc), ("auc_d", point_aucd, boot_aucd)):
            diff = np.array(boot[a]) - np.array(boot[b])
            lo, hi = np.percentile(diff, [2.5, 97.5])
            d = point[a] - point[b]
            clear = "clear" if lo > 0 or hi < 0 else "not clear"
            row[metric] = {"diff": round(float(d), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
                           "share_A_better": round(float((diff > 0).mean()), 3), "verdict": clear}
            print(f"  {a:6s} vs {b:6s} {metric:5s}  {d:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {clear}")
        report["comparisons"].append(row)
    out = f"results/paired_{split}{'_' + args.tag if args.tag else ''}.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
