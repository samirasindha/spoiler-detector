"""
Spoiler Detector, phase 1: SVM baseline from Wan et al. (ACL 2019).
Paper: linear SVM on word counts, sentence level. Reported AUC 0.744, AUC(d.) 0.790.

Metrics
  AUC      sentence-level ROC AUC over all sentences in the split
  AUC(d.)  ROC AUC inside each review (reviews with both classes), averaged
  95% CIs  bootstrap over reviews, 1,000 resamples, seed 0
Tuning: C chosen on DEV only. Test is scored only with --final and logged.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC

VOCAB_SIZE = 20_000
C_GRID = [0.01, 0.1, 1.0]
N_BOOT = 1000
BOOT_SEED = 0


def load(path, split_key):
    data = {"train": [], "dev": [], "test": []}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            data[r[split_key]].append(r)
    return data


def flatten(reviews):
    texts, labels, review_idx = [], [], []
    for i, r in enumerate(reviews):
        for lab, sent in r["review_sentences"]:
            texts.append(sent)
            labels.append(int(lab))
            review_idx.append(i)
    return texts, np.array(labels), np.array(review_idx)


def auc_d(y, s, rid):
    order = np.argsort(rid, kind="stable")
    y, s, rid = y[order], s[order], rid[order]
    bounds = np.flatnonzero(np.diff(rid)) + 1
    per_review = []
    for ys, ss in zip(np.split(y, bounds), np.split(s, bounds)):
        if 0 < ys.sum() < len(ys):
            per_review.append(roc_auc_score(ys, ss))
    return np.array(per_review)


def bootstrap(y, s, rid, n_reviews):
    rng = np.random.default_rng(BOOT_SEED)
    order = np.argsort(rid, kind="stable")
    bounds = np.searchsorted(rid[order], np.arange(n_reviews + 1))
    groups = [order[bounds[i]:bounds[i + 1]] for i in range(n_reviews)]
    aucs = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, n_reviews, n_reviews)
        idx = np.concatenate([groups[i] for i in pick])
        if 0 < y[idx].sum() < len(idx):
            aucs.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def score(name, y, s, rid, n_reviews):
    auc = roc_auc_score(y, s)
    per = auc_d(y, s, rid)
    lo, hi = bootstrap(y, s, rid, n_reviews)
    rng = np.random.default_rng(BOOT_SEED)
    means = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(N_BOOT)]
    return {"split_part": name, "auc": round(auc, 4), "auc_ci": [round(lo, 4), round(hi, 4)],
            "auc_d": round(float(per.mean()), 4),
            "auc_d_ci": [round(float(np.percentile(means, 2.5)), 4),
                         round(float(np.percentile(means, 97.5)), 4)],
            "auc_d_reviews": int(len(per))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/subset_reviews.jsonl")
    ap.add_argument("--split", choices=["random", "book"], required=True)
    ap.add_argument("--final", action="store_true", help="also score TEST (once)")
    args = ap.parse_args()
    key = f"split_{args.split}"

    t0 = time.time()
    data = load(args.data, key)
    tr_x, tr_y, _ = flatten(data["train"])
    dv_x, dv_y, dv_r = flatten(data["dev"])
    print(f"[{key}] train sentences {len(tr_y)}, dev sentences {len(dv_y)}")

    vec = CountVectorizer(max_features=VOCAB_SIZE, lowercase=True)
    Xtr = vec.fit_transform(tr_x)
    Xdv = vec.transform(dv_x)

    best = None
    for C in C_GRID:
        clf = LinearSVC(C=C, class_weight="balanced", max_iter=5000)
        clf.fit(Xtr, tr_y)
        a = roc_auc_score(dv_y, clf.decision_function(Xdv))
        print(f"  C={C:<5} dev AUC {a:.4f}")
        if best is None or a > best[1]:
            best = (C, a, clf)
    C, _, clf = best
    print(f"Chosen C={C} (on dev)")

    results = {"model": "svm_counts", "split": key, "C": C,
               "dev": score("dev", dv_y, clf.decision_function(Xdv), dv_r, len(data["dev"]))}
    print("DEV:", json.dumps(results["dev"]))

    if args.final:
        te_x, te_y, te_r = flatten(data["test"])
        results["test"] = score("test", te_y, clf.decision_function(vec.transform(te_x)),
                                te_r, len(data["test"]))
        print("TEST:", json.dumps(results["test"]))
        Path("results").mkdir(exist_ok=True)
        with open(f"results/svm_{args.split}.json", "w") as f:
            json.dump(results, f, indent=2)
        with open("results/final_runs.log", "a") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {json.dumps(results)}\n")
        print(f"Logged to results/final_runs.log")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
