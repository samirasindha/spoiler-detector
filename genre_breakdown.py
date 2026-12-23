"""
Spoiler Detector, phase 6: results by genre.
POST-TEST ANALYSIS: uses test scores saved by paired_compare.py
(results/scores/<model>_<split>.npz). No model is trained or changed.

Genre per book: strongest fuzzy genre; "fiction" skipped when others exist.
Per genre and model: AUC and AUC(d.) with 95% bootstrap CIs that resample the
genre's BOOKS (genre is book-level; 1,000 resamples). Genres with < MIN_BOOKS
test books are marked "few books". Planned question (from the project plan):
mystery/thriller minus romance.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

N_BOOT = 1000
BOOT_SEED = 0
MIN_BOOKS = 15
MODELS = ["svm", "han", "minilm", "minilm_blurb", "minilm_blurb_shuffled"]
MYSTERY, ROMANCE = "mystery, thriller, crime", "romance"


def primary_genre(genres):
    if not genres:
        return "unknown"
    g = {k: v for k, v in genres.items() if k != "fiction"} or genres
    return max(sorted(g), key=lambda k: g[k])


def test_reviews(split):
    out = []
    with open("data/subset_reviews.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r[f"split_{split}"] == "test":
                out.append(r["book_id"])
    return out


def precompute(y, s, rid, n):
    order = np.argsort(rid, kind="stable")
    bounds = np.searchsorted(rid[order], np.arange(n + 1))
    groups = [order[bounds[i]:bounds[i + 1]] for i in range(n)]
    per = np.full(n, np.nan)
    for i, g in enumerate(groups):
        if 0 < y[g].sum() < len(g):
            per[i] = roc_auc_score(y[g], s[g])
    return groups, per


def boot(y, s, groups, per, book_reviews, rng):
    aucs, aucds = [], []
    for _ in range(N_BOOT):
        chosen = rng.integers(0, len(book_reviews), len(book_reviews))
        pick = np.concatenate([book_reviews[c] for c in chosen])
        idx = np.concatenate([groups[i] for i in pick])
        if 0 < y[idx].sum() < len(idx):
            aucs.append(roc_auc_score(y[idx], s[idx]))
        p = per[pick]
        p = p[~np.isnan(p)]
        if len(p):
            aucds.append(p.mean())
    return np.array(aucs), np.array(aucds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["random", "book"], required=True)
    args = ap.parse_args()
    split = args.split

    books = json.load(open("data/books_subset.json", encoding="utf-8"))
    book_genre = {b: primary_genre(v.get("genres", {})) for b, v in books.items()}
    review_book = test_reviews(split)
    n = len(review_book)
    genre_reviews = defaultdict(list)
    genre_books = defaultdict(set)
    reviews_of_book = defaultdict(list)
    for i, b in enumerate(review_book):
        g = book_genre.get(b, "unknown")
        genre_reviews[g].append(i)
        genre_books[g].add(b)
        reviews_of_book[b].append(i)

    scores = {}
    for m in MODELS:
        f = Path(f"results/scores/{m}_{split}.npz")
        if f.exists():
            z = np.load(f)
            scores[m] = (z["y"], z["s"], z["rid"])
    if not scores:
        raise SystemExit("No saved scores found. Run paired_compare.py first.")
    y0 = next(iter(scores.values()))[0]
    rid0 = next(iter(scores.values()))[2]
    assert int(rid0.max()) + 1 == n, "saved scores don't match the test reviews"
    print(f"[{split} split] {n} test reviews, models: {', '.join(scores)}")

    genres = sorted(genre_reviews, key=lambda g: -len(genre_reviews[g]))
    report = {"split": split, "min_books": MIN_BOOKS, "genres": {}, "mystery_minus_romance": {}}
    pre = {m: precompute(y, s, rid, n) for m, (y, s, rid) in scores.items()}
    boots = {}

    header = f"{'genre':38s} {'books':>5s} {'reviews':>7s} {'spoil%':>6s}"
    for m in scores:
        header += f" | {m[:14]:>14s} AUC / AUC(d.)"
    print(header)
    for g in genres:
        revs = genre_reviews[g]
        idx = np.concatenate([pre[next(iter(scores))][0][i] for i in revs])
        rate = y0[idx].mean()
        row = {"books": len(genre_books[g]), "reviews": len(revs),
               "spoiler_rate": round(float(rate), 4), "few_books": len(genre_books[g]) < MIN_BOOKS}
        line = f"{g[:38]:38s} {len(genre_books[g]):5d} {len(revs):7d} {rate:6.2%}"
        for m, (y, s, rid) in scores.items():
            groups, per = pre[m]
            rng = np.random.default_rng([BOOT_SEED, genres.index(g)])
            book_reviews = [np.array(reviews_of_book[b]) for b in sorted(genre_books[g])]
            a_b, d_b = boot(y, s, groups, per, book_reviews, rng)
            boots[(g, m)] = (a_b, d_b)
            auc = roc_auc_score(y[idx], s[idx]) if 0 < y[idx].sum() < len(idx) else float("nan")
            aucd = float(np.nanmean(per[revs])) if np.any(~np.isnan(per[revs])) else float("nan")
            row[m] = {"auc": round(auc, 4), "auc_ci": [round(float(np.percentile(a_b, 2.5)), 4),
                                                        round(float(np.percentile(a_b, 97.5)), 4)] if len(a_b) else None,
                      "auc_d": round(aucd, 4), "auc_d_ci": [round(float(np.percentile(d_b, 2.5)), 4),
                                                            round(float(np.percentile(d_b, 97.5)), 4)] if len(d_b) else None}
            line += f" | {auc:14.3f} / {aucd:.3f}      "
        if row["few_books"]:
            line += "  (few books)"
        report["genres"][g] = row
        print(line)

    if MYSTERY in genre_reviews and ROMANCE in genre_reviews:
        print(f"\nPlanned question: {MYSTERY} minus {ROMANCE} (95% bootstrap CI)")
        for m in scores:
            out = {}
            for k, name in ((0, "auc"), (1, "auc_d")):
                a, b = boots[(MYSTERY, m)][k], boots[(ROMANCE, m)][k]
                k_ = min(len(a), len(b))
                diff = a[:k_] - b[:k_]
                d = report["genres"][MYSTERY][m][name] - report["genres"][ROMANCE][m][name]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                verdict = "clear" if lo > 0 or hi < 0 else "not clear"
                out[name] = {"diff": round(float(d), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
                             "verdict": verdict}
                print(f"  {m:22s} {name:5s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {verdict}")
            report["mystery_minus_romance"][m] = out
    else:
        print(f"\n{MYSTERY!r} or {ROMANCE!r} missing from this split's test books.")

    out = f"results/genres_{split}.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
