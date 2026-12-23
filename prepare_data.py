"""
Spoiler Detector, phase 1: build a subset of the Goodreads spoiler data
(Wan et al., ACL 2019) and freeze two splits before any modeling.

Pass 1: full-dataset stats (paper: 1.38M reviews, 3.22% spoiler sentences)
        and reviews per book.
Pass 2: pick whole books at random (seed 42, books with >= 10 reviews)
        until ~60,000 reviews.
Splits: split_random = by review, 70/10/20 (paper style)
        split_book   = by book, 70/10/20 (test books never seen in training)
Outputs: data/subset_reviews.jsonl, data/subset_stats.json
Run once. Splits are frozen after this.
"""

import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

TARGET_REVIEWS = 60_000
MIN_REVIEWS_PER_BOOK = 10
SEED = 42
SPLIT_FRACTIONS = (0.7, 0.1, 0.2)


def read_reviews(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def assign(items, seed):
    items = sorted(items)
    random.Random(seed).shuffle(items)
    n = len(items)
    n_train = int(n * SPLIT_FRACTIONS[0])
    n_dev = int(n * SPLIT_FRACTIONS[1])
    out = {}
    for i, item in enumerate(items):
        out[item] = "train" if i < n_train else "dev" if i < n_train + n_dev else "test"
    return out


def split_stats(reviews, key):
    stats = defaultdict(Counter)
    books = defaultdict(set)
    for r in reviews:
        s = r[key]
        labels = [lab for lab, _ in r["review_sentences"]]
        stats[s]["reviews"] += 1
        stats[s]["sentences"] += len(labels)
        stats[s]["spoiler_sentences"] += sum(labels)
        stats[s]["reviews_with_spoiler"] += int(any(labels))
        books[s].add(r["book_id"])
    out = {}
    for s, c in stats.items():
        out[s] = dict(c)
        out[s]["books"] = len(books[s])
        out[s]["spoiler_sentence_rate"] = round(c["spoiler_sentences"] / max(c["sentences"], 1), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/goodreads_reviews_spoiler.json.gz")
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    print("Pass 1: reading the full file (a few minutes)...")
    per_book = Counter()
    n_reviews = n_sent = n_spoil_sent = n_spoil_reviews = 0
    users = set()
    for r in read_reviews(args.input):
        labels = [lab for lab, _ in r["review_sentences"]]
        per_book[r["book_id"]] += 1
        users.add(r["user_id"])
        n_reviews += 1
        n_sent += len(labels)
        n_spoil_sent += sum(labels)
        n_spoil_reviews += int(any(labels))
    full = {
        "reviews": n_reviews,
        "books": len(per_book),
        "users": len(users),
        "sentences": n_sent,
        "spoiler_sentence_rate": round(n_spoil_sent / n_sent, 4),
        "reviews_with_spoiler_rate": round(n_spoil_reviews / n_reviews, 4),
    }
    print("Full dataset:", json.dumps(full, indent=2))
    print("Paper reports: 1,378,033 reviews, 25,475 books, 18,892 users, 3.22% spoiler sentences")
    del users

    eligible = sorted(b for b, c in per_book.items() if c >= MIN_REVIEWS_PER_BOOK)
    random.Random(SEED).shuffle(eligible)
    chosen, total = [], 0
    for b in eligible:
        if total >= TARGET_REVIEWS:
            break
        chosen.append(b)
        total += per_book[b]
    chosen_set = set(chosen)
    print(f"Chose {len(chosen)} books with {total} reviews "
          f"(from {len(eligible)} books with >= {MIN_REVIEWS_PER_BOOK} reviews)")

    print("Pass 2: collecting subset reviews...")
    subset = [r for r in read_reviews(args.input) if r["book_id"] in chosen_set]

    by_review = assign([r["review_id"] for r in subset], SEED)
    by_book = assign(list(chosen_set), SEED)
    for r in subset:
        r["split_random"] = by_review[r["review_id"]]
        r["split_book"] = by_book[r["book_id"]]

    out_path = outdir / "subset_reviews.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in subset:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "settings": {
            "target_reviews": TARGET_REVIEWS,
            "min_reviews_per_book": MIN_REVIEWS_PER_BOOK,
            "seed": SEED,
            "split_fractions": SPLIT_FRACTIONS,
        },
        "full_dataset": full,
        "subset": {"books": len(chosen_set), "reviews": len(subset)},
        "split_random": split_stats(subset, "split_random"),
        "split_book": split_stats(subset, "split_book"),
    }
    with open(outdir / "subset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Wrote {out_path} and {outdir / 'subset_stats.json'}")
    for key in ("split_random", "split_book"):
        print(f"\n{key}:")
        for s in ("train", "dev", "test"):
            c = stats[key][s]
            print(f"  {s:5s} reviews {c['reviews']:6d}  books {c['books']:5d}  "
                  f"sentences {c['sentences']:7d}  spoiler rate {c['spoiler_sentence_rate']:.2%}")


if __name__ == "__main__":
    main()
