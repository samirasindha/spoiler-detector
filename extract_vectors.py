"""
Pull fastText vectors for our training vocabularies out of the zip without
unzipping it. Vocab = union of top 20k TRAIN words for both splits.
Output: data/fasttext_subset.npz
"""

import argparse
import io
import zipfile

import numpy as np

from han import build_vocab, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/wiki-news-300d-1M.vec.zip")
    ap.add_argument("--data", default="data/subset_reviews.jsonl")
    ap.add_argument("--out", default="data/fasttext_subset.npz")
    args = ap.parse_args()

    wanted = set()
    for key in ("split_random", "split_book"):
        itos, _ = build_vocab(load(args.data, key)["train"])
        wanted.update(itos[2:])
    print(f"Looking for {len(wanted)} words")

    words, vecs = [], []
    with zipfile.ZipFile(args.zip) as z:
        name = z.namelist()[0]
        with io.TextIOWrapper(z.open(name), encoding="utf-8", errors="ignore") as f:
            next(f)
            for line in f:
                w, rest = line.split(" ", 1)
                lw = w.lower()
                if w in wanted or lw in wanted:
                    key = w if w in wanted else lw
                    words.append(key)
                    vecs.append(np.asarray(rest.split(), dtype=np.float32))
                    wanted.discard(key)
    np.savez(args.out, words=np.array(words), vectors=np.stack(vecs))
    print(f"Saved {len(words)} vectors to {args.out}; {len(wanted)} words had no vector")


if __name__ == "__main__":
    main()
