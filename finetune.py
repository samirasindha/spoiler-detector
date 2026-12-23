"""
Spoiler Detector, phases 2 and 4: fine-tune MiniLM-L6 (22M params), small enough
for the phase 7 browser demo.

Input modes (--context)
  none            the sentence alone
  neighbors       sentence + position in review + previous and next sentence
  blurb           neighbors + the book's title and first 80 words of its description (phase 4)
  blurb_shuffled  same, but every book gets ANOTHER book's blurb (control)

Training: all spoiler sentences + a fresh 25% of non-spoilers each epoch.
Dev and test always score every sentence.
Fixed before any test run: all-MiniLM-L6-v2, lr 5e-5, batch 32, 2 epochs, warmup 6%,
max 128 tokens (192 for blurb modes), longest_first truncation, seed 0. Best epoch by dev AUC.
"""

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from svm_baseline import score

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LR = 5e-5
BATCH = 32
EVAL_BATCH = 128
EPOCHS = 2
WARMUP = 0.06
NEG_FRAC = 0.25
MAX_LEN = 128
MAX_LEN_BLURB = 192
BLURB_WORDS = 80
SEED = 0


def load(path, split_key):
    data = {"train": [], "dev": [], "test": []}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            data[r[split_key]].append(r)
    return data


def load_blurbs(path, shuffled):
    books = json.load(open(path, encoding="utf-8"))
    blurbs = {}
    for bid, b in books.items():
        words = (b.get("description") or "").split()[:BLURB_WORDS]
        blurbs[bid] = f"{b.get('title', '').strip()}. {' '.join(words)}".strip()
    if shuffled:
        ids = sorted(blurbs)
        random.Random(SEED).shuffle(ids)
        perm = ids[1:] + ids[:1]
        blurbs = {a: blurbs[b] for a, b in zip(ids, perm)}
    return blurbs


def examples(reviews, context, blurbs=None):
    out = []
    for ri, r in enumerate(reviews):
        sents = [s for _, s in r["review_sentences"]]
        n = len(sents)
        for i, (lab, s) in enumerate(r["review_sentences"]):
            pair = None
            if context != "none":
                prev = sents[i - 1] if i > 0 else "(start)"
                nxt = sents[i + 1] if i + 1 < n else "(end)"
                pair = f"sentence {i + 1} of {n}. before: {prev} after: {nxt}"
            if context.startswith("blurb"):
                pair += f" book: {blurbs.get(r['book_id'], '(no description)')}"
            out.append((s, pair, int(lab), ri))
    return out


def encode(tok, batch, device, max_len=MAX_LEN):
    texts = [b[0] for b in batch]
    pairs = [b[1] for b in batch]
    if pairs[0] is None:
        enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    else:
        enc = tok(texts, pairs, truncation="longest_first", max_length=max_len,
                  padding=True, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def predict(model, tok, exs, device, max_len=MAX_LEN):
    model.eval()
    order = sorted(range(len(exs)), key=lambda i: len(exs[i][0]) + len(exs[i][1] or ""))
    scores = np.zeros(len(exs), dtype=np.float32)
    for start in range(0, len(order), EVAL_BATCH):
        idx = order[start:start + EVAL_BATCH]
        logits = model(**encode(tok, [exs[i] for i in idx], device, max_len)).logits.float()
        scores[idx] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    y = np.array([e[2] for e in exs])
    rid = np.array([e[3] for e in exs])
    return y, scores, rid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/subset_reviews.jsonl")
    ap.add_argument("--split", choices=["random", "book"], required=True)
    ap.add_argument("--context", choices=["none", "neighbors", "blurb", "blurb_shuffled"], required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--books", default="data/books_subset.json")
    ap.add_argument("--final", action="store_true", help="also score TEST (once)")
    ap.add_argument("--use-saved", action="store_true", help="skip training, load models/<name>")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    key = f"split_{args.split}"
    name = f"minilm_{args.context}_{args.split}"
    device = torch.device(args.device)

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    data = load(args.data, key)
    blurbs = load_blurbs(args.books, args.context == "blurb_shuffled") if args.context.startswith("blurb") else None
    max_len = MAX_LEN_BLURB if blurbs else MAX_LEN
    train = examples(data["train"], args.context, blurbs)
    dev = examples(data["dev"], args.context, blurbs)
    pos = [e for e in train if e[2] == 1]
    neg = [e for e in train if e[2] == 0]
    per_epoch = len(pos) + int(len(neg) * NEG_FRAC)
    print(f"[{name}] train sentences {len(train)} ({len(pos)} spoilers), "
          f"{per_epoch} used per epoch; dev sentences {len(dev)}; device {device}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    steps = EPOCHS * ((per_epoch + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    rng = random.Random(SEED)
    out_dir = Path(f"models/{name}")

    best_auc, best_epoch = -1, 0
    if args.use_saved:
        print(f"Skipping training, using saved model in {out_dir}")
    for epoch in range(1, 0 if args.use_saved else EPOCHS + 1):
        model.train()
        epoch_ex = pos + rng.sample(neg, int(len(neg) * NEG_FRAC))
        rng.shuffle(epoch_ex)
        nb = (len(epoch_ex) + BATCH - 1) // BATCH
        t0, total = time.time(), 0.0
        for bi in range(nb):
            batch = epoch_ex[bi * BATCH:(bi + 1) * BATCH]
            labels = torch.tensor([e[2] for e in batch], device=device)
            loss = model(**encode(tok, batch, device, max_len), labels=labels).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
            if (bi + 1) % 200 == 0:
                el = time.time() - t0
                print(f"  epoch {epoch} batch {bi + 1}/{nb} loss {total / (bi + 1):.4f} "
                      f"({el / (bi + 1) * (nb - bi - 1) / 60:.1f} min left in epoch)", flush=True)
        y, s, _ = predict(model, tok, dev, device, max_len)
        dev_auc = roc_auc_score(y, s)
        print(f"Epoch {epoch}: train loss {total / nb:.4f}, dev AUC {dev_auc:.4f}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if dev_auc > best_auc:
            best_auc, best_epoch = dev_auc, epoch
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)

    model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    if not args.use_saved:
        print(f"Best epoch {best_epoch} (dev AUC {best_auc:.4f})")
    y, s, rid = predict(model, tok, dev, device, max_len)
    results = {"model": name, "split": key, "context": args.context, "best_epoch": best_epoch,
               "dev": score("dev", y, s, rid, len(data["dev"]))}
    print("DEV:", json.dumps(results["dev"]))
    Path("results").mkdir(exist_ok=True)
    with open("results/dev_runs.log", "a") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} {json.dumps(results)}\n")

    if args.final:
        test = examples(data["test"], args.context, blurbs)
        y, s, rid = predict(model, tok, test, device, max_len)
        results["test"] = score("test", y, s, rid, len(data["test"]))
        print("TEST:", json.dumps(results["test"]))
        with open(f"results/{name}.json", "w") as f:
            json.dump(results, f, indent=2)
        with open("results/final_runs.log", "a") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {json.dumps(results)}\n")
        print("Logged to results/final_runs.log")


if __name__ == "__main__":
    main()
