"""
Spoiler Detector, phase 1: HAN from Wan et al. (ACL 2019).
HAN = SpoilerNet without item-specificity features and book/user bias terms.
Paper HAN (random split): AUC 0.901, AUC(d.) 0.884.

Paper settings: fastText 300d init, word BiGRU (50) + word attention,
sentence BiGRU (50), dropout 0.5, Adam lr 1e-3, up to 64 reviews/batch,
top 20k TRAIN words, weighted BCE with weight ETA on non-spoiler sentences.
Fixed before any test run: ETA 0.05 (paper's dev choice, not re-tuned),
40 words per sentence, max 8 epochs, early stop on dev AUC (patience 2), seed 0.
"""

import argparse
import json
import random
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from svm_baseline import score

VOCAB_SIZE = 20_000
EMB_DIM = 300
HIDDEN = 50
MAX_WORDS = 40
MAX_REVIEWS_PER_BATCH = 64
MAX_SENTS_PER_BATCH = 1200
ETA = 0.05
LR = 1e-3
MAX_EPOCHS = 8
PATIENCE = 2
SEED = 0
PAD, UNK = 0, 1

TOKEN_RE = re.compile(r"[a-z0-9']+|[^\sa-z0-9']")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def load(path, split_key):
    data = {"train": [], "dev": [], "test": []}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            data[r[split_key]].append(r)
    return data


def build_vocab(reviews):
    counts = Counter()
    for r in reviews:
        for _, s in r["review_sentences"]:
            counts.update(tokenize(s))
    itos = ["<pad>", "<unk>"] + [w for w, _ in counts.most_common(VOCAB_SIZE)]
    return itos, {w: i for i, w in enumerate(itos)}


def encode(reviews, stoi):
    out = []
    for r in reviews:
        sents = [[stoi.get(w, UNK) for w in tokenize(s)][:MAX_WORDS] or [UNK]
                 for _, s in r["review_sentences"]]
        labels = [int(l) for l, _ in r["review_sentences"]]
        out.append((sents, labels))
    return out


def make_batches(encoded, shuffle, rng):
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    batches, cur, cur_sents = [], [], 0
    for i in order:
        n = len(encoded[i][0])
        if cur and (len(cur) >= MAX_REVIEWS_PER_BATCH or cur_sents + n > MAX_SENTS_PER_BATCH):
            batches.append(cur)
            cur, cur_sents = [], 0
        cur.append(i)
        cur_sents += n
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def to_tensors(encoded, idx, device):
    revs = [encoded[i] for i in idx]
    B = len(revs)
    S = max(len(s) for s, _ in revs)
    W = max(len(w) for s, _ in revs for w in s)
    words = torch.zeros(B, S, W, dtype=torch.long)
    labels = torch.zeros(B, S)
    smask = torch.zeros(B, S, dtype=torch.bool)
    for b, (sents, labs) in enumerate(revs):
        for j, w in enumerate(sents):
            words[b, j, :len(w)] = torch.tensor(w)
        labels[b, :len(labs)] = torch.tensor(labs, dtype=torch.float)
        smask[b, :len(sents)] = True
    return words.to(device), labels.to(device), smask.to(device)


class HAN(nn.Module):
    def __init__(self, emb_matrix):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_matrix), freeze=False, padding_idx=PAD)
        self.word_gru = nn.GRU(EMB_DIM, HIDDEN, batch_first=True, bidirectional=True)
        self.att_proj = nn.Linear(2 * HIDDEN, HIDDEN)
        self.att_vec = nn.Linear(HIDDEN, 1, bias=False)
        self.sent_gru = nn.GRU(2 * HIDDEN, HIDDEN, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(2 * HIDDEN, 1)

    def forward(self, words, smask):
        B, S, W = words.shape
        flat = words[smask]
        wmask = flat != PAD
        h, _ = self.word_gru(self.emb(flat))
        a = self.att_vec(torch.tanh(self.att_proj(h))).squeeze(-1)
        a = a.masked_fill(~wmask, -1e9).softmax(-1)
        svec = (a.unsqueeze(-1) * h).sum(1)
        sents = torch.zeros(B, S, 2 * HIDDEN, device=words.device)
        sents[smask] = svec
        lengths = smask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(sents, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.sent_gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=S)
        return self.out(self.drop(out)).squeeze(-1)


def load_embeddings(itos, path):
    rng = np.random.default_rng(SEED)
    mat = rng.normal(0, 0.1, (len(itos), EMB_DIM)).astype(np.float32)
    mat[PAD] = 0
    found = 0
    if Path(path).exists():
        z = np.load(path, allow_pickle=False)
        lookup = {w: i for i, w in enumerate(z["words"])}
        for i, w in enumerate(itos):
            if w in lookup:
                mat[i] = z["vectors"][lookup[w]]
                found += 1
    else:
        print(f"WARNING: {path} not found, using random embeddings")
    print(f"Pretrained vectors found for {found}/{len(itos) - 2} words")
    return mat


@torch.no_grad()
def predict(model, encoded, device):
    model.eval()
    scores = [None] * len(encoded)
    for idx in make_batches(encoded, False, None):
        words, _, smask = to_tensors(encoded, idx, device)
        logits = model(words, smask).float().cpu()
        for b, i in enumerate(idx):
            scores[i] = logits[b, :len(encoded[i][0])].numpy()
    y = np.concatenate([np.array(l) for _, l in encoded])
    s = np.concatenate(scores)
    rid = np.concatenate([np.full(len(l), i) for i, (_, l) in enumerate(encoded)])
    return y, s, rid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/subset_reviews.jsonl")
    ap.add_argument("--emb", default="data/fasttext_subset.npz")
    ap.add_argument("--split", choices=["random", "book"], required=True)
    ap.add_argument("--final", action="store_true", help="also score TEST (once)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    args = ap.parse_args()
    key = f"split_{args.split}"
    device = torch.device(args.device)

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    data = load(args.data, key)
    itos, stoi = build_vocab(data["train"])
    train, dev = encode(data["train"], stoi), encode(data["dev"], stoi)
    print(f"[{key}] train reviews {len(train)}, dev reviews {len(dev)}, device {device}")

    model = HAN(load_embeddings(itos, args.emb)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = random.Random(SEED)
    Path("models").mkdir(exist_ok=True)
    ckpt = Path(f"models/han_{args.split}.pt")

    best_auc, best_epoch, bad = -1, 0, 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        batches = make_batches(train, True, rng)
        for bi, idx in enumerate(batches, 1):
            words, labels, smask = to_tensors(train, idx, device)
            logits = model(words, smask)
            y = labels[smask]
            w = torch.where(y > 0, 1.0, ETA)
            loss = nn.functional.binary_cross_entropy_with_logits(logits[smask], y, weight=w, reduction="sum") / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item(); n += 1
            if bi % 100 == 0:
                el = time.time() - t0
                print(f"  epoch {epoch} batch {bi}/{len(batches)} loss {total / n:.4f} "
                      f"({el / bi * (len(batches) - bi) / 60:.1f} min left in epoch)", flush=True)
        y, s, _ = predict(model, dev, device)
        dev_auc = roc_auc_score(y, s)
        print(f"Epoch {epoch}: train loss {total / n:.4f}, dev AUC {dev_auc:.4f}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if dev_auc > best_auc:
            best_auc, best_epoch, bad = dev_auc, epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= PATIENCE:
                print("Early stopping")
                break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    print(f"Best epoch {best_epoch} (dev AUC {best_auc:.4f})")
    y, s, rid = predict(model, dev, device)
    results = {"model": "han", "split": key, "eta": ETA, "best_epoch": best_epoch,
               "dev": score("dev", y, s, rid, len(dev))}
    print("DEV:", json.dumps(results["dev"]))

    if args.final:
        test = encode(data["test"], stoi)
        y, s, rid = predict(model, test, device)
        results["test"] = score("test", y, s, rid, len(test))
        print("TEST:", json.dumps(results["test"]))
        Path("results").mkdir(exist_ok=True)
        with open(f"results/han_{args.split}.json", "w") as f:
            json.dump(results, f, indent=2)
        with open("results/final_runs.log", "a") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {json.dumps(results)}\n")
        print("Logged to results/final_runs.log")


if __name__ == "__main__":
    main()
