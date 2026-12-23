"""
Spoiler Detector, phase 7 step 1: make the browser model.

Takes models/minilm_neighbors_book (MiniLM with sentence context, trained on the
book split: the best model on unseen books) and writes a folder the Chrome
extension can load with transformers.js:

  extension/models/spoiler-minilm/
    config.json, tokenizer.json, tokenizer_config.json, ...
    onnx/model.onnx              full precision
    onnx/model_quantized.onnx    int8 weights (~4x smaller), used by the extension
  extension/spoiler_config.json  slider settings, from DEV only

Checks
  1. Parity: PyTorch vs quantized ONNX on the first PARITY_REVIEWS dev reviews
     (AUC of both, largest logit gap, rank correlation). Quantization should cost
     almost nothing.
  2. Slider table from DEV (book split): for every slider value r = 0..100,
     the score cut-off that blurs r% of dev spoiler sentences, plus the share of
     normal sentences that would also get blurred. Test is never used.

Usage
  python export_onnx.py
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import finetune

PARITY_REVIEWS = 200
BATCH = 64


def onnx_scores(sess, tok, exs, input_names):
    out = np.zeros(len(exs), dtype=np.float32)
    order = sorted(range(len(exs)), key=lambda i: len(exs[i][0]) + len(exs[i][1] or ""))
    for start in range(0, len(order), BATCH):
        idx = order[start:start + BATCH]
        enc = finetune.encode(tok, [exs[i] for i in idx], "cpu")
        feeds = {k: v.numpy().astype(np.int64) for k, v in enc.items() if k in input_names}
        logits = sess.run(["logits"], feeds)[0]
        out[idx] = logits[:, 1] - logits[:, 0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="models/minilm_neighbors_book")
    ap.add_argument("--out", default="extension/models/spoiler-minilm")
    ap.add_argument("--config-out", default="extension/spoiler_config.json")
    ap.add_argument("--max-dev-reviews", type=int, default=None, help="limit for quick tests")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.src)
    model = AutoModelForSequenceClassification.from_pretrained(args.src).eval()
    model.config.save_pretrained(out)
    tok.save_pretrained(out)

    # --- 1. Export ---
    dummy = tok(["a short sentence"], ["sentence 1 of 2. before: (start) after: more"],
                return_tensors="pt", padding=True)
    names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in dummy]
    full = out / "onnx" / "model.onnx"
    torch.onnx.export(model, tuple(dummy[k] for k in names), str(full),
                      input_names=names, output_names=["logits"],
                      dynamic_axes={**{k: {0: "batch", 1: "seq"} for k in names}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    quant = out / "onnx" / "model_quantized.onnx"
    quantize_dynamic(str(full), str(quant), weight_type=QuantType.QInt8)
    print(f"Exported {full} ({full.stat().st_size / 1e6:.1f} MB) and "
          f"{quant} ({quant.stat().st_size / 1e6:.1f} MB)")

    # --- 2. Parity on dev ---
    data = finetune.load("data/subset_reviews.jsonl", "split_book")
    dev_reviews = data["dev"][:args.max_dev_reviews] if args.max_dev_reviews else data["dev"]
    sess = ort.InferenceSession(str(quant), providers=["CPUExecutionProvider"])
    inputs = [i.name for i in sess.get_inputs()]
    par = finetune.examples(dev_reviews[:PARITY_REVIEWS], "neighbors")
    y_par = np.array([e[2] for e in par])
    _, s_torch, _ = finetune.predict(model, tok, par, torch.device("cpu"))
    s_onnx = onnx_scores(sess, tok, par, inputs)
    sess_full = ort.InferenceSession(str(full), providers=["CPUExecutionProvider"])
    s_full = onnx_scores(sess_full, tok, par, inputs)
    parity = {"max_abs_logit_gap_fp32_onnx": round(float(np.max(np.abs(s_torch - s_full))), 6),
              "torch_logit_range": [round(float(s_torch.min()), 3), round(float(s_torch.max()), 3)],"reviews": min(PARITY_REVIEWS, len(dev_reviews)), "sentences": len(par),
              "max_abs_logit_gap": round(float(np.max(np.abs(s_torch - s_onnx))), 4),
              "spearman": round(float(spearmanr(s_torch, s_onnx).correlation), 4)}
    if 0 < y_par.sum() < len(y_par):
        parity["auc_torch"] = round(roc_auc_score(y_par, s_torch), 4)
        parity["auc_onnx_int8"] = round(roc_auc_score(y_par, s_onnx), 4)
    # int8 noise only matters if it is large next to the spread of the scores.
    print("Parity (PyTorch vs int8 ONNX):", json.dumps(parity))

    # --- 3. Slider table from all dev sentences ---
    t0 = time.time()
    dev = finetune.examples(dev_reviews, "neighbors")
    y = np.array([e[2] for e in dev])
    s = onnx_scores(sess, tok, dev, inputs)
    prob = 1 / (1 + np.exp(-s))
    sp, nsp = np.sort(prob[y == 1]), prob[y == 0]
    table = []
    for r in range(101):
        cut = float(np.quantile(sp, 1 - r / 100)) if r < 100 else float(sp.min()) - 1e-9
        if r == 0:
            cut = 1.0 + 1e-9
        table.append({"catch": r, "cutoff": round(cut, 6),
                      "normal_blurred": round(float((nsp >= cut).mean()), 4)})
    cfg = {"model": "spoiler-minilm", "source": args.src, "input": "neighbors",
           "max_length": finetune.MAX_LEN, "default_catch": 70,
           "dev": {"reviews": len(dev_reviews), "sentences": int(len(y)),
                   "spoilers": int(y.sum()), "auc": round(roc_auc_score(y, s), 4)},
           "parity": parity, "slider": table}
    Path(args.config_out).write_text(json.dumps(cfg, indent=1))
    for r in (50, 70, 85):
        print(f"  catch {r}% of dev spoilers -> cut-off {table[r]['cutoff']:.3f}, "
              f"blurs {table[r]['normal_blurred']:.1%} of normal sentences")
    print(f"Dev AUC with int8 ONNX: {cfg['dev']['auc']:.4f} ({time.time() - t0:.0f}s). "
          f"Saved {args.config_out}")


if __name__ == "__main__":
    main()
