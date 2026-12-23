"""Reference token ids and probabilities from Python (dev reviews) for the JS parity test."""
import json, sys
import numpy as np
from transformers import AutoTokenizer
import onnxruntime as ort
import finetune
path = sys.argv[1]
tok = AutoTokenizer.from_pretrained(path)
sess = ort.InferenceSession(f"{path}/onnx/model_quantized.onnx")
names = [i.name for i in sess.get_inputs()]
data = finetune.load("data/subset_reviews.jsonl", "split_book")
reviews = [[s for _, s in r["review_sentences"]] for r in data["dev"][:15]]
long = " ".join(["w1 w2 w3 w4 w5 w6 w7 w8 w9"] * 30) + "."
reviews.append(["Short one.", long, "Last sentence here."])
out = []
for sents in reviews:
    r = {"review_sentences": [[0, s] for s in sents]}
    ex = finetune.examples([r], "neighbors")
    enc = finetune.encode(tok, ex, "cpu")
    feeds = {k: v.numpy().astype(np.int64) for k, v in enc.items() if k in names}
    lg = sess.run(["logits"], feeds)[0]
    probs = (1 / (1 + np.exp(-(lg[:, 1] - lg[:, 0])))).tolist()
    ids = [[int(t) for t, m in zip(row, mask) if m] for row, mask in zip(enc["input_ids"].tolist(), enc["attention_mask"].tolist())]
    out.append({"sentences": sents, "input_ids": ids, "probs": probs})
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else "tools/reference.json", "w"))
print(len(out), "reviews,", sum(len(o["sentences"]) for o in out), "sentences")
