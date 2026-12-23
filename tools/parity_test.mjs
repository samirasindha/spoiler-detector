// Node parity test: the extension's JavaScript must build the same tokens as Python
// and give essentially the same scores. Token ids must match exactly. Scores can
// differ a little because the int8 math runs on a different runtime (WebAssembly vs
// native onnxruntime), so we check ranking and blur decisions.
import { AutoTokenizer, AutoModelForSequenceClassification, Tensor, env } from "@huggingface/transformers";
import { readFileSync } from "node:fs";
import { buildInputs, encode, scoreSentences } from "./spoiler_core.js";

const modelDir = process.argv[2];
const refPath = process.argv[3];
const configPath = process.argv[4];
env.allowRemoteModels = false;
env.localModelPath = modelDir.replace(/[^/]+\/?$/, "");
const name = modelDir.replace(/\/$/, "").split("/").pop();
const tokenizer = await AutoTokenizer.from_pretrained(name);
const model = await AutoModelForSequenceClassification.from_pretrained(name, { dtype: "q8" });
const ref = JSON.parse(readFileSync(refPath, "utf8"));
const config = configPath ? JSON.parse(readFileSync(configPath, "utf8")) : null;

let idMismatch = 0;
const py = [], js = [];
for (const r of ref) {
  const enc = encode(tokenizer, buildInputs(r.sentences), 128, Tensor);
  const mask = enc.attention_mask.tolist();
  enc.input_ids.tolist().forEach((row, i) => {
    const ids = row.filter((_, j) => Number(mask[i][j]) === 1).map(Number);
    if (JSON.stringify(ids) !== JSON.stringify(r.input_ids[i])) idMismatch++;
  });
  const probs = await scoreSentences(tokenizer, model, Tensor, r.sentences);
  py.push(...r.probs); js.push(...probs);
}

const rank = (a) => { const o = a.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]); const r = new Array(a.length); o.forEach(([, i], k) => { r[i] = k; }); return r; };
const rp = rank(py), rj = rank(js), n = py.length;
const spearman = 1 - (6 * rp.reduce((s, v, i) => s + (v - rj[i]) ** 2, 0)) / (n * (n * n - 1));
const gaps = py.map((p, i) => Math.abs(p - js[i]));
console.log(`sentences ${n}, token-id mismatches ${idMismatch}`);
console.log(`probability gap: max ${Math.max(...gaps).toFixed(4)}, mean ${(gaps.reduce((a, b) => a + b, 0) / n).toFixed(4)}; rank correlation ${spearman.toFixed(4)}`);
let ok = idMismatch === 0 && spearman >= 0.99;
if (config) {
  for (const r of [50, 70, 85]) {
    const cut = config.slider[r].cutoff;
    const flips = py.filter((p, i) => (p >= cut) !== (js[i] >= cut)).length;
    console.log(`slider ${r}%: blur decision differs for ${flips}/${n} sentences`);
    if (flips / n > 0.02) ok = false;
  }
}
console.log(ok ? "PASS" : "FAIL");
process.exit(ok ? 0 : 1);
