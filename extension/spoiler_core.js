// Spoiler Detector core: shared by the extension and the Node parity test.
// Builds exactly the same model input as training (finetune.py, context "neighbors"):
//   text      = the sentence
//   text_pair = "sentence {i} of {n}. before: {prev} after: {next}"
// with "(start)" / "(end)" at the edges, max 128 tokens, longest_first truncation.
// Tensor is passed in (from transformers.js) so this file has no imports.

export function splitSentences(text) {
  const seg = new Intl.Segmenter("en", { granularity: "sentence" });
  return Array.from(seg.segment(text), (s) => s.segment.trim()).filter((s) => s.length > 0);
}

export function buildInputs(sentences) {
  const n = sentences.length;
  return sentences.map((s, i) => ({
    text: s,
    pair: `sentence ${i + 1} of ${n}. before: ${i > 0 ? sentences[i - 1] : "(start)"} ` +
          `after: ${i + 1 < n ? sentences[i + 1] : "(end)"}`,
  }));
}

// Python's tokenizer truncates sentence pairs with "longest_first". transformers.js
// does it differently, so we tokenize each part ourselves and apply the same rule
// as the Rust tokenizers library (verified token-for-token by parity_test.mjs).
function truncateLongestFirst(a, b, maxLen) {
  if (a.length + b.length <= maxLen) return [a, b];
  let n1 = a.length, n2 = b.length, swap = false;
  if (n1 > n2) { swap = true; [n1, n2] = [n2, n1]; }
  n2 = n1 > maxLen ? n1 : Math.max(n1, maxLen - n1);
  if (n1 + n2 > maxLen) { n1 = Math.floor(maxLen / 2); n2 = n1 + (maxLen % 2); }
  if (swap) [n1, n2] = [n2, n1];
  return [a.slice(0, n1), b.slice(0, n2)];
}

export function encode(tokenizer, inputs, maxLength = 128, Tensor) {
  const cls = tokenizer.convert_tokens_to_ids(tokenizer.cls_token ?? "[CLS]");
  const sep = tokenizer.sep_token_id ?? tokenizer.convert_tokens_to_ids("[SEP]");
  const pad = tokenizer.pad_token_id ?? 0;
  const rows = inputs.map(({ text, pair }) => {
    const [a, b] = truncateLongestFirst(
      tokenizer.encode(text, { add_special_tokens: false }),
      tokenizer.encode(pair, { add_special_tokens: false }),
      maxLength - 3);
    return { ids: [cls, ...a, sep, ...b, sep], firstLen: a.length + 2 };
  });
  const L = Math.max(...rows.map((r) => r.ids.length));
  const n = rows.length;
  const ids = new BigInt64Array(n * L), mask = new BigInt64Array(n * L), types = new BigInt64Array(n * L);
  rows.forEach((r, i) => {
    for (let j = 0; j < L; j++) {
      const real = j < r.ids.length;
      ids[i * L + j] = BigInt(real ? r.ids[j] : pad);
      mask[i * L + j] = real ? 1n : 0n;
      types[i * L + j] = real && j >= r.firstLen ? 1n : 0n;
    }
  });
  return {
    input_ids: new Tensor("int64", ids, [n, L]),
    attention_mask: new Tensor("int64", mask, [n, L]),
    token_type_ids: new Tensor("int64", types, [n, L]),
  };
}

// Returns one spoiler probability (0..1) per sentence, in order.
export async function scoreSentences(tokenizer, model, Tensor, sentences, { maxLength = 128, batch = 32 } = {}) {
  const inputs = buildInputs(sentences);
  const probs = [];
  for (let start = 0; start < inputs.length; start += batch) {
    const enc = encode(tokenizer, inputs.slice(start, start + batch), maxLength, Tensor);
    const { logits } = await model(enc);
    const [rows, cols] = logits.dims;
    const data = logits.data;
    for (let r = 0; r < rows; r++) {
      const diff = data[r * cols + 1] - data[r * cols];
      probs.push(1 / (1 + Math.exp(-diff)));
    }
  }
  return probs;
}

// Slider: "catch r% of spoilers" -> probability cut-off, from spoiler_config.json (dev set).
export function cutoffFor(config, catchPercent) {
  const row = config.slider[Math.max(0, Math.min(100, Math.round(catchPercent)))];
  return row.cutoff;
}
