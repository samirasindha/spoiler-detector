// Loads the int8 MiniLM once and scores sentences on request. Everything is local:
// remote model downloads are switched off, so no review text leaves the computer.
import { env, AutoTokenizer, AutoModelForSequenceClassification, Tensor } from "./lib/transformers.min.js";
import { scoreSentences } from "./spoiler_core.js";

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = chrome.runtime.getURL("models/");
env.backends.onnx.wasm.wasmPaths = chrome.runtime.getURL("lib/");
env.backends.onnx.wasm.numThreads = 1;

let ready = null;
function load() {
  if (!ready) {
    ready = (async () => {
      const tokenizer = await AutoTokenizer.from_pretrained("spoiler-minilm");
      const model = await AutoModelForSequenceClassification.from_pretrained("spoiler-minilm",
        { dtype: "q8", device: "wasm" });
      return { tokenizer, model };
    })();
  }
  return ready;
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg?.target !== "offscreen") return false;
  (async () => {
    try {
      const { tokenizer, model } = await load();
      const t0 = performance.now();
      const scores = [];
      for (const sentences of msg.reviews) {
        scores.push(sentences.length ? await scoreSentences(tokenizer, model, Tensor, sentences) : []);
      }
      sendResponse({ ok: true, scores, ms: Math.round(performance.now() - t0) });
    } catch (e) {
      sendResponse({ ok: false, error: String(e?.stack || e) });
    }
  })();
  return true;
});
