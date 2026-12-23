// Finds review text, splits it into sentences, asks the local model for a spoiler
// probability per sentence, and blurs sentences above the cut-off chosen with the
// popup slider. Click a blurred sentence to reveal it.
(() => {
  // Goodreads markup changes over time, so several selectors are tried.
  // [data-spoiler-review] is used by the extension's own demo page.
  const SELECTORS = [
    "[data-spoiler-review]",
    ".ReviewText__content .Formatted",
    ".ReviewText .Formatted",
    ".reviewText span[id^='freeText']:not([style*='display: none'])",
  ];
  const BATCH_REVIEWS = 4;

  let config = null;
  let settings = { enabled: true, catchPercent: 70 };
  const queue = [];
  let working = false;

  function send(msg) {
    return new Promise((resolve) =>
      chrome.runtime.sendMessage({ target: "background", ...msg }, (res) => resolve(res)));
  }

  function splitSentences(text) {
    const seg = new Intl.Segmenter("en", { granularity: "sentence" });
    return Array.from(seg.segment(text), (s) => s.segment.trim()).filter(Boolean);
  }

  function cutoff() {
    const r = Math.max(0, Math.min(100, Math.round(settings.catchPercent)));
    return config.slider[r].cutoff;
  }

  function applyBlur(root) {
    const cut = cutoff();
    let hidden = 0;
    root.querySelectorAll(".sd-sentence").forEach((el) => {
      const blur = settings.enabled && Number(el.dataset.p) >= cut && !el.classList.contains("sd-revealed");
      el.classList.toggle("sd-spoiler", blur);
      if (blur) hidden++;
    });
    const badge = root.querySelector(":scope > .sd-badge");
    if (badge) {
      badge.textContent = hidden ? `Spoiler Detector: ${hidden} sentence${hidden > 1 ? "s" : ""} hidden (click to reveal)` : "";
      badge.hidden = !hidden;
    }
  }

  // Replace the review's text with one span per sentence, keeping paragraph breaks.
  function rebuild(el, paragraphs, probs) {
    el.textContent = "";
    let k = 0;
    paragraphs.forEach((sents, pi) => {
      if (pi > 0) { el.appendChild(document.createElement("br")); el.appendChild(document.createElement("br")); }
      sents.forEach((s) => {
        const span = document.createElement("span");
        span.className = "sd-sentence";
        span.dataset.p = probs[k++].toFixed(4);
        span.textContent = s + " ";
        span.addEventListener("click", () => { span.classList.add("sd-revealed"); applyBlur(el); });
        el.appendChild(span);
      });
    });
    const badge = document.createElement("div");
    badge.className = "sd-badge";
    el.prepend(badge);
    el.classList.remove("sd-pending");
    applyBlur(el);
  }

  async function work() {
    if (working) return;
    working = true;
    while (queue.length) {
      const batch = queue.splice(0, BATCH_REVIEWS);
      const prepared = batch.map((el) => {
        const paragraphs = el.innerText.split(/\n+/).map((p) => p.trim()).filter(Boolean).map(splitSentences);
        return { el, paragraphs, sentences: paragraphs.flat() };
      });
      const res = await send({ type: "score", reviews: prepared.map((p) => p.sentences) });
      prepared.forEach((p, i) => {
        if (res?.ok) rebuild(p.el, p.paragraphs, res.scores[i]);
        else { p.el.classList.remove("sd-pending"); console.warn("Spoiler Detector:", res?.error); }
      });
    }
    working = false;
  }

  function scan() {
    for (const sel of SELECTORS) {
      document.querySelectorAll(sel).forEach((el) => {
        if (el.dataset.sdDone || el.closest("[data-sd-done]") !== null && el.closest("[data-sd-done]") !== el) return;
        if (!el.innerText || el.innerText.trim().length < 2) return;
        el.dataset.sdDone = "1";
        if (settings.enabled) el.classList.add("sd-pending");
        queue.push(el);
      });
    }
    work();
  }

  async function start() {
    const res = await send({ type: "config" });
    if (!res?.ok) { console.warn("Spoiler Detector: no config", res?.error); return; }
    config = res.config;
    settings.catchPercent = config.default_catch;
    const saved = await chrome.storage.local.get(["enabled", "catchPercent"]);
    Object.assign(settings, Object.fromEntries(Object.entries(saved).filter(([, v]) => v !== undefined)));
    chrome.storage.onChanged.addListener((changes) => {
      for (const [k, v] of Object.entries(changes)) settings[k] = v.newValue;
      document.querySelectorAll("[data-sd-done]").forEach((el) => {
        if (!settings.enabled) el.classList.remove("sd-pending");
        applyBlur(el);
      });
    });
    scan();
    new MutationObserver(() => scan()).observe(document.body, { childList: true, subtree: true });
  }

  start();
})();
