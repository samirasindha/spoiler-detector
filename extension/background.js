// Relays scoring requests from pages to the offscreen document, where the model runs.
// (Service workers can't load the model's WebAssembly runtime, so it lives offscreen.)

let creating = null;

async function ensureOffscreen() {
  const url = chrome.runtime.getURL("offscreen.html");
  const existing = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"], documentUrls: [url],
  });
  if (existing.length) return;
  if (!creating) {
    creating = chrome.offscreen.createDocument({
      url: "offscreen.html",
      reasons: ["WORKERS"],
      justification: "Run the spoiler model (WebAssembly) on review text locally.",
    }).finally(() => { creating = null; });
  }
  await creating;
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg?.target !== "background") return false;
  (async () => {
    try {
      if (msg.type === "config") {
        const res = await fetch(chrome.runtime.getURL("spoiler_config.json"));
        sendResponse({ ok: true, config: await res.json() });
        return;
      }
      if (msg.type === "score") {
        await ensureOffscreen();
        const out = await chrome.runtime.sendMessage({ target: "offscreen", type: "score", reviews: msg.reviews });
        sendResponse(out);
        return;
      }
      sendResponse({ ok: false, error: "unknown message" });
    } catch (e) {
      sendResponse({ ok: false, error: String(e) });
    }
  })();
  return true;
});
