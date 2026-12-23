const $ = (id) => document.getElementById(id);

(async () => {
  const config = await (await fetch(chrome.runtime.getURL("spoiler_config.json"))).json();
  const saved = await chrome.storage.local.get(["enabled", "catchPercent"]);
  const enabled = saved.enabled ?? true;
  const catchPercent = saved.catchPercent ?? config.default_catch;
  $("enabled").checked = enabled;
  $("catch").value = catchPercent;

  function show() {
    const r = Number($("catch").value);
    const row = config.slider[r];
    $("stats").textContent = `Catches about ${r}% of spoiler sentences; also blurs about ` +
      `${(row.normal_blurred * 100).toFixed(1)}% of normal sentences.`;
  }
  show();
  $("catch").addEventListener("input", () => { show(); chrome.storage.local.set({ catchPercent: Number($("catch").value) }); });
  $("enabled").addEventListener("change", () => chrome.storage.local.set({ enabled: $("enabled").checked }));
})();
