// Shared sidebar + tiny SVG helpers for the static mockups (no deps).
(function () {
  const page = document.body.dataset.page;
  const items = [
    ["index", "Overview", "◎"],
    ["tokenizer", "Tokenizer cost lab", "Tk"],
    ["attention", "Attention heads", "Ah"],
    ["logit-lens", "Logit lens", "Ll"],
    ["steering", "Steering lab", "St"],
  ];
  const link = ([id, name, ico]) =>
    `<a href="${id}.html" class="${id === page ? "active" : ""}"><span class="ico">${ico}</span>${name}</a>`;
  const side = document.createElement("aside");
  side.className = "sidebar";
  side.innerHTML = `
    <div class="brand"><div class="brand-mark">X</div>LLM X-ray</div>
    <div class="nav">${link(items[0])}</div>
    <div class="nav-label">Tools</div>
    <div class="nav">${items.slice(1).map(link).join("")}</div>
    <div class="nav-label">Research</div>
    <div class="nav"><a href="findings.html" class="${page === "findings" ? "active" : ""}"><span class="ico">Fn</span>Findings</a></div>
    <div class="sidebar-foot"><span class="dot"></span>gpt2-small · cuda<br><span class="mono">124M params · 12L × 12H</span></div>`;
  document.querySelector(".app").prepend(side);
})();

window.XR = {
  // sequential blue ramp (dark-surface friendly): 0 -> surface, 1 -> bright blue
  seq(t) {
    t = Math.max(0, Math.min(1, t));
    const a = [25, 25, 25], b = [14, 61, 126], c = [51, 140, 237], d = [204, 227, 253];
    const lerp = (x, y, k) => x.map((v, i) => Math.round(v + (y[i] - v) * k));
    let col;
    if (t < 0.33) col = lerp(a, b, t / 0.33);
    else if (t < 0.75) col = lerp(b, c, (t - 0.33) / 0.42);
    else col = lerp(c, d, (t - 0.75) / 0.25);
    return `rgb(${col.join(",")})`;
  },
  rng(seed) {
    let s = seed >>> 0;
    return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  },
};
