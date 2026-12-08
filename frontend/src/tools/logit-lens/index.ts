// Logit lens. Owned by subagent D (Shell). Placeholder so the app builds from day one.
export function mount(el: HTMLElement): () => void {
  el.innerHTML = `<div class="eyebrow">TOOL 03</div><h1>Logit lens</h1><p class="sub">Coming soon.</p>`;
  return () => {};
}
