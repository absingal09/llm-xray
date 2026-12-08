// Home page. Owned by subagent D (Shell). Placeholder so the app builds from day one.
export function mount(el: HTMLElement): () => void {
  el.innerHTML = `<div class="eyebrow">GPT-2 SMALL</div><h1>LLM X-ray</h1><p class="sub">Coming soon.</p>`;
  return () => {};
}
