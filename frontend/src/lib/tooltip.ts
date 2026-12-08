// Shared hover tooltip (STYLE.md §6). FROZEN.
// Usage: const tip = tooltip(); tip.show(evt, "<b>L5H5</b><br>score 0.87"); tip.hide(); tip.destroy() in cleanup.

export interface Tooltip {
  show(evt: { clientX: number; clientY: number }, html: string): void;
  hide(): void;
  destroy(): void;
}

export function tooltip(): Tooltip {
  const el = document.createElement("div");
  el.className = "tooltip";
  el.style.position = "fixed";
  el.style.zIndex = "1000";
  el.style.display = "none";
  document.body.appendChild(el);
  return {
    show(evt, html) {
      el.innerHTML = html;
      el.style.display = "block";
      const pad = 14, r = el.getBoundingClientRect();
      let x = evt.clientX + pad, y = evt.clientY + pad;
      if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - pad;
      if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - pad;
      el.style.left = `${x}px`;
      el.style.top = `${y}px`;
    },
    hide() { el.style.display = "none"; },
    destroy() { el.remove(); },
  };
}

/** Escape text for safe insertion into tooltip/innerHTML. */
export function esc(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]!));
}
