// App shell (sidebar + main column). Owned by Shell subagent (D). Placeholder.
export interface Shell { main: HTMLElement; setActive(route: string): void }

const NAV: [string, string][] = [
  ["", "Overview"], ["tokenizer", "Tokenizer cost lab"], ["attention", "Attention heads"],
  ["logit-lens", "Logit lens"], ["steering", "Steering lab"], ["findings", "Findings"],
];

export function mountShell(app: HTMLElement): Shell {
  const side = document.createElement("aside");
  side.className = "sidebar";
  side.innerHTML = `<div class="brand"><div class="brand-mark">X</div>LLM X-ray</div><nav class="nav">${NAV.map(
    ([r, n]) => `<a href="#/${r}" data-route="${r}">${n}</a>`).join("")}</nav>`;
  const main = document.createElement("main");
  main.className = "main";
  app.append(side, main);
  return {
    main,
    setActive(route) {
      side.querySelectorAll<HTMLAnchorElement>("a[data-route]").forEach((a) => a.classList.toggle("active", a.dataset.route === route));
    },
  };
}
