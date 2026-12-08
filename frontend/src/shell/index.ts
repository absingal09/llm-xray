// App shell: sidebar (nav + live model status) and the main column.
import { api } from "../api/client";
import type { Health } from "../api/types";
import { esc } from "../lib/tooltip";

export interface Shell { main: HTMLElement; setActive(route: string): void }

const item = (route: string, ico: string, name: string) =>
  `<a href="#/${route}" data-route="${route}"><span class="ico">${ico}</span>${name}</a>`;

const WIDE = new Set(["attention", "logit-lens", "steering"]);

function renderStatus(foot: HTMLElement, h: Health | null) {
  if (!h) {
    foot.innerHTML = `<span class="dot off"></span>backend offline<br><span class="mono">start the API on :8000</span>`;
    return;
  }
  foot.innerHTML = `<span class="dot"></span>${esc(h.model)} · ${esc(h.device)}${h.stub ? `<span class="badge">stub</span>` : ""}<br>` +
    `<span class="mono">${h.n_layers}L × ${h.n_heads}H · d=${h.d_model}</span>`;
}

export function mountShell(app: HTMLElement): Shell {
  const side = document.createElement("aside");
  side.className = "sidebar";
  side.innerHTML = `
    <div class="brand"><div class="brand-mark">X</div>LLM X-ray</div>
    <nav class="nav">${item("", "◎", "Overview")}</nav>
    <div class="nav-label">Tools</div>
    <nav class="nav">${item("tokenizer", "Tk", "Tokenizer cost lab")}${item("attention", "Ah", "Attention heads")}${item("logit-lens", "Ll", "Logit lens")}${item("steering", "St", "Steering lab")}</nav>
    <div class="nav-label">Research</div>
    <nav class="nav">${item("findings", "Fn", "Findings")}</nav>
    <div class="sidebar-foot"><span class="dot off"></span>checking backend…</div>`;
  const main = document.createElement("main");
  main.className = "main";
  app.append(side, main);

  const foot = side.querySelector<HTMLElement>(".sidebar-foot")!;
  let ctrl: AbortController | null = null;
  const check = () => {
    ctrl?.abort();
    ctrl = new AbortController();
    const c = ctrl;
    api.health(c.signal).then((h) => renderStatus(foot, h), () => { if (!c.signal.aborted) renderStatus(foot, null); });
  };
  check();
  setInterval(check, 15000);

  return {
    main,
    setActive(route) {
      side.querySelectorAll<HTMLAnchorElement>("a[data-route]").forEach((a) => {
        const on = a.dataset.route === route;
        a.classList.toggle("active", on);
        if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
      });
      main.classList.toggle("wide", WIDE.has(route));
      main.classList.toggle("findings", route === "findings");
    },
  };
}
