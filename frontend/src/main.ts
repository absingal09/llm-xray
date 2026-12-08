// Hash router. FROZEN: pages plug in by exporting `mount(el): cleanup` from their own folder.
import "./styles/tokens.css";
import { mountShell } from "./shell";
import * as home from "./shell/home";
import * as tokenizer from "./tools/tokenizer";
import * as attention from "./tools/attention";
import * as logitLens from "./tools/logit-lens";
import * as steering from "./tools/steering";
import * as findings from "./findings/page";

export type Cleanup = () => void;
export interface Page { mount(el: HTMLElement): Cleanup }

export const ROUTES: Record<string, Page> = {
  "": home,
  tokenizer,
  attention,
  "logit-lens": logitLens,
  steering,
  findings,
};

const shell = mountShell(document.getElementById("app")!);
let cleanup: Cleanup | null = null;

function render() {
  const route = location.hash.replace(/^#\/?/, "").split("?")[0];
  const page = ROUTES[route] ?? ROUTES[""];
  cleanup?.();
  shell.setActive(ROUTES[route] ? route : "");
  shell.main.innerHTML = "";
  shell.main.scrollTop = 0;
  window.scrollTo(0, 0);
  cleanup = page.mount(shell.main);
}

window.addEventListener("hashchange", render);
render();
