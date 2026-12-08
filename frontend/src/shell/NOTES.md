# Shell / home / logit lens (D)

- Default logit-lens prompt: "Paris is the capital of" (GPT-2 small top-1 " France", 33.4%; "The capital of France is" gives " now", so unsuitable).
- Default tracked token: the API only returns `track` when `track_token` is set, so the first Run makes a second request with the final layer's top-1 at the last position.
- Sidebar widths: `setActive` toggles `.main.wide` (attention, logit-lens, steering: 1320px) and `.main.findings` (1280px).

## Requests
- Contract: let `/api/logit-lens` return a default `track` (final-layer top-1 at the last position) when `track_token` is null; that removes the second request.
- Real backend should return JSON `{error}` on 5xx; the UI treats a bare "HTTP 5xx" (e.g. Vite proxy with backend down) as "backend not reachable".
