import { defineConfig, loadEnv } from "vite";

// API target: VITE_API_TARGET env var (see PLAN.md §3 ports). Default = real backend on :8000.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const target = env.VITE_API_TARGET || process.env.VITE_API_TARGET || "http://127.0.0.1:8000";
  return {
    server: { port: Number(env.VITE_PORT || process.env.VITE_PORT || 5173), strictPort: true, proxy: { "/api": { target, changeOrigin: true } } },
    preview: { proxy: { "/api": { target, changeOrigin: true } } },
  };
});
