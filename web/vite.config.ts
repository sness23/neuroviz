import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base: './' makes the built dist/ work from any path or file:// URL,
// so a bundle directory can be opened directly without a server.
//
// DATA_URL env var (set in dev) proxies /bundles → a remote published bundle,
// so you can dev against neuroviz.example/bundles/llama-3-8b/run_xxx without
// re-running the extractor locally.

const dataUrl = process.env.DATA_URL;

export default defineConfig({
  base: "./",
  plugins: [react()],
  server: {
    port: 5173,
    proxy: dataUrl
      ? {
          "/bundles": {
            target: dataUrl,
            changeOrigin: true,
            rewrite: (path) => path.replace(/^\/bundles/, ""),
          },
        }
      : undefined,
  },
});
