import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The app is served by the WebHUD itself (webhud_app.py), same origin as the /v1 routes it reads.
// In development the dev server forwards those routes to a WebHUD on this machine.
const WEBHUD = process.env.WEBHUD_URL ?? "http://127.0.0.1:8787";

export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist", assetsDir: "assets", sourcemap: false, chunkSizeWarningLimit: 700 },
  server: {
    fs: { allow: [".."] },   // the route contract lives in ../contracts
    proxy: { "/v1": WEBHUD, "/healthz": WEBHUD, "/desk": WEBHUD, "/hud": WEBHUD, "/metrics": WEBHUD },
  },
});
