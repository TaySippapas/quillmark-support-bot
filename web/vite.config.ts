/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` serves the UI on :5173 and forwards /api to the Python server on :8000.
// `npm run build` writes web/dist, which the Python server then serves itself.
// `npm test` runs the *.test.ts(x) files in a simulated browser (jsdom).
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  test: {
    environment: "jsdom",
    setupFiles: ["src/test-setup.ts"],
  },
});
