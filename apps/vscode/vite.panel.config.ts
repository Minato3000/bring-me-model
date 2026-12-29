import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The panel's page, loaded from the extension's own folder.
export default defineConfig({
  plugins: [react()],
  base: "./",
  build: { outDir: "media/panel", emptyOutDir: true, assetsInlineLimit: 0, rolldownOptions: { input: "panel.html" } },
});
