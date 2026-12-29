import { builtinModules } from "node:module";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

// One CommonJS file with its dependencies inside, as the extension host expects.
export default defineConfig({
  plugins: [{
    // The command line's code finds its data in the repository, and here in the extension.
    name: "own-root",
    enforce: "pre",
    resolveId: (source, importer) => (source === "./root.js" && importer?.includes("/apps/cli/") ? fileURLToPath(new URL("src/root.ts", import.meta.url)) : null),
  }],
  build: {
    ssr: "src/extension.ts",
    outDir: "dist",
    target: "node22",
    rolldownOptions: {
      external: ["vscode", ...builtinModules, ...builtinModules.map((name) => `node:${name}`)],
      output: { format: "cjs", entryFileNames: "extension.js", codeSplitting: false },
    },
  },
  ssr: { noExternal: true },
});
