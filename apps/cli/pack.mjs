// Makes apps/cli/npm: the command as one package that needs nothing else from the repository.
import { spawnSync } from "node:child_process";
import { chmodSync, cpSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { build } from "vite";

const at = (path) => fileURLToPath(new URL(path, import.meta.url));
const json = (path) => JSON.parse(readFileSync(at(path), "utf8"));
const { version, license, author, dependencies } = json("package.json");
const { yaml } = json("../../packages/core/package.json").dependencies;

rmSync(at("npm"), { recursive: true, force: true });
await build({
  root: at("."),
  configFile: false,
  logLevel: "warn",
  plugins: [{
    name: "own-root",
    enforce: "pre",
    resolveId: (source) => (source === "./root.js" ? at("src/root.npm.ts") : null),
  }],
  build: { ssr: "src/main.ts", outDir: "npm/dist", target: "node22", rolldownOptions: { output: { entryFileNames: "main.js", codeSplitting: false } } },
  ssr: { noExternal: [/^@bring-me-model\//], external: ["yaml", "@inquirer/prompts"] },
});
chmodSync(at("npm/dist/main.js"), 0o755);
for (const path of ["data", "model-compose-standards", "probe", "LICENSE"]) cpSync(at(`../../${path}`), at(`npm/${path}`), { recursive: true });
cpSync(at("README.md"), at("npm/README.md"));

const repository = "https://github.com/Minato3000/bring-me-model";
writeFileSync(at("npm/package.json"), `${JSON.stringify({
  name: "bring-me-model",
  version,
  description: "Know if a model will run, and how well, before you deploy it. Plan, load and manage LLMs on your own NVIDIA GPUs with SGLang, vLLM and llama.cpp.",
  keywords: ["llm", "gpu", "sglang", "vllm", "llama.cpp", "huggingface", "docker-compose", "self-hosted"],
  license,
  author,
  homepage: `${repository}#readme`,
  bugs: `${repository}/issues`,
  repository: { type: "git", url: `git+${repository}.git` },
  type: "module",
  bin: { "bring-me-model": "dist/main.js" },
  files: ["dist", "data", "model-compose-standards", "probe"],
  engines: { node: ">=22" },
  dependencies: { "@inquirer/prompts": dependencies["@inquirer/prompts"], yaml },
}, null, 2)}\n`);
process.exitCode = spawnSync("npm", ["pack", "--silent"], { cwd: at("npm"), stdio: "inherit" }).status ?? 1;
