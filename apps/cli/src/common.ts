import { execFileSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { parseArgs } from "node:util";
import {
  answer,
  explainPlan,
  explainSteps,
  atBits,
  QUANTIZATION_VALUES,
  quantizations,
  newApiKey,
  weightBits,
  capacityOf,
  fetchModel,
  lettersToTokens,
  parseBenchmark,
  fixes,
  problemOf,
  hideSecrets,
  ModelError,
  weightsAlone,
  type MachineSpecs,
  type MemoryAmount,
  Problem,
  type Fix,
  parseSpecs,
  planCapacity,
  REQUEST_WORDS,
  presetSpecs,
  rankSettings,
  withCustomGpu,
  type BenchmarkResult,
  ENGINE_NAMES,
  type Engine,
  type GpuTable,
  type KvCacheDtype,
  type ModelInfo,
  type Parallel,
  type Plan,
  type Presets,
  type RankOptions,
} from "@bring-me-model/core";
import { type System } from "@bring-me-model/runner";
import { remember, type About } from "./issue.js";
import type { Prompts } from "./prompts.js";
import { ADDED, ROOT } from "./root.js";
import type { Screen } from "./opening.js";

export interface Io {
  out: (line: string) => void;
  err: (line: string) => void;
  env: Record<string, string | undefined>;
  fetch?: typeof fetch;
  system?: System;
  confirm?: (message: string) => Promise<boolean>;
  /** Only there when a person is at the terminal. */
  prompts?: Prompts;
  /** Only there when the output is a terminal. */
  screen?: Screen;
  /** Empties the terminal, where it can. */
  clear?: () => void;
  /** This machine's report, when it is not to be probed. */
  probe?: () => string;
  /** What followed "--": options for the engine itself. */
  engineOptions?: string[];
}

export { ADDED, ROOT };
export const BASELINES: Record<Engine, string> = { sglang: "compose.yaml", vllm: "compose.vllm.yaml", llamacpp: "compose.llamacpp.yaml" };

export const OPTIONS = {
  help: { type: "boolean", short: "h" },
  version: { type: "boolean" },
  verbose: { type: "boolean" },
  follow: { type: "boolean", short: "f" },
  specs: { type: "string" },
  engine: { type: "string" },
  context: { type: "string" },
  tp: { type: "string" },
  dp: { type: "string" },
  parallel: { type: "string" },
  gpu: { type: "string" },
  "gpu-count": { type: "string" },
  "fp8-kv": { type: "boolean" },
  weights: { type: "string" },
  gguf: { type: "string" },
  "api-key": { type: "string" },
  workload: { type: "string" },
  requests: { type: "string" },
  users: { type: "string" },
  "active-share": { type: "string" },
  "gpu-memory": { type: "string" },
  "gpu-bandwidth": { type: "string" },
  gpus: { type: "string" },
  input: { type: "string" },
  output: { type: "string" },
  "input-letters": { type: "string" },
  "output-letters": { type: "string" },
  command: { type: "boolean" },
  folder: { type: "string" },
  model: { type: "string" },
  images: { type: "string" },
  "audio-seconds": { type: "string" },
  kind: { type: "string" },
  "min-speed": { type: "string" },
  rate: { type: "string" },
  "measured-speed": { type: "string" },
  "measured-requests": { type: "string" },
  json: { type: "boolean" },
  explain: { type: "boolean" },
  out: { type: "string" },
  port: { type: "string" },
  environment: { type: "string" },
  "served-name": { type: "string" },
  "model-path": { type: "string" },
  image: { type: "string" },
  "max-running": { type: "string" },
  "max-queued": { type: "string" },
  "trust-remote-code": { type: "boolean" },
  "tool-parser": { type: "string" },
  "reasoning-parser": { type: "string" },
  deterministic: { type: "boolean" },
  force: { type: "boolean" },
  name: { type: "string" },
  "gpu-id": { type: "string" },
  memory: { type: "string" },
  "dry-run": { type: "boolean" },
  start: { type: "boolean" },
  yes: { type: "boolean", short: "y" },
  watch: { type: "boolean" },
  log: { type: "string" },
  "show-key": { type: "boolean" },
  "benchmark": { type: "string" },
  "recording": { type: "string" },
  "first-token": { type: "string" },
  "max-concurrency": { type: "string" },
  "system": { type: "string" },
  "question": { type: "string" },
  "reply": { type: "string" },
  "turn": { type: "string" },
  "chunks": { type: "string" },
  "chunk-size": { type: "string" },
  "history": { type: "string" },
  "tools": { type: "string" },
  "task": { type: "string" },
  "call": { type: "string" },
  "result": { type: "string" },
  "step": { type: "string" },
} as const;

export type Values = ReturnType<typeof parseArgs<{ options: typeof OPTIONS }>>["values"];

/** A positive number; "k" means 1024, as in 32k. */
export function number(text: string | undefined, name: string, whole = true): number | undefined {
  if (text === undefined) return undefined;
  const match = /^(\d+(?:\.\d+)?)(k)?$/i.exec(text);
  const value = match ? Number(match[1]) * (match[2] ? 1024 : 1) : NaN;
  if (!(value > 0) || (whole && !Number.isInteger(value))) throw new Error(`--${name} needs a ${whole ? "whole number" : "number"} above zero, not "${text}".`);
  return value;
}

export function probe(): string {
  return execFileSync("sh", [join(ROOT, "probe/probe.sh"), process.cwd()], { encoding: "utf8" });
}

export const data = (name: string) => JSON.parse(readFileSync(join(ROOT, "data", name), "utf8"));
export const presets = data("presets.json") as Presets;

export const isCustomGpu = (values: Values) => values["gpu-memory"] !== undefined || values["gpu-bandwidth"] !== undefined;

/** The GPU list, with the user's own GPU when one is described. */
export function gpuTable(values: Values): GpuTable {
  const table = data("gpus.json") as GpuTable;
  if (!isCustomGpu(values)) return table;
  return withCustomGpu(table, {
    name: values.gpu,
    memoryGB: number(values["gpu-memory"], "gpu-memory", false) ?? 0,
    bandwidthGBs: number(values["gpu-bandwidth"], "gpu-bandwidth", false) ?? 0,
  });
}

/** The preset when --gpu is given, else the report file, else a probe of this machine. */
export function machine(values: Values, table: GpuTable, here = probe) {
  const name = isCustomGpu(values) ? table.gpus.at(-1)!.name : values.gpu;
  if (name === undefined) {
    if (values["gpu-count"] !== undefined) throw new Error("--gpu-count needs --gpu.");
    return parseSpecs(values.specs ? readFileSync(values.specs, "utf8") : here());
  }
  if (values.specs) throw new Error("Give --specs or --gpu, not both.");
  return presetSpecs(table, name, number(values["gpu-count"], "gpu-count") ?? 1);
}

/** The engine asked for; undefined means try both. */
export function engineOf(values: Values): Engine | undefined {
  const { engine } = values;
  if (engine === undefined || engine === "best") return undefined;
  if (engine !== "sglang" && engine !== "vllm" && engine !== "llamacpp") throw new Error(`--engine must be sglang, vllm, llamacpp or best, not "${engine}".`);
  return engine;
}

export const givenBenchmark = (values: Values) =>
  values.benchmark ? parseBenchmark(readFileSync(values.benchmark, "utf8")) : undefined;

export const BENCHMARKS = join(ROOT, "data/benchmarks");
const COMMUNITY = join(BENCHMARKS, "community");

/** Results that come with the application, and those added here: this project's own first, then those people added. */
export function storedBenchmarks(): BenchmarkResult[] {
  const from = (folder: string, origin: BenchmarkResult["origin"]) =>
    (existsSync(folder) ? readdirSync(folder) : [])
      .filter((name) => name.endsWith(".json"))
      .sort()
      .map((name) => {
        try {
          return { ...parseBenchmark(readFileSync(join(folder, name), "utf8")), origin };
        } catch (error) {
          throw new Error(`${join(folder, name)} cannot be read. ${problemOf(error).message}`);
        }
      });
  return [...from(BENCHMARKS, "stored"), ...[...new Set([COMMUNITY, ADDED])].flatMap((folder) => from(folder, "community"))];
}

/** Tokens given directly, or worked out from letters. */
export function sizeOf(values: Values, name: "input" | "output"): number | undefined {
  const letters = number(values[`${name}-letters`], `${name}-letters`);
  if (letters === undefined) return number(values[name], name);
  if (values[name] !== undefined) throw new Error(`Give --${name} or --${name}-letters, not both.`);
  return lettersToTokens(letters);
}

/** Memory on each GPU, as in 26, 26GB or 55%. */
export function memoryOf(text: string | undefined): MemoryAmount | undefined {
  if (text === undefined) return undefined;
  const [, value, unit] = /^(\d+(?:\.\d+)?)\s*(Gi?B|%)?$/i.exec(text.trim()) ?? [];
  if (!(Number(value) > 0) || (unit === "%" && Number(value) > 100)) throw new Problem("INPUT", `--memory cannot be "${text}".`, { next: "Give GiB or a share of each GPU, as in --memory 26 or --memory 55%.", field: "GPU memory" });
  return { value: Number(value), unit: unit === "%" ? "%" : "GB" };
}

/** Everything but the machine, model, engine and the user's own benchmark. */
export function needs(values: Values) {
  const share = number(values["active-share"], "active-share", false);
  if (share !== undefined && values.users === undefined) throw new Error("--active-share needs --users.");
  return {
    kvCacheDtype: (values["fp8-kv"] ? "fp8" : "bfloat16") as KvCacheDtype,
    contextLength: number(values.context, "context"),
    memory: memoryOf(values.memory),
    parallel: values.parallel as Parallel | undefined,
    tpSize: number(values.tp, "tp"),
    dpSize: number(values.dp, "dp"),
    workload: values.workload,
    requests: number(values.requests, "requests"),
    users: number(values.users, "users"),
    activeShare: share === undefined ? undefined : share / 100,
    inputTokens: sizeOf(values, "input"),
    outputTokens: sizeOf(values, "output"),
    images: values.images === "0" ? 0 : number(values.images, "images"),
    audioSeconds: number(values["audio-seconds"], "audio-seconds", false),
    minTokensPerSecond: number(values["min-speed"], "min-speed", false),
    requestsPerMinutePerUser: number(values.rate, "rate", false),
    maxFirstTokenSeconds: number(values["first-token"], "first-token", false),
    stored: storedBenchmarks(),
  };
}

export function rankOptions(values: Values): RankOptions {
  return { ...needs(values), engine: engineOf(values), engineImage: values.image, benchmark: givenBenchmark(values) };
}

export const hub = (io: Io) => ({ token: io.env.HF_TOKEN || undefined, fetch: io.fetch });

/**
 * Reads from Hugging Face, and asks the person for their key when the model needs one. The key stays in this
 * program and the download it starts; it is not written anywhere.
 */
export async function withKey<T>(io: Io, read: () => Promise<T>): Promise<T> {
  for (;;) {
    try {
      return await read();
    } catch (error) {
      // A name that is not found is most often misspelt, so a key is only asked for when there is none yet.
      if (!io.prompts || !(error instanceof ModelError) || error.reason === "unsupported" || (error.reason === "not-found" && io.env.HF_TOKEN)) throw error;
      io.out([error.title, error.why, error.reason === "gated" ? error.next : ""].filter(Boolean).join(" "));
      if (error.reason === "not-found" && (await io.prompts.pick("Is it a private model?", [{ value: "no", name: "No, go back" }, { value: "yes", name: "Yes, I have a key for it" }])) !== "yes") throw error;
      const key = await askKey(io.prompts);
      if (!key) throw error;
      io.env.HF_TOKEN = key;
    }
  }
}

export const askKey = (prompts: Prompts): Promise<string | undefined> =>
  prompts.secret("Your Hugging Face key (from huggingface.co/settings/tokens; it is not stored):");

export const readModel = (id: string, io: Io, values: Pick<Values, "weights" | "gguf"> = {}): Promise<ModelInfo> => withKey(io, () => findModel(id, io, values));

/** The model that was named, and no other: --weights only changes how its own weights are held. */
async function findModel(id: string, io: Io, { weights, gguf }: Pick<Values, "weights" | "gguf"> = {}): Promise<ModelInfo> {
  const model = await fetchModel(id, { ...hub(io), version: gguf });
  if (gguf !== undefined && !model.gguf) throw new Error(`${id} holds no GGUF files, so --gguf does not apply.`);
  if (gguf !== undefined || weights === undefined || weights === "16") return model;
  if (weights === "8" || weights === "4") return atBits(model, weights === "8" ? 8 : 4);
  if (weights === "fp8") return atBits(model, 8);
  if (!QUANTIZATION_VALUES.includes(weights)) throw new Error("--weights must be 16, 8 or 4.");
  const ready = (await quantizations(model, hub(io))).filter((q) => q.id && q.value === weights);
  throw new Problem("INPUT", `The engine cannot make ${weights} weights while loading.`, {
    why: "Such a version is a model of its own, and only the model you name is used.",
    next: ready.length ? `To use it, name it: ${ready.map((q) => q.id).join(", ")}.` : "Use --weights 8, or leave it out.", field: "Quantization",
  });
}

/** The engine settings that change how it answers, not how much fits. */
export const answering = (values: Values) => ({ toolParser: values["tool-parser"], reasoningParser: values["reasoning-parser"], deterministic: values.deterministic === true });

export async function makePlan(id: string, values: Values, io: Io, known: { specs?: MachineSpecs; model?: ModelInfo } = {}) {
  const engine = engineOf(values);
  const table = gpuTable(values);
  const specs = known.specs ?? machine(values, table);
  const speed = number(values["measured-speed"], "measured-speed", false);
  const atRequests = number(values["measured-requests"], "measured-requests");
  if ((speed === undefined) !== (atRequests === undefined)) {
    throw new Error("--measured-speed and --measured-requests must be given together.");
  }
  if (values.engine === "best" && speed !== undefined) throw new Error("A measured speed belongs to one engine: name it.");
  const options = needs(values);
  const benchmark = givenBenchmark(values);
  const model = known.model ?? (await readModel(id, io, values));
  const plan =
    values.engine === "best"
      ? rankSettings(model, specs, table, presets, rankOptions(values))[0]!.plan
      : planCapacity(model, specs, table, presets, {
          ...options,
          engine,
          measured: speed !== undefined ? { requests: atRequests!, tokensPerSecond: speed } : undefined,
          engineImage: values.image,
          benchmark,
        });
  return { model, plan, specs };
}

export function explain(plan: Plan, model: ModelInfo, io: Io): void {
  io.out("\nHow these figures were worked out:");
  for (const { title, text } of explainSteps(plan)) io.out(`  ${title}: ${text}`);
  io.out("\nThe formulas:");
  io.out(`KV capacity: ${plan.fit.kvCapacityTokens} tokens; weights per GPU: ${plan.fit.weightsMiBPerGpu} MiB`);
  for (const item of explainPlan(plan, model)) {
    const inputs = Object.entries(item.inputs).map(([name, value]) => `${name}=${Number(value.toFixed(3))}`);
    io.out(`\n${item.name}: ${item.value} ${item.unit}`);
    io.out(`  ${item.formula}`);
    io.out(`  where ${inputs.join(", ")}`);
    io.out(`  ${item.source}`);
  }
}

/** The options that make a change. */
export function flagsOf({ change }: Fix): string {
  if (!change || "model" in change) return "";
  const flags = "gpu" in change ? `--gpu "${change.gpu.replace(/^NVIDIA /, "")}" --gpu-count ${change.count}`
    : Object.entries(change).map(([name, value]) => `--${{ contextLength: "context", version: "gguf", minTokensPerSecond: "min-speed" }[name] ?? name} ${value}`).join(" ");
  return `  (${flags})`;
}

export function report(plan: Plan, model: ModelInfo, specs: MachineSpecs, values: Values, io: Io): void {
  const { fit } = plan;
  const { headline, because } = answer(plan);
  io.out(headline);
  io.out(because);
  if (fit.fits) {
    const { expectedRequests, theoreticalRequests, expectedUsers, theoreticalUsers } = capacityOf(plan);
    const { inputTokens, outputTokens, images, audioSeconds } = plan.workings;
    const how = plan.speedBasis;
    io.out(`\n${"".padEnd(20)}${"Expected".padEnd(12)}Hardware limit`);
    const things = REQUEST_WORDS[fit.kind];
    io.out(`${`${things[0]!.toUpperCase()}${things.slice(1)} at once`.padEnd(20)}${String(expectedRequests).padEnd(12)}${theoreticalRequests}`);
    io.out(`${"Active users".padEnd(20)}${String(expectedUsers).padEnd(12)}${theoreticalUsers}`);
    io.out(`\nExpected is ${how}. The hardware limit is not reached in practice. A request is ${
      audioSeconds !== null ? `a recording of ${audioSeconds} s` : plan.perSecond ? `a text of ${inputTokens} tokens` : `${inputTokens} + ${outputTokens} tokens${images?.count ? `, ${images.tokens} of them for ${images.count} image(s)` : ""}`
    }; if each filled the context, ${plan.guaranteedRequests.value} would fit.`);
  }
  const engine = values.engine === "best" ? undefined : fit.engine;
  const help = fixes(model, specs, gpuTable(values), presets, { ...rankOptions(values), engine }, plan);
  if (help.length) io.out(["\nWhat you can do:", ...help.map((fix) => `  - ${fix.text}${flagsOf(fix)}`), ""].join("\n"));
  const copies = fit.dpSize > 1 ? ` (${fit.dpSize} copies on ${fit.tpSize} each)` : "";
  io.out(`Model: ${model.id}${model.gguf ? ` ${model.gguf.version}` : ""}`);
  io.out(`Setup: ${ENGINE_NAMES[fit.engine]}, ${fit.gpuIds.length || 1} GPU(s)${copies} [${fit.gpuIds.join(", ")}], context ${fit.contextLength}`);
  for (const line of [...fit.warnings, ...plan.notes]) io.out(`Note: ${line}`);
}

/** Asks on the terminal. Anything but y or yes, including no input at all, means no. */
export const askOnTerminal = async (message: string): Promise<boolean> => /^y(es)?$/i.test(await askLine(`${message}\nProceed? [y/N] `));

/** One line from the terminal; empty when there is no input. */
function askLine(question: string): Promise<string> {
  return new Promise((resolve) => {
    const input = createInterface({ input: process.stdin, output: process.stdout });
    let answer = "";
    input.on("close", () => resolve(answer.trim()));
    input.question(question, (reply) => {
      answer = reply;
      input.close();
    });
  });
}

export function apiKeyOf(values: Values, io: Io, number = ""): string | undefined {
  const mode = values["api-key"] ?? "generate";
  if (mode === "generate") return newApiKey();
  if (mode === "none") return undefined;
  if (mode !== "env") throw new Error("--api-key must be generate, none or env. Put your own key in BMM_API_KEY, not on the command line.");
  const name = `BMM_API_KEY${number}`;
  if (!io.env[name]) throw new Error(`--api-key env needs the key in ${name}.`);
  return io.env[name];
}

export function writeFolder(folder: string, files: Record<string, string>, force?: boolean): void {
  // Check everything first, so a refusal leaves no half-written folder.
  const existing = Object.keys(files).filter((name) => existsSync(join(folder, name)));
  if (existing.length && !force) throw new Error(`${existing.join(", ")} already exist in ${folder}. Use --force to overwrite.`);
  mkdirSync(folder, { recursive: true });
  for (const [name, content] of Object.entries(files)) {
    // .env can hold the API key, so only its owner may read it.
    writeFileSync(join(folder, name), content, { mode: name === ".env" ? 0o600 : 0o666 });
    if (name === ".env") chmodSync(join(folder, name), 0o600);
  }
}

export const baselineOf = (engine: Engine) => readFileSync(join(ROOT, "model-compose-standards", BASELINES[engine]), "utf8");

/** Says what went wrong, why, and what to do; technical text only with --verbose. */
export function fail(error: unknown, io: Io, verbose: boolean, about: About = {}): void {
  const { code, title, why, next, details } = problemOf(error);
  const say = (text: string) => io.err(hideSecrets(text, io.env.HF_TOKEN, io.env.BMM_API_KEY));
  say(`Error: ${title}`);
  if (why) say(`  ${why}`);
  if (error instanceof ModelError && error.weightBytes) say(`  ${weightsAlone(error.weightBytes, (data("gpus.json") as GpuTable).gpus)}`);
  if (next) say(`  What to do: ${next}`);
  if (verbose && details) say(`  Details (${code}):\n${details.trim().replace(/^/gm, "    ")}`);
  else say(`  Code: ${code}${details ? ". Add --verbose for the technical details." : ""}`);
  if (remember(error, io, about)) say(`  ${code === "MODEL-UNSUPPORTED" ? "To ask for this model" : "To tell us about it"}: bring-me-model issue`);
}
