import {
  cacheBytes,
  compareHardware,
  type HardwareResult,
  benchmarkMismatches,
  deploymentFiles,
  fetchModel,
  ModelError,
  atBits,
  parseBenchmark,
  parserChoice,
  parseSpecs,
  planCapacity,
  presetSpecs,
  rankSettings,
  readBenchmark,
  weightBits,
  fixes,
  Problem,
  problemOf,
  type Fix,
  withVersion,
  madeOf,
  ENGINE_NAMES,
  type GgufVersion,
  withCustomGpu,
  type BenchmarkResult,
  type BenchmarkSetup,
  type Engine,
  type GpuTable,
  type MachineSpecs,
  type ModelInfo,
  type ModelKind,
  type Parallel,
  type Plan,
  type PlanOptions,
  type Presets,
  type Setting,
  type WeightBits,
  memoryGuide,
  type MemoryGuide,
} from "@bring-me-model/core";
import sglangBaseline from "../../../model-compose-standards/compose.yaml?raw";
import vllmBaseline from "../../../model-compose-standards/compose.vllm.yaml?raw";
import llamacppBaseline from "../../../model-compose-standards/compose.llamacpp.yaml?raw";
import gpuData from "../../../data/gpus.json";
import presetData from "../../../data/presets.json";

export const gpus = gpuData as GpuTable;
export const presets = presetData as Presets;

const load = (files: Record<string, string>, origin: BenchmarkResult["origin"]) =>
  Object.keys(files).sort().map((name): BenchmarkResult => ({ ...parseBenchmark(files[name]!), origin }));

/** Results kept in the repository, this project's own first. */
export const stored: BenchmarkResult[] = [
  ...load(import.meta.glob<string>("../../../data/benchmarks/*.json", { eager: true, query: "?raw", import: "default" }), "stored"),
  ...load(import.meta.glob<string>("../../../data/benchmarks/community/*.json", { eager: true, query: "?raw", import: "default" }), "community"),
];

/** The two questions the page answers. */
export type Question = "run" | "compare";

/** The GPU preset entry for a card described by hand. */
export const CUSTOM_GPU = "custom";
export const SAMPLE_MODEL = "Qwen/Qwen2.5-7B-Instruct";

/** Form values as typed; empty text means "not given". */
export interface Form {
  /** GPU preset, used only while no probe report is in use. */
  gpuModel: string;
  gpuCount: string;
  /** Used while gpuModel is CUSTOM_GPU. */
  gpuName: string;
  gpuMemory: string;
  gpuBandwidth: string;
  parallel: Parallel;
  /** "best" tries both and takes the one that serves more. */
  engine: Engine | "best";
  context: string;
  fp8: boolean;
  /** Bits per weight; empty takes the model as named, a number another version of it. */
  weights: "" | "16" | "8" | "4";
  /** The version of a GGUF model; empty takes the usual one. */
  gguf: string;
  /** Which of the two needs is used. */
  needBy: "requests" | "users";
  requests: string;
  users: string;
  /** Percent of the users active at the busiest time. */
  activeShare: string;
  /** Sizes and rate left empty are the usual ones for the kind of model. */
  input: string;
  output: string;
  images: string;
  audioSeconds: string;
  rate: string;
  minSpeed: string;
  firstToken: string;
  /** The visitor's own result. */
  benchmark: BenchmarkResult | null;
  port: string;
  environment: string;
  servedName: string;
  modelPath: string;
  /** The key itself is kept outside the form, so it never enters a link or a saved plan. */
  keyMode: "generate" | "own" | "none";
  /** "auto", "none", or a parser of the engine. */
  toolParser: string;
  reasoningParser: string;
  deterministic: boolean;
}

export const startForm: Form = {
  gpuModel: "NVIDIA L40S", gpuCount: "1", gpuName: "", gpuMemory: "", gpuBandwidth: "", parallel: "auto",
  engine: "sglang", context: "", fp8: false, weights: "", gguf: "", needBy: "requests", requests: "12", users: "50", activeShare: "100",
  input: "", output: "", images: "", audioSeconds: "", rate: "", minSpeed: "20", firstToken: "3", benchmark: null,
  port: "11502", environment: "prod", servedName: "", modelPath: "./models", keyMode: "generate", toolParser: "auto", reasoningParser: "auto", deterministic: false,
};

/** What one request is taken to be when its boxes are empty. */
export function usual(kind: ModelKind): { input: number; output: number; rate: number; images: number; audioSeconds: number } {
  const { image, embedding, speech } = presets.kinds;
  const text = presets.defaults;
  const base = { input: text.inputTokens, output: text.outputTokens, rate: text.requestsPerMinutePerUser, images: 0, audioSeconds: speech.audioSeconds };
  if (kind === "image") return { ...base, input: image.inputTokens, output: image.outputTokens, rate: image.requestsPerMinutePerUser, images: image.images };
  if (kind === "embedding") return { ...base, input: embedding.inputTokens, output: 0, rate: embedding.requestsPerMinutePerUser };
  return kind === "speech" ? { ...base, rate: speech.requestsPerMinutePerUser } : base;
}

/** The changes for another context. A request that was typed and is longer than it gives way to the usual one, which shrinks to fit. */
export function pickContext(form: Form, tokens: number): Partial<Form> {
  const { input, output } = usual("text");
  const fits = Number(form.input || input) + Number(form.output || output) <= tokens;
  return { context: String(tokens), ...(fits ? {} : { input: "", output: "" }) };
}

export const USE_CASES: Record<string, string> = { chat: "chat", rag: "documents", coding: "coding" };

/** The use case whose sizes these are; null when they are the visitor's own. */
export function useCaseOf(form: Form): string | null {
  const { input, output, rate } = usual("text");
  const now = [form.input || input, form.output || output, form.rate || rate].map(Number);
  return Object.entries(presets.workloads).find(([, w]) => w.inputTokens === now[0] && w.outputTokens === now[1] && w.requestsPerMinutePerUser === now[2])?.[0] ?? null;
}

/** The changes for a use case: its sizes and rate, and a context they fit in. */
export function pickUseCase(form: Form, name: string): Partial<Form> {
  const { inputTokens, outputTokens, requestsPerMinutePerUser } = presets.workloads[name]!;
  return {
    input: String(inputTokens), output: String(outputTokens), rate: String(requestsPerMinutePerUser),
    ...(Number(form.context) && Number(form.context) < inputTokens + outputTokens ? { context: "" } : {}),
  };
}

/** A model as typed or pasted: spaces never belong in one, and a link to its page names it too. */
export function modelName(text: string): string {
  const id = text.replace(/\s+/g, "");
  const path = id.replace(/^(https?:\/\/)?(www\.)?(huggingface\.co|hf\.co)\//i, "");
  return path === id ? id : path.split(/[?#]/)[0]!.split("/").slice(0, 2).join("/");
}
/** Digits only, or also a point; a comma stays, so that "1,5" is refused and not read as 15. */
export const numberText = (text: string, whole = false) => text.replace(whole ? /\D/g : /[^\d.,]/g, "");
/** Names in the files hold no spaces. */
export const plainName = (text: string) => text.trim().replace(/\s+/g, "-");

/** A number above zero from a box; `field` is the box to point at when it is not one. */
function optional(text: string, name: string, field: keyof Form): number | undefined {
  if (!text.trim()) return undefined;
  const value = Number(text);
  if (!(value > 0)) throw new Problem("INPUT", `${name} must be a number above zero.`, { why: `It says "${text.trim()}".`, next: field === "port" ? "Use a whole number from 1 to 65535." : "Type digits only, such as 12 or 0.5.", field });
  return value;
}

/** The box that a problem from the planner or the file maker is about. */
const BOXES: Record<string, keyof Form | "ownKey"> = { Context: "context", "served model name": "servedName", "model path": "modelPath", "Your API key": "ownKey" };
export const boxOf = ({ field }: Problem): string | null => (field === undefined ? null : BOXES[field] ?? field);

/** The GPU list, with the card described in the form when there is one. */
export function gpuTable(form: Form): GpuTable {
  if (form.gpuModel !== CUSTOM_GPU) return gpus;
  return withCustomGpu(gpus, {
    name: form.gpuName,
    memoryGB: optional(form.gpuMemory, "The GPU's memory", "gpuMemory") ?? 0,
    bandwidthGBs: optional(form.gpuBandwidth, "The GPU's memory speed", "gpuBandwidth") ?? 0,
  });
}

/** The machine: a probe report wins over the GPU chosen from the list. */
export function machineSpecs(report: string, form: Form): MachineSpecs {
  if (report) return parseSpecs(report);
  const table = gpuTable(form);
  return presetSpecs(table, form.gpuModel === CUSTOM_GPU ? table.gpus.at(-1)!.name : form.gpuModel, Number(form.gpuCount));
}

/** The need and sizes as core options, without the engine and parallel mode. */
function options(form: Form): PlanOptions {
  const byUsers = form.needBy === "users";
  const share = byUsers ? optional(form.activeShare, "The share of active users", "activeShare") : undefined;
  return {
    contextLength: optional(form.context, "The context", "context"),
    requests: byUsers ? undefined : optional(form.requests, "The number of requests at once", "requests"),
    users: byUsers ? optional(form.users, "The number of users", "users") : undefined,
    activeShare: share === undefined ? undefined : share / 100,
    inputTokens: optional(form.input, "The prompt size", "input"),
    outputTokens: optional(form.output, "The reply size", "output"),
    images: form.images.trim() === "0" ? 0 : optional(form.images, "The number of images", "images"),
    audioSeconds: optional(form.audioSeconds, "The length of a recording", "audioSeconds"),
    requestsPerMinutePerUser: optional(form.rate, "The number of requests a minute", "rate"),
    minTokensPerSecond: optional(form.minSpeed, "The slowest speed", "minSpeed"),
    maxFirstTokenSeconds: optional(form.firstToken, "The time to start replying", "firstToken"),
    benchmark: form.benchmark ?? undefined,
    stored,
    kvCacheDtype: form.fp8 ? "fp8" : "bfloat16",
  };
}

/** llama.cpp serves GGUF files on one GPU, so the choices for the other engines are left out. */
const formFor = (model: ModelInfo, form: Form): Form => (model.gguf ? { ...form, engine: "best", parallel: "auto", fp8: false } : form);

const engineOf = ({ engine }: Form): Engine | undefined => (engine === "best" ? undefined : engine);

export function makePlan(model: ModelInfo, report: string, typed: Form): Plan {
  const form = formFor(model, typed);
  const engine = engineOf(form);
  const { parallel } = form;
  const specs = machineSpecs(report, form);
  // GPUs picked from the list are all meant to be used; a server that was read may be shared, so there only as many as needed.
  if (parallel === "auto") return rankSettings(model, specs, gpuTable(form), presets, { ...options(form), engine, useAllGpus: !report })[0]!.plan;
  if (engine) return planCapacity(model, specs, gpuTable(form), presets, { ...options(form), engine, parallel });
  const both = (["sglang", "vllm"] as const).map((engine) => planCapacity(model, specs, gpuTable(form), presets, { ...options(form), engine, parallel }));
  return both.reduce((a, b) => (b.fit.fits && (!a.fit.fits || b.expectedRequests.value > a.expectedRequests.value) ? b : a));
}

/** GPU memory to load the model, for the need, and the most that helps; null when it cannot run at all. */
export function memoryFor(model: ModelInfo, report: string, typed: Form, plan: Plan): MemoryGuide | null {
  const form = formFor(model, typed);
  return memoryGuide(model, plan, machineSpecs(report, form), gpuTable(form), presets, options(form));
}

/** What would turn the answer into a yes. */
export function fixesFor(model: ModelInfo, report: string, typed: Form, plan: Plan): Fix[] {
  const form = formFor(model, typed);
  const parallel = form.parallel === "auto" ? undefined : form.parallel;
  return fixes(model, machineSpecs(report, form), gpuTable(form), presets, { ...options(form), engine: engineOf(form), parallel, useAllGpus: !report }, plan);
}

/** A suggestion as changes to the form. A GPU chosen from the list takes the place of the server that was read. */
export function applyFix(form: Form, change: NonNullable<Fix["change"]>): { form: Partial<Form>; report?: string } {
  if ("requests" in change) return { form: { needBy: "requests", requests: String(change.requests) } };
  if ("users" in change) return { form: { needBy: "users", users: String(change.users) } };
  if ("engine" in change) return { form: { engine: change.engine, parallel: "auto", ...(change.engine === "sglang" ? { fp8: false } : {}) } };
  if ("contextLength" in change) return { form: pickContext(form, change.contextLength) };
  if ("weights" in change) return { form: { weights: change.weights === 8 ? "8" : "4" } };
  if ("version" in change) return { form: { gguf: change.version } };
  if ("minTokensPerSecond" in change) return { form: { minSpeed: String(change.minTokensPerSecond) } };
  if ("gpu" in change) return { form: { gpuModel: gpus.gpus.some((g) => g.name === change.gpu) ? change.gpu : CUSTOM_GPU, gpuCount: String(change.count), parallel: "auto" }, report: "" };
  return { form: {} };
}

/** The model named, as planned. */
export interface Chosen {
  model: ModelInfo;
  /** Bits per weight it is planned at; null when that is not clear. */
  bits: WeightBits | null;
  /** True when its own weights can be planned at fewer bits. */
  others: boolean;
}

/** Reads the model that was named, and no other: `weights` only changes how its own weights are held. */
export async function chooseModel(id: string, weights: Form["weights"], token?: string, request: typeof fetch = keepingFetch, version = ""): Promise<Chosen> {
  const model = await fetchModel(id, { token, fetch: request, version: version || undefined });
  if (model.gguf) return { model, bits: null, others: false };
  const bits = weightBits(model.config);
  if (bits !== 16) return { model, bits, others: false };
  return weights === "8" || weights === "4" ? { model: atBits(model, weights === "8" ? 8 : 4), bits: Number(weights) as WeightBits, others: true } : { model, bits, others: true };
}

/** Every setting of the machine for this model, best first. */
export const settingsFor = (model: ModelInfo, report: string, form: Form): Setting[] =>
  rankSettings(model, machineSpecs(report, form), gpuTable(form), presets, options(form));

/** Every version of a GGUF model on this machine. `setting` is null for one that has to be chosen to be checked. */
export const versionsFor = (model: ModelInfo, report: string, form: Form): { version: GgufVersion; setting: Setting | null }[] =>
  model.gguf!.versions.map((version) => {
    const other = withVersion(model, version);
    return { version, setting: other && rankSettings(other, machineSpecs(report, form), gpuTable(form), presets, options(formFor(model, form)))[0]! };
  });

export interface GpuRow {
  gpu: string;
  memoryGB: number;
  bandwidthGBs: number;
  /** Null when the model cannot be planned on it at all; `reason` says why. */
  setting: Setting | null;
  reason: string;
}

/** The need on one server of each GPU, with the engine chosen in the form. */
/** GPUs and servers for a number of people or requests, the fewest GPUs first. The rest is as in the question. */
export function sizeHardware(model: ModelInfo, typed: Form, need: Pick<Form, "needBy" | "requests" | "users" | "activeShare">): HardwareResult {
  const form = { ...formFor(model, typed), ...need };
  if (!(need.needBy === "users" ? form.users : form.requests).trim()) throw new Problem("INPUT", "Type how many there will be.");
  return compareHardware(model, gpuTable(form), presets, { ...options(form), engine: engineOf(form), count: model.gguf ? 1 : undefined });
}

export function compareGpus(model: ModelInfo, typed: Form): GpuRow[] {
  const form = formFor(model, typed);
  const table = gpuTable(form);
  return table.gpus.map(({ name, memoryGB, bandwidthGBs }) => {
    const row = { gpu: name, memoryGB, bandwidthGBs };
    try {
      const specs = presetSpecs(table, name, Number(form.gpuCount));
      const setting = rankSettings(model, specs, table, presets, { ...options(form), engine: engineOf(form), useAllGpus: true })[0]!;
      return { ...row, setting, reason: `${setting.answer.title} ${setting.answer.because}` };
    } catch (error) {
      return { ...row, setting: null, reason: problemOf(error).message };
    }
  });
}

/** Answers from Hugging Face are kept while the page is open, so changing a choice asks for nothing twice. */
const kept = new Map<string, unknown>();
export const keepingFetch = (async (url: string, init?: RequestInit) => {
  // Pieces of a file are not JSON.
  if (new Headers(init?.headers).has("Range")) return fetch(url, init);
  const key = `${url} ${new Headers(init?.headers).has("Authorization")}`;
  if (kept.has(key)) return Response.json(kept.get(key));
  const response = await fetch(url, init);
  // What cannot be read is not kept; who asked for it says so.
  if (response.ok) await response.clone().json().then((data) => kept.set(key, data), () => {});
  return response;
}) as typeof fetch;

const BASELINES: Record<Engine, string> = { sglang: sglangBaseline, vllm: vllmBaseline, llamacpp: llamacppBaseline };
const baselineOf = (engine: Engine) => BASELINES[engine];

export function makeFiles(model: ModelInfo, report: string, plan: Plan, form: Form, apiKey?: string) {
  return deploymentFiles(baselineOf(plan.fit.engine), model, plan, machineSpecs(report, form), {
    port: optional(form.port, "The port", "port"),
    environment: plainName(form.environment).toLowerCase() || undefined,
    servedModelName: plainName(form.servedName) || undefined,
    modelPath: form.modelPath.trim() || undefined,
    apiKey,
    // Another engine may not know the one that was chosen.
    toolParser: parserChoice(plan.fit.engine, "tool", form.toolParser),
    reasoningParser: parserChoice(plan.fit.engine, "reasoning", form.reasoningParser),
    deterministic: form.deterministic && plan.fit.engine === "sglang",
  });
}

/** Reads a benchmark file for the setup on screen, refusing one that says it ran on another. */
export function loadResult(text: string, model: ModelInfo, report: string, plan: Plan, form: Form): BenchmarkResult {
  const { fit } = plan;
  const setup: BenchmarkSetup = {
    model: model.id, revision: model.revision, engine: fit.engine,
    image: imageOf(baselineOf(fit.engine)),
    kvCacheDtype: fit.kvCacheDtype, quantization: madeOf(model, fit), contextLength: fit.contextLength,
    gpuNames: machineSpecs(report, form).gpus.filter((g) => fit.gpuIds.includes(g.index)).map((g) => g.name),
    tpSize: fit.tpSize, dpSize: fit.dpSize,
  };
  const result = readBenchmark(text, setup);
  const { inputTokens, outputTokens } = result;
  const differs = benchmarkMismatches(result, { ...setup, inputTokens, outputTokens });
  if (differs.length) throw new Error(`That result is for another setup. It differs in: ${differs.join(", ")}.`);
  return result;
}
const imageOf = (baseline: string) => /ENGINE_IMAGE:-([^}]+)\}/.exec(baseline)![1]!;

/** How each GPU's memory is divided under the plan, in GiB. */
export function memoryParts({ fit }: Plan): { label: string; gib: number }[] {
  if (!fit.fits) return [];
  const total = fit.inputs.totalMiB / 1024;
  const weights = fit.weightsMiBPerGpu / 1024;
  const kv = cacheBytes(fit) / 1024 ** 3;
  return [
    { label: "Model weights", gib: weights },
    { label: "Room for requests", gib: kv },
    { label: "Kept by the engine or in use", gib: Math.max(0, total - weights - kv) },
  ];
}

const SHORT: Record<string, string> = {
  "RTX 6000 Ada Generation": "RTX 6000 Ada",
  "RTX PRO 5000 Blackwell": "RTX PRO 5000",
  "RTX PRO 6000 Blackwell": "RTX PRO 6000",
};
export function shortGpu(name: string): string {
  const plain = name.replace(/^NVIDIA /, "");
  return SHORT[plain] ?? plain;
}

export const engineName = (engine: Engine) => ENGINE_NAMES[engine];

/** How a setting uses its GPUs, in a few words. */
export function layoutText({ fit }: Plan): string {
  if (fit.tpSize * fit.dpSize === 1) return "1 GPU";
  if (fit.dpSize === 1) return `split over ${fit.tpSize} GPUs`;
  return fit.tpSize === 1 ? `${fit.dpSize} copies` : `${fit.dpSize} copies, ${fit.tpSize} GPUs each`;
}
