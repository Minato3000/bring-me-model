import { askHub, HUB } from "./hub.js";
import { engineQuantizes, runsOn } from "./fit.js";
import type { ModelInfo, ModelKind } from "./types.js";
import { Problem } from "./problem.js";

/** A Hub search hit. Nobody has reviewed it; downloads say nothing about quality. */
export interface SearchResult {
  id: string;
  downloads: number;
  gated: boolean;
  licence: string | null;
}

/** Models by name: every kind, or one. Those the engines can load come first, then by downloads. */
export async function searchModels(
  query: string,
  options: { token?: string; fetch?: typeof fetch; limit?: number; kind?: ModelKind } = {},
): Promise<FoundModel[]> {
  if (!query.trim()) throw new Error("Type something to search for.");
  const { kind, limit = 20 } = options;
  const lists = await Promise.all((kind ? TASKS[kind] : [null]).map((task) => listModels(new URLSearchParams({
    search: query.trim(),
    ...(task ? { pipeline_tag: task } : {}),
    sort: "downloads",
    direction: "-1",
    // More are asked for than shown, so that loadable models are not lost behind files for other engines.
    limit: String(limit * 3),
    full: "true",
    config: "true",
  }), options)));
  return lists.flat().map((hit) => ({ ...toResult(hit), ...describe(hit) }))
    .sort((a, b) => Number(b.use === "yes") - Number(a.use === "yes") || b.downloads - a.downloads).slice(0, limit);
}

/** A search hit with what it is, as far as its page tells. */
export interface FoundModel extends SearchResult {
  /** In a few words: "text", "GGUF", "makes speech" ... */
  what: string;
  /** Whether one of the engines can load it. */
  use: "yes" | "no";
}

const TASKS: Record<ModelKind, string[]> = {
  text: ["text-generation"],
  image: ["image-text-to-text", "any-to-any"],
  embedding: ["feature-extraction", "sentence-similarity"],
  speech: ["automatic-speech-recognition"],
};
const NAMES: Record<string, string> = {
  "text-generation": "text", "image-text-to-text": "images and text", "any-to-any": "images and text",
  "feature-extraction": "embedding", "sentence-similarity": "embedding", "automatic-speech-recognition": "speech to text",
  "text-to-speech": "makes speech", "text-to-audio": "makes sound", "text-to-image": "makes images", "image-to-image": "makes images",
  "text-to-video": "makes video", "image-to-video": "makes video", "image-text-to-video": "makes video",
};

function describe({ id, tags = [], siblings = [], config, pipeline_tag: task, library_name: library }: Hit): Pick<FoundModel, "what" | "use"> {
  const has = (pattern: RegExp) => siblings.some(({ rfilename }) => pattern.test(rfilename));
  const loads = has(/^(config|params)\.json$/) && has(/^((model|consolidated).*\.safetensors|pytorch_model.*\.bin)$/);
  const architecture = config?.architectures?.[0];
  const name = NAMES[task ?? ""];
  if (!loads && has(/\.gguf$/i)) {
    return [undefined, "text", "images and text"].includes(name) && !/embed|rerank/i.test(id) ? { what: "GGUF", use: "yes" } : { what: "GGUF, type not supported", use: "no" };
  }
  if (name?.startsWith("makes")) return { what: name, use: "no" };
  if (task === "text-ranking" || tags.includes("text-classification") || /SequenceClassification/.test(architecture ?? "")) {
    return { what: /rank/i.test(`${id} ${task}`) ? "reranker" : "classifier", use: "no" };
  }
  if (has(/^adapter_config\.json$/) && !loads) return { what: "add-on (LoRA)", use: "no" };
  if (library === "mlx" || tags.includes("mlx")) return { what: "MLX, for Apple", use: "no" };
  if (!loads) return { what: has(/\.onnx$/) ? "ONNX" : "other format", use: "no" };
  // A model in Mistral's own format has no config.json, and so no type here.
  if (!architecture && has(/^config\.json$/)) return { what: "type not stated", use: "no" };
  const what = name ?? "model";
  const known = task === "automatic-speech-recognition" ? /^(Whisper|Qwen3ASR)/.test(architecture ?? "")
    : (["sglang", "vllm"] as const).some((engine) => runsOn(engine, architecture, config ?? {}));
  return known ? { what, use: "yes" } : { what: `${what}, type not supported`, use: "no" };
}

interface Hit {
  id: string;
  downloads?: number;
  gated?: unknown;
  tags?: string[];
  pipeline_tag?: string;
  library_name?: string;
  siblings?: { rfilename: string }[];
  config?: { architectures?: string[] } & Record<string, unknown>;
}

async function listModels(params: URLSearchParams, options: { token?: string; fetch?: typeof fetch }): Promise<Hit[]> {
  return askHub(`${HUB}/api/models?${params}`, options, (response) => response.json());
}

const toResult = (hit: Hit): SearchResult => ({
  id: hit.id,
  downloads: hit.downloads ?? 0,
  gated: Boolean(hit.gated),
  licence: hit.tags?.find((tag) => tag.startsWith("license:"))?.slice("license:".length) ?? null,
});

/** Bits per weight. */
export type WeightBits = 16 | 8 | 4;

/** Formats that both engines load; GGUF, MLX, bitsandbytes and NVFP4 are left out. */
const FORMATS = ["awq", "gptq", "compressed-tensors", "fp8", "auto-round", "autoround"];

/** Bits per weight of a model as published: 16 unless its config says it is quantized. Null when it does not say how far. */
export function weightBits(config: Record<string, unknown>): WeightBits | null {
  const quantization = config.quantization_config as Record<string, any> | undefined;
  if (!quantization) return 16;
  const groups = Object.values(quantization.config_groups ?? {}) as { weights?: { num_bits?: number } }[];
  const bits = quantization.bits ?? quantization.w_bit ?? groups[0]?.weights?.num_bits ?? (quantization.quant_method === "fp8" ? 8 : null);
  return bits === 4 || bits === 8 ? bits : null;
}

/**
 * Ready-made quantized versions of a model, the original publisher's first, then by downloads. They are models of
 * their own: they are listed for a person to name, and never used in the place of the one that was named.
 */
export async function findQuantized(
  id: string,
  bits: 8 | 4,
  options: { token?: string; fetch?: typeof fetch } = {},
): Promise<SearchResult[]> {
  return pickQuantized(id, bits, await quantizedHits(id, options)).map(toResult);
}

const quantizedHits = (id: string, options: { token?: string; fetch?: typeof fetch }): Promise<Hit[]> =>
  listModels(new URLSearchParams({ filter: `base_model:quantized:${id}`, sort: "downloads", direction: "-1", limit: "100", full: "true" }), options);

function pickQuantized(id: string, bits: 8 | 4, hits: Hit[]): Hit[] {
  const [author, name] = id.toLowerCase().split("/") as [string, string];
  const fits = ({ id: other, tags = [] }: Hit) => {
    const text = [other, ...tags].join(" ").toLowerCase();
    const marks = bits === 4 ? /4-bit|int4|w4a|awq/ : /8-bit|int8|fp8/;
    return (
      other.toLowerCase().split("/")[1]!.includes(name) && tags.includes("safetensors") &&
      !/gguf|mlx|bitsandbytes|bnb|nvfp4/.test(text) && FORMATS.some((f) => text.includes(f)) && marks.test(text) &&
      // Some carry both marks; the name decides.
      !(bits === 4 ? /int8|fp8/ : /int4|awq|4bit/).test(other.toLowerCase())
    );
  };
  const own = (hit: Hit) => Number(hit.id.toLowerCase().startsWith(`${author}/`));
  return hits.filter(fits).sort((a, b) => own(b) - own(a) || (b.downloads ?? 0) - (a.downloads ?? 0));
}

/** The model that was named, with its own weights at fewer bits. A quantized model stays as it was published. */
export function atBits(model: ModelInfo, bits: 8 | 4): ModelInfo {
  if (model.gguf) throw new Problem("INPUT", "A GGUF model has versions, not a number of bits.", { next: `Choose one of its versions, such as ${model.gguf.version}.`, field: "Quantization" });
  const now = weightBits(model.config);
  if (now === bits) return model;
  if (now !== 16) throw new Problem("INPUT", `${model.id} is already quantized${now ? `, at ${now}-bit` : ""}.`, { why: "It can only be used as it is published.", next: "Leave the quantization out.", field: "Quantization" });
  return { ...model, quantizeTo: bits };
}

/** One way to have a model's weights at fewer bits. */
export interface Quantization {
  /** "fp8", "awq", "gptq-int4" ... */
  value: string;
  /** "FP8", "AWQ", "GPTQ" ... */
  method: string;
  bits: 8 | 4;
  /** The ready-made version, a model of its own; null when the engine makes it from the named one while loading. */
  id: string | null;
}

/** Every value that names a method. */
export const QUANTIZATION_VALUES = ["fp8", "int8", "gptq-int8", "autoround-int8", "awq", "gptq-int4", "int4", "autoround-int4"];

function methodOf({ id, tags = [] }: Hit, bits: 8 | 4): Pick<Quantization, "value" | "method"> {
  // The name says it best; the tags name the file format too.
  for (const text of [id.toLowerCase().split("/")[1]!, tags.join(" ").toLowerCase()]) {
    if (/fp8/.test(text) && bits === 8) return { value: "fp8", method: "FP8" };
    if (/awq/.test(text) && bits === 4) return { value: "awq", method: "AWQ" };
    if (/gptq/.test(text)) return { value: `gptq-int${bits}`, method: "GPTQ" };
    if (/auto-?round/.test(text)) return { value: `autoround-int${bits}`, method: "AutoRound" };
    if (/int[48]|w[48]a/.test(text)) break;
  }
  return { value: `int${bits}`, method: `INT${bits}` };
}

/** Words that a quantized copy adds to the name. Any other word means that the model itself was changed. */
const PLAIN_COPY = /^([-_.]*(quantized|dynamic|static|fp8|awq|gptq|auto-?round|int[48]|w[48]a\d+|w[48]|[48]-?bits?|g\d+|\d+g|channel|block|a?sym))*$/;

/**
 * The ways to have a model with full weights at fewer bits: FP8 made by the engine first, then one ready-made
 * version of each method. Empty for one that is already quantized.
 */
export async function quantizations(model: ModelInfo, options: { token?: string; fetch?: typeof fetch } = {}): Promise<Quantization[]> {
  if (model.gguf || weightBits(model.config) !== 16) return [];
  const name = model.id.toLowerCase().split("/")[1]!;
  const hits = (await quantizedHits(model.id, options)).filter((hit) => {
    const other = hit.id.toLowerCase().split("/")[1]!;
    return other.startsWith(name) && PLAIN_COPY.test(other.slice(name.length));
  });
  const found: Quantization[] = [];
  for (const bits of [8, 4] as const) {
    for (const hit of pickQuantized(model.id, bits, hits)) {
      const way = methodOf(hit, bits);
      if (!found.some((f) => f.value === way.value)) found.push({ ...way, bits, id: hit.id });
    }
  }
  const order = ({ value }: Quantization) => QUANTIZATION_VALUES.indexOf(value);
  found.sort((a, b) => order(a) - order(b));
  return [...(engineQuantizes(model) ? [{ value: "fp8", method: "FP8", bits: 8 as const, id: null }] : []), ...found];
}
