import type { GgufValues } from "./gguf-header.js";
import type { ModelInfo } from "./types.js";

export interface GgufVersion {
  /** The quantization, e.g. "Q4_K_M"; the file name where one repository holds several models. */
  name: string;
  bytes: number;
  /** One file, or its parts in order. */
  files: string[];
}

/** A repository of GGUF files, which are made for llama.cpp. */
export interface GgufRepo {
  /** The model the files were made from, when the page names one. */
  original: string | null;
  /** One entry per quantization, smallest first. */
  versions: GgufVersion[];
}

/** One version of such a repository, as read from the start of its file. */
export interface GgufModel extends GgufRepo {
  version: string;
  bytes: number;
  files: string[];
  /** How many weights the model has, when Hugging Face says. */
  weights?: number;
  /** llama.cpp's name for the model type. */
  architecture: string;
  layers: number;
  /** Values the cache keeps for each token, over all layers. */
  valuesPerToken: number;
  /** Fixed memory of each request besides: layers that look back over a short window, or keep a state. */
  bytesPerRequest: number;
  /** The repository also has an image encoder, which is not used here. */
  readsImages: boolean;
}

/** Image encoders, helpers for faster writing and calibration data, which are not models by themselves. */
const HELPER = /mmproj|imatrix|(^|[-_.])(mtp|draft|eagle3?|dflash)[-_.]/i;
const VERSION = /(?:^|[-_.])((?:UD-)?(?:I?Q|TQ)\d\w*|BF16|F16|F32)$/i;

interface Repo {
  siblings?: { rfilename: string; size?: number }[];
  tags?: string[];
  cardData?: { base_model?: string | string[] };
}

export function readGguf(info: Repo): GgufRepo {
  const found = new Map<string, { bytes: number; files: string[] }>();
  for (const { rfilename, size = 0 } of info.siblings ?? []) {
    const file = rfilename.split("/").pop()!;
    if (!/\.gguf$/i.test(file) || HELPER.test(file)) continue;
    const whole = file.replace(/\.gguf$/i, "").replace(/[-_.]\d{5}-of-\d{5}$/, "");
    const { bytes, files } = found.get(whole) ?? { bytes: 0, files: [] };
    found.set(whole, { bytes: bytes + size, files: [...files, rfilename].sort() });
  }
  const short = (whole: string) => VERSION.exec(whole)?.[1]?.toUpperCase() ?? whole;
  const names = [...found.keys()].map(short);
  const versions = [...found].map(([whole, rest]) => {
    const name = short(whole);
    // One repository can hold several models; then the whole name tells them apart.
    return { name: names.filter((n) => n === name).length > 1 ? whole : name, ...rest };
  });
  const bases = [info.cardData?.base_model ?? []].flat();
  const tagged = (start: string) => info.tags?.find((t) => t.startsWith(start) && t.slice(start.length).split("/").length === 2)?.slice(start.length);
  const original = tagged("base_model:quantized:") ?? bases[0] ?? null;
  return {
    original: original && /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/.test(original) ? original : null,
    versions: versions.sort((a, b) => a.bytes - b.bytes),
  };
}

/** The version to start with: the common 4-bit one, or what comes closest. */
export function usualVersion(versions: GgufVersion[]): GgufVersion | undefined {
  for (const wanted of [/Q4_K_M/i, /Q4_K/i, /Q4/i, /Q5/i, /Q8/i]) {
    const found = versions.find(({ name }) => wanted.test(name));
    if (found) return found;
  }
  return versions[0];
}

/** The same model planned with another version; null when the repository holds several models, which can differ in more than size. */
export function withVersion(model: ModelInfo, { name, bytes, files }: GgufVersion): ModelInfo | null {
  if (!model.gguf || (name !== model.gguf.version && !model.gguf.versions.every((v) => VERSION.test(`-${v.name}`)))) return null;
  return { ...model, fileBytes: bytes, gguf: { ...model.gguf, version: name, bytes, files } };
}

/** Tokens llama.cpp reads at a time by default, which it adds to a sliding window. */
const BATCH = 512;
/** Types whose other layers keep a state in place of a cache. */
const WITH_STATE = ["qwen3next", "qwen35", "qwen35moe", "qwen4exp"];

/** What the header says about the cache, with 16 bits a value; null when it does not say enough. */
export function cacheOf(values: GgufValues): Pick<GgufModel, "architecture" | "layers" | "valuesPerToken" | "bytesPerRequest"> | null {
  const architecture = String(values["general.architecture"] ?? "");
  const get = (name: string) => values[`${architecture}.${name}`];
  const number = (name: string) => (typeof get(name) === "number" ? (get(name) as number) : 0);
  /** A value that can be one for all layers or a list with one for each. */
  const at = (name: string, layer: number) => { const v = get(name); return Array.isArray(v) ? v[layer] : v; };
  const layers = number("block_count");
  if (!layers || !number("embedding_length") || !at("attention.head_count", 0)) return null;
  const interval = number("full_attention_interval");
  const hasState = (layer: number) =>
    WITH_STATE.includes(architecture) && Boolean(at("attention.recurrent_layers", layer) ?? (interval > 0 && (layer + 1) % interval !== 0));

  let valuesPerToken = 0;
  let bytesPerRequest = 0;
  // The last layers of some models read the cache of earlier ones.
  for (let layer = 0; layer < layers - number("attention.shared_kv_layers"); layer++) {
    if (hasState(layer)) {
      const inner = number("ssm.inner_size");
      // The state, and the convolution's last inputs, in 32 bits.
      bytesPerRequest += inner * number("ssm.state_size") * 4 + 3 * inner * Math.max(0, number("ssm.conv_kernel") - 1) * 4;
      continue;
    }
    const heads = Number(at("attention.head_count", layer));
    const kvHeads = Number(at("attention.head_count_kv", layer) ?? heads);
    const each = heads ? number("embedding_length") / heads : 0;
    const pattern = get("attention.sliding_window_pattern");
    const sliding = Array.isArray(pattern) && pattern[layer] === true && number("attention.sliding_window") > 0;
    const length = (name: string) => (sliding && number(`${name}_swa`)) || number(name) || each;
    const perToken = kvHeads * (length("attention.key_length") + length("attention.value_length"));
    if (sliding) bytesPerRequest += perToken * 2 * (number("attention.sliding_window") + BATCH);
    else valuesPerToken += perToken;
  }
  return valuesPerToken > 0 ? { architecture, layers, valuesPerToken, bytesPerRequest } : null;
}

/** Why this file is not a model that writes text; null when it is one. */
export function notText(values: GgufValues): [title: string, why: string, next: string] | null {
  const architecture = String(values["general.architecture"] ?? "");
  if (values[`${architecture}.pooling_type`] || values[`${architecture}.attention.causal`] === false || /bert|embed|encoder/.test(architecture)) {
    return ["This GGUF model does not write text.", "GGUF embedding models and rerankers are not supported yet.", "Look for the original model."];
  }
  return null;
}
