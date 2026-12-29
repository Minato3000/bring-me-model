import type { Engine, Fit } from "./types.js";

/** How a model's layers divide into global ones, which keep every token, and local ones, which keep the latest few. */
export interface Windows {
  global: { layers: number; kvHeads: number; headDim: number };
  local: { layers: number; kvHeads: number; headDim: number };
  window: number;
}

/**
 * Models whose local layers each engine keeps apart, read in SGLang v0.5.16 (model_config.py, overrides.py)
 * and vLLM v0.32.0 (the model files). Any other model keeps every token in every layer there: SGLang does so
 * for Gemma 2 and 3, for example.
 */
const GEMMA4 = ["Gemma4ForCausalLM", "Gemma4ForConditionalGeneration", "Gemma4UnifiedForConditionalGeneration"];
const MIMO = ["MiMoV2ForCausalLM", "MiMoV2FlashForCausalLM"];
const APART: Record<Exclude<Engine, "llamacpp">, Set<string>> = {
  sglang: new Set([...GEMMA4, ...MIMO, "GptOssForCausalLM", "LagunaForCausalLM", "MellumForCausalLM"]),
  vllm: new Set([
    ...GEMMA4, ...MIMO, "GptOssForCausalLM", "LagunaForCausalLM", "Gemma2ForCausalLM", "Gemma3ForCausalLM", "Gemma3ForConditionalGeneration",
    "Gemma3nForCausalLM", "Gemma3nForConditionalGeneration", "Cohere2ForCausalLM", "Exaone4ForCausalLM", "LlamaForCausalLM", "MistralForCausalLM",
  ]),
};
/** Every how many layers one is global, for configs that do not list their layers (Transformers' defaults). */
const EVERY: Record<string, number> = { gemma2: 2, gpt_oss: 2, gemma3: 6, gemma3_text: 6, cohere2: 4 };

const number = (value: unknown): number | null => (typeof value === "number" && value > 0 ? value : null);

/** Which layers are local, in order; null when the config does not say. */
function localLayers(config: Record<string, unknown>): boolean[] | null {
  const layers = number(config.num_hidden_layers) ?? 0;
  const { layer_types: types, hybrid_layer_pattern: pattern } = config;
  if (Array.isArray(types)) return types.every((t) => t === "sliding_attention" || t === "full_attention") ? types.slice(0, layers).map((t) => t === "sliding_attention") : null;
  if (Array.isArray(pattern)) return pattern.slice(0, layers).map((p) => p === 1);
  const every = number(config.sliding_window_pattern) ?? EVERY[String(config.model_type)];
  return every ? Array.from({ length: layers }, (_, i) => (i + 1) % every !== 0) : null;
}

/** The division an engine makes; null when it keeps every token in every layer. */
export function windowsOf(engine: Engine, architecture: string | undefined, config: Record<string, unknown>, shape: { kvHeads: number; headDim: number }): Windows | null {
  if (engine === "llamacpp" || !architecture || !APART[engine].has(architecture)) return null;
  const window = number(config.sliding_window_size) ?? number(config.sliding_window);
  let local = localLayers(config);
  if (!window || !local) return null;
  // The last layers of small Gemma models read the cache of earlier ones; SGLang sets memory aside for them all the same.
  if (engine === "vllm") local = local.slice(0, local.length - (number(config.num_kv_shared_layers) ?? 0));
  let locals = local.filter(Boolean).length;
  let globals = local.length - locals;
  if (!locals || !globals) return null;
  if (engine === "vllm") {
    // vLLM gives memory to groups of equally many layers and fills up the last one.
    const [few, many] = [Math.min(locals, globals), Math.max(locals, globals)];
    const group = many < few * 1.5 ? many : few;
    [locals, globals] = [Math.ceil(locals / group) * group, Math.ceil(globals / group) * group];
  }
  // Gemma 4 names its global layers' sizes apart, MiMo its local ones'. A head's size is the mean of its key and value.
  const mean = (key: unknown, value: unknown, other: number) => { const k = number(key) ?? other; return (k + (number(value) ?? k)) / 2; };
  return {
    global: { layers: globals, kvHeads: number(config.num_global_key_value_heads) ?? shape.kvHeads, headDim: number(config.global_head_dim) ?? mean(config.head_dim, config.v_head_dim, shape.headDim) },
    local: { layers: locals, kvHeads: number(config.swa_num_key_value_heads) ?? shape.kvHeads, headDim: mean(config.swa_head_dim, config.swa_v_head_dim, shape.headDim) },
    window,
  };
}

/** Tokens vLLM reads in one step by default (arg_utils.py). */
export const vllmBatch = (totalMiB: number): number => (totalMiB >= 160 * 1024 ? 16384 : totalMiB >= 70 * 1024 ? 8192 : 2048);

/** The most tokens one request keeps in local layers. */
export const keptTokens = (engine: Engine, window: number): number =>
  // SGLang holds the end of the prompt until the reply is finished, beside the reply's own window, which it trims every 128
  // tokens. vLLM trims in blocks.
  engine === "sglang" ? 2 * window + 128 : window + 32;

/**
 * SGLang sets memory for local layers aside when it starts, as a share of the tokens the global layers hold.
 * This is the share with which the most requests of a size fit, and one that fills the context.
 */
export function localRatio(poolBytes: number, globalBytes: number, localBytes: number, sizes: { tokens: number; context: number; kept: number; work: number }): number {
  const { context, kept, work } = sizes;
  for (const tokens of [Math.min(sizes.tokens, context), context]) {
    const each = Math.min(tokens, kept);
    const requests = Math.floor((poolBytes - work * localBytes) / (tokens * globalBytes + each * localBytes));
    const local = Math.max(requests * each, kept) + work;
    const global = (poolBytes - local * localBytes) / globalBytes;
    if (global >= context) return Math.min(1, Math.ceil((local / global) * 1000) / 1000);
  }
  return 1;
}

type Sized = Pick<Fit, "kvBytesPerTokenPerGpu" | "stateBytesPerRequest" | "local">;

/** Memory one request of a size takes on each GPU. */
export const requestBytes = (fit: Sized, tokens: number): number =>
  tokens * fit.kvBytesPerTokenPerGpu + fit.stateBytesPerRequest + (fit.local ? Math.min(tokens, fit.local.keptTokens) * fit.local.bytesPerToken : 0);

/** Memory on each GPU for the requests of one copy together. */
export const cacheBytes = (fit: Sized & Pick<Fit, "kvCapacityTokens">): number =>
  fit.kvCapacityTokens * fit.kvBytesPerTokenPerGpu + (fit.local ? (fit.local.poolTokens ?? fit.local.workTokens) * fit.local.bytesPerToken : 0);

/** Requests of a size that one copy of a model with local layers holds. */
export function requestsWithLocal(fit: Sized & Pick<Fit, "kvCapacityTokens">, tokens: number): number {
  const { poolTokens, workTokens, keptTokens: kept } = fit.local!;
  if (poolTokens === null) return Math.floor((fit.kvCapacityTokens * fit.kvBytesPerTokenPerGpu) / requestBytes(fit, tokens));
  return Math.max(0, Math.min(Math.floor(fit.kvCapacityTokens / tokens), Math.floor((poolTokens - workTokens) / Math.min(tokens, kept))));
}

/** Whether one request that fills the context fits. */
export const holdsOne = (fit: Sized & Pick<Fit, "kvCapacityTokens">, context: number): boolean =>
  fit.local ? requestsWithLocal(fit, context) >= 1 : fit.kvCapacityTokens >= context;
