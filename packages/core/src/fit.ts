import { canCopy } from "./copy.js";
import { Problem } from "./problem.js";
import { fitGguf } from "./gguf-fit.js";
import { isEncoder, kindOf, languageConfig, quantizedBytes } from "./kind.js";
import { KNOWN } from "./known.js";
import { holdsOne, keptTokens, localRatio, requestBytes, requestsWithLocal, vllmBatch, windowsOf } from "./windows.js";
import { ENGINE_NAMES, type Engine, type Fit, type FitOptions, type Gpu, type MachineSpecs, type MemoryAmount, type ModelInfo } from "./types.js";

const MiB = 1024 * 1024;
const DEFAULT_CONTEXT = 32768;
const TP_SIZES = [1, 2, 4, 8];
// Margins measured with SGLang v0.5.16 on an L40S (Qwen2.5-7B); they keep estimates on the low side.
/** Free memory taken by the CUDA context before SGLang measures what is free (524 MiB measured). */
const CUDA_CONTEXT_MIB = 600;
/** Loaded weights exceed the parameter bytes (0.8% measured). */
export const WEIGHT_OVERHEAD = 1.01;
/**
 * More where they are split over GPUs (2.4% measured, two L40S) come with an image encoder
 * (3.7% measured, Qwen2.5-VL-3B) or are made smaller by the engine (3.6% measured, Qwen2.5-7B on
 * SGLang): with 1%, capacity came out 0.3% to 0.4% too high.
 */
export const weightMargin = (tp: number, image: boolean, made: boolean): number => (image || made ? 1.04 : tp > 1 ? 1.03 : WEIGHT_OVERHEAD);
/** vLLM's default --gpu-memory-utilization. */
const VLLM_MAX_UTILIZATION = 0.92;
/**
 * vLLM memory besides weights and KV cache (activations, CUDA graphs). 2 GiB proved too little
 * with 256 running requests (capacity was 0.6% above what the engine allocated).
 */
const VLLM_NON_KV_MIB = 2560;

/** Architectures whose KV cache follows the standard formula. Others get a warning. */
const STANDARD_ARCHITECTURES = new Set([
  "LlamaForCausalLM",
  "MistralForCausalLM",
  "MixtralForCausalLM",
  "Phi3ForCausalLM",
  "Qwen2ForCausalLM",
  "Qwen2MoeForCausalLM",
  "Qwen3ForCausalLM",
  "Qwen3MoeForCausalLM",
  // Images and text, around the language models above.
  "Qwen2VLForConditionalGeneration",
  "Qwen2_5_VLForConditionalGeneration",
  "Qwen3VLForConditionalGeneration",
  "Qwen3VLMoeForConditionalGeneration",
  "Mistral3ForConditionalGeneration",
  "PixtralForConditionalGeneration",
  // Embeddings and speech: read from SGLang's source; BGE-M3 and Whisper were run on an L40S.
  "BertModel",
  "XLMRobertaModel",
  "MistralModel",
  "WhisperForConditionalGeneration",
  "Qwen3ASRForConditionalGeneration",
  // Hybrid: read from both engines' source; the 4B model was run on SGLang (capacity 1% above the estimate).
  "Qwen3_5ForCausalLM",
  "Qwen3_5ForConditionalGeneration",
  "Qwen3_5MoeForCausalLM",
  "Qwen3_5MoeForConditionalGeneration",
]);

/** Whether an engine's image has code for a model type, or can run it through Transformers or the model's own code. */
export function runsOn(engine: Exclude<Engine, "llamacpp">, architecture: string | undefined, config: Record<string, unknown>): boolean {
  if (!architecture || config.auto_map) return true;
  const { native, fallback } = KNOWN[engine];
  // Embedding models are often saved without their last layer: Qwen3Model is Qwen3ForCausalLM.
  return [architecture, architecture.replace(/Model$/, "ForCausalLM")].some((name) => native.has(name) || fallback.has(name));
}

/** SGLang keeps this part of its memory free for the image encoder (server_args.py); used for both engines. */
const VISION_SHARE = 0.05;
/**
 * Working space of a text encoder in SGLang, for each 1024 of its width. BGE-M3 took about 0.9 GiB on an L40S with full
 * batches of 16384 tokens, SGLang's most at a time; the rest is a margin.
 */
const ENCODER_WORK_MIB = 1536;
/** Prompt tokens SGLang reads at a time beside other models: a small step, so a small reserve. */
export const SHARED_PREFILL = 2048;
export const CUDA_MIB = CUDA_CONTEXT_MIB;

/** SGLang v0.5.16's --mamba-full-memory-ratio: fixed-state memory against KV memory. */
const SGLANG_STATE_RATIO = 0.9;
/** States SGLang may hold for one request, counting copies kept for its prefix cache; assumed. */
const SGLANG_STATES_PER_REQUEST = 3;

/**
 * Hybrid models (Qwen 3.5) mix full attention with linear attention, whose layers keep one state of
 * fixed size per request instead of a growing cache. Shapes and types are those in the engines' source.
 */
function hybrid(config: Record<string, unknown>): { cacheLayers: number; stateBytes: number } | null {
  const types = config.layer_types;
  if (!Array.isArray(types) || !types.includes("linear_attention")) return null;
  if (!types.every((t) => t === "linear_attention" || t === "full_attention")) return null;
  const n = (name: string) => positive(config[name], name);
  const [keyHeads, valueHeads] = [n("linear_num_key_heads"), n("linear_num_value_heads")];
  const [keyDim, valueDim] = [n("linear_key_head_dim"), n("linear_value_head_dim")];
  // The recurrent state is kept in float32, the convolution window in bfloat16.
  const recurrent = valueHeads * valueDim * keyDim * 4;
  const window = (2 * keyDim * keyHeads + valueDim * valueHeads) * (n("linear_conv_kernel_dim") - 1) * 2;
  const cacheLayers = types.filter((t) => t === "full_attention").length;
  return { cacheLayers, stateBytes: (types.length - cacheLayers) * (recurrent + window) };
}

/** Whether an engine can make 8-bit weights of this model while loading it. */
export const engineQuantizes = (model: ModelInfo): boolean => !model.mistralFormat && kindOf(model) !== "speech" && !isEncoder(model);

/** Requests of one size that run together, over all copies. */
export function requestsOf(fit: Omit<Fit, "guaranteedRequests">, tokens: number): number {
  // llama.cpp sets the whole context aside for each request, however short.
  if (fit.engine === "llamacpp") tokens = fit.contextLength;
  if (fit.local) return fit.dpSize * requestsWithLocal(fit, tokens);
  const shared = fit.stateSlots === null ? fit.stateBytesPerRequest / fit.kvBytesPerTokenPerGpu : 0;
  return fit.dpSize * Math.min(Math.floor(fit.kvCapacityTokens / (tokens + shared)), fit.stateSlots ?? Infinity);
}

const DTYPE_BYTES: Record<string, number> = {
  F64: 8, I64: 8, F32: 4, I32: 4, BF16: 2, F16: 2, I16: 2, I8: 1, U8: 1, BOOL: 1,
};

/** Bytes of weights once loaded with --dtype=bfloat16. */
function weightBytes(model: ModelInfo): number {
  // Quantized checkpoints keep their stored format.
  if (model.config.quantization_config && model.fileBytes) return model.fileBytes;
  if (!Object.keys(model.parameters).length && model.fileBytes) {
    // Files saved in 32 bits are cast down as well (measured: BGE-M3 takes 1.10 of its 2.27 GB).
    return model.fileBytes / (model.config.torch_dtype === "float32" ? 2 : 1);
  }
  let total = 0;
  for (const [dtype, count] of Object.entries(model.parameters)) {
    const bytes = DTYPE_BYTES[dtype];
    if (bytes === undefined) {
      if (model.fileBytes) return model.fileBytes;
      throw new Problem("MODEL-UNSUPPORTED", "This model cannot be checked.", { why: `Its weights are stored as ${dtype}, whose size is not known here.`, next: "Choose another model." });
    }
    // Floating-point weights wider than bfloat16 are cast down.
    total += count * (dtype === "F32" || dtype === "F64" ? 2 : bytes);
  }
  return total;
}

/** Prompt tokens SGLang reads in one step by default, by GPU memory in GiB. */
const prefillTokens = (gib: number): number => (gib < 35 ? 2048 : gib < 60 ? 4096 : gib < 160 ? 8192 : 16384);

/**
 * Memory SGLang v0.5.16 keeps outside the static pool for activations and CUDA graphs,
 * following its own default heuristic (server_args.py).
 */
function reserveMiB(gpuTotalMiB: number, tp: number, shared = false): number {
  // Beside other models it is started with the smallest settings.
  const gib = shared ? 0 : gpuTotalMiB / 1024;
  const prefillChunk = prefillTokens(gib);
  const decodeBatch = gib < 20 ? 8 : gib < 35 ? (tp < 4 ? 24 : 80) : gib < 60 ? (tp < 4 ? 32 : 160) : gib < 160 ? (tp < 4 ? 256 : 512) : 512;
  // The final 256 MiB covers prefill graph buffers.
  const reserve = 512 + prefillChunk * 1.5 + (tp / 8) * 1024 + decodeBatch * 2 + 256;
  return gib > 60 ? Math.max(reserve, 10 * 1024) : reserve;
}

function positive(value: unknown, name: string): number {
  if (typeof value !== "number" || !(value > 0)) {
    throw new Problem("MODEL-UNSUPPORTED", "This model cannot be checked.", { why: `Its config.json gives no usable "${name}", so the memory it needs cannot be worked out.`, next: "Choose another model." });
  }
  return value;
}

interface Layout {
  tp: number;
  dp: number;
}

/** The splits to try, in order; the first whose copy holds one request is used. */
function layouts(options: FitOptions, gpus: number, usable: (tp: number) => boolean): Layout[] {
  const mode = options.parallel ?? "auto";
  const { tpSize, dpSize } = options;
  if (!["auto", "tensor", "data", "both"].includes(mode)) {
    throw new Error(`Parallel mode must be auto, tensor, data or both, not "${mode}".`);
  }
  if (dpSize !== undefined && !(Number.isInteger(dpSize) && dpSize >= 1)) {
    throw new Error("The number of copies (data parallel) must be a whole number above zero.");
  }
  // With no GPU the report is refused below, whatever the mode.
  if (gpus === 0) return [];
  if (mode === "data" && (tpSize ?? 1) !== 1) throw new Error("The mode data does not split the model. Leave tensor parallel at 1.");
  if (mode === "tensor" && (dpSize ?? 1) !== 1) throw new Error("The mode tensor runs one copy. Leave data parallel at 1.");
  if (mode === "both" && (tpSize === 1 || dpSize === 1)) throw new Error("The mode both needs tensor parallel and data parallel of at least 2.");
  const needed = { auto: 1, tensor: 2, data: 2, both: 4 }[mode];
  if (gpus < needed) throw new Error(`The parallel mode ${mode} needs at least ${needed} GPUs. This machine has ${gpus}.`);

  const sizes = tpSize !== undefined ? [tpSize] : TP_SIZES.filter(usable);
  let list: Layout[];
  if (mode === "data") list = [{ tp: 1, dp: dpSize ?? gpus }];
  else if (mode === "tensor") list = [{ tp: sizes.at(-1)!, dp: 1 }];
  else if (mode === "both") {
    list = sizes.filter((tp) => tp > 1).map((tp) => ({ tp, dp: dpSize ?? Math.floor(gpus / tp) })).filter((l) => l.dp > 1);
  } else list = sizes.map((tp) => ({ tp, dp: dpSize ?? 1 }));

  const possible = list.filter((l) => l.tp * l.dp <= gpus && (mode !== "tensor" || l.tp > 1));
  if (!possible.length) {
    throw new Error(`This model cannot be divided over ${gpus} GPU${gpus === 1 ? "" : "s"} with the sizes given. ${mode === "auto" ? "Leave tensor and data parallel empty" : "Use the parallel mode auto"}, and a way that works is picked.`);
  }
  return possible;
}

const notKnown = (architecture: string | undefined) =>
  `This model type (${architecture}) is not known to the SGLang and vLLM versions used here. Its Hugging Face page names the engine it needs.`;

/** The numbers of the config that size the cache. A new model type may write them another way, so then the type is what to report. */
function shapeOf(model: ModelInfo, config: Record<string, unknown>, architecture: string | undefined) {
  try {
    const mixed = hybrid(config);
    const heads = positive(config.num_attention_heads, "num_attention_heads");
    return {
      mixed,
      layers: mixed?.cacheLayers || positive(config.num_hidden_layers, "num_hidden_layers"),
      heads,
      kvHeads: positive(config.num_key_value_heads ?? heads, "num_key_value_heads"),
      headDim: positive(config.head_dim ?? positive(config.hidden_size, "hidden_size") / heads, "head_dim"),
    };
  } catch (error) {
    if (!runsOn("sglang", architecture, model.config) && !runsOn("vllm", architecture, model.config)) throw new Problem("MODEL-UNSUPPORTED", "No engine here can run this model.", { why: notKnown(architecture), next: "Choose another model." });
    throw error;
  }
}

/** Memory in GiB, from MiB. */
export const gb = (mib: number): string => { const n = mib / 1024; return n < 10 ? n.toFixed(1).replace(/\.0$/, "") : String(Math.round(n)); };

export const memoryIn = ({ value, unit }: MemoryAmount, totalMiB: number): number => (unit === "GB" ? value * 1024 : (value / 100) * totalMiB);

/** Why the memory is not enough, and whether that is because of others using the GPU. */
export function memoryShort(gpus: Gpu[], weightsMiB: number, request: { tokens: number; mib: number }): { why: string; busy: boolean } {
  const sum = (of: (gpu: Gpu) => number) => gpus.reduce((all, gpu) => all + of(gpu), 0);
  const [total, free] = [sum((g) => g.memoryTotalMiB), sum((g) => g.memoryFreeMiB)];
  const inUse = free < total * 0.9;
  const cards = gpus.length === 1 ? "the card has" : `the ${gpus.length} cards have`;
  const has = `${cards} ${gb(total)} GiB${gpus.length > 1 ? " together" : ""}${inUse ? `, of which ${gb(free)} GiB are free` : ""}`;
  const why = weightsMiB >= free * 0.9
    ? `The model alone takes about ${gb(weightsMiB)} GiB, and ${has}.`
    : `The model takes about ${gb(weightsMiB)} GiB, and ${has}. What is left does not hold one request of ${request.tokens} tokens, which takes ${gb(request.mib)} GiB.`;
  return { why, busy: inUse && weightsMiB + request.mib < total * 0.85 };
}

/** What stands in the way on this machine whatever the engine, and what could not be checked. */
export function machineProblems(model: ModelInfo, specs: MachineSpecs): { errors: string[]; warnings: string[] } {
  const errors: string[] = [];
  const warnings: string[] = [];
  if (model.fileBytes && specs.diskFreeMiB !== null && model.fileBytes / MiB > specs.diskFreeMiB) {
    errors.push(`The download takes about ${gb(model.fileBytes / MiB)} GiB, and ${gb(specs.diskFreeMiB)} GiB are free.`);
  }
  if (specs.preset) {
    warnings.push(
      `Assumes ${specs.gpus.length} empty ${specs.gpus[0]?.name}, numbered from 0. ` +
        "The driver, free memory, disk and Docker of your server were not checked.",
    );
  } else {
    if (specs.os !== "Linux") warnings.push("Only Linux is supported.");
    if (!specs.dockerVersion || !specs.composeVersion) warnings.push("Docker with Compose was not detected.");
    if (!specs.nvidiaContainerToolkit) warnings.push("NVIDIA Container Toolkit was not detected.");
  }
  return { errors, warnings };
}

export function checkFit(model: ModelInfo, specs: MachineSpecs, options: FitOptions = {}): Fit {
  if (model.gguf) {
    if (options.engine && options.engine !== "llamacpp") throw new Error(`${model.id} holds GGUF files. Only llama.cpp serves those here.`);
    return fitGguf(model, specs, options);
  }
  if (options.engine === "llamacpp") throw new Error(`${model.id} has no GGUF files. Llama.cpp needs them: search for the model's name with GGUF.`);
  const kind = kindOf(model);
  const config = languageConfig(model);
  const share = options.gpuShare ?? 1;
  if (!(share > 0 && share <= 1)) throw new Error("A model's share of a GPU must be above 0 and at most 1.");
  const amount = options.memory;
  if (amount && !(amount.value > 0 && (amount.unit === "GB" || amount.value <= 100))) throw new Error("The GPU memory must be above zero, and at most 100%.");
  const architecture = (model.config.architectures as string[] | undefined)?.[0];
  const { mixed, layers, heads, kvHeads, headDim } = shapeOf(model, config, architecture);

  const windows = mixed ? null : windowsOf(options.engine ?? "sglang", architecture, config, { kvHeads, headDim });
  // Layers that keep every token.
  const whole = windows?.global ?? { layers, kvHeads, headDim };

  // Multi-head latent attention keeps one short vector for keys and values together, on every GPU.
  const latent = typeof config.kv_lora_rank === "number" ? config.kv_lora_rank + Number(config.qk_rope_head_dim ?? 0) : 0;

  const engine = options.engine ?? "sglang";
  const kvCacheDtype = options.kvCacheDtype ?? "bfloat16";
  const kvValueBytes = kvCacheDtype === "fp8" ? 1 : 2;
  const warnings: string[] = [];
  if (kvCacheDtype === "fp8") warnings.push("FP8 KV cache can change model output; check quality before relying on it.");
  const unverified = !architecture || !STANDARD_ARCHITECTURES.has(architecture);
  if (unverified) {
    warnings.push(`The memory use of ${architecture ?? "this model type"} is not confirmed, so the figures are rough.`);
  }

  if (kind !== "text") {
    const tried = { image: "Qwen2.5-VL-3B", embedding: "Qwen3-Embedding-0.6B and BGE-M3", speech: "Whisper large v3 turbo" }[kind];
    warnings.push(`For ${kind} models these figures were checked with ${tried} on one L40S only.`);
  }

  const maxContext = config.max_position_embeddings;
  let contextLength = options.contextLength ?? DEFAULT_CONTEXT;
  if (!Number.isInteger(contextLength) || contextLength <= 0) {
    throw new Error("The context must be a whole number above zero.");
  }
  if (typeof maxContext === "number" && contextLength > maxContext) {
    if (options.contextLength) warnings.push(`Context length lowered to the model maximum of ${maxContext}.`);
    contextLength = maxContext;
  }

  const fullWeights = weightBytes(model);
  const bits = model.quantizeTo;
  // Read in both images: each makes 8-bit weights while loading; for 4-bit, one lacks the library and the other the code.
  const quantized: Fit["quantized"] = bits ? { bits, byEngine: bits === 8 && engineQuantizes(model) } : null;
  const weights = bits ? quantizedBytes(model, bits, fullWeights) : fullWeights;
  const aboutWeights = () => {
    if (quantized) warnings.push(
      quantized.copyMiB
        ? `The full weights do not fit while SGLang loads, so an 8-bit copy of this model is made on your server first, once. It takes about ${gb(quantized.copyMiB)} GiB of disk beside the original. Check the answers' quality.`
        : quantized.byEngine
        ? "The engine makes the 8-bit weights each time it starts, so loading takes longer. Tried with one model on an L40S; check the answers' quality."
        : `The ${bits}-bit figures are a calculation: neither engine can make this version while loading, so it must be made first.`,
    );
  };
  // Most free memory first.
  const gpus = [...specs.gpus].sort((a, b) => b.memoryFreeMiB - a.memoryFreeMiB || a.index - b.index);

  const attempt = ({ tp, dp }: Layout) => {
    const chosen: Gpu[] = gpus.slice(0, tp * dp);
    // Every rank is sized from the GPU with the least memory.
    const total = Math.min(...chosen.map((g) => g.memoryTotalMiB));
    const leastFree = Math.min(...chosen.map((g) => g.memoryFreeMiB));
    const givenMiB = amount ? Math.floor(Math.min(memoryIn(amount, total), total)) : null;
    const free = Math.max(1, Math.floor(Math.min(leastFree, givenMiB ?? Infinity) * share) - CUDA_CONTEXT_MIB);
    const vision = kind === "image" ? Math.min(total, givenMiB ?? Infinity) * share * VISION_SHARE : 0;
    const beside = share < 1 || givenMiB !== null;
    const usual = reserveMiB(total, tp, beside);
    // SGLang's rule is made for models that write; an encoder keeps nothing between steps.
    const reserve = (beside && isEncoder(model) ? Math.min(usual, ENCODER_WORK_MIB * Math.max(1, Number(config.hidden_size ?? 1024) / 1024)) : usual) + vision;
    const nonKv = VLLM_NON_KV_MIB + vision;
    const weightsMiB = (weights * weightMargin(tp, kind === "image", quantized !== null)) / tp / MiB;
    const kvBytes = latent ? layers * latent * kvValueBytes : 2 * whole.layers * Math.max(1, whole.kvHeads / tp) * whole.headDim * kvValueBytes;
    const roundDown = (fraction: number) => Math.max(0, Math.floor(fraction * 1000) / 1000);
    let memFraction: number;
    let poolMiB: number;
    const inputs = {
      layers: whole.layers,
      kvHeadsPerGpu: Math.max(1, whole.kvHeads / tp),
      headDim: whole.headDim,
      latent,
      kvValueBytes,
      weightsExactMiB: weightsMiB,
      freeMiB: free,
      totalMiB: total,
      reserveMiB: engine === "sglang" ? reserve : 0,
      nonKvMiB: engine === "vllm" ? nonKv : 0,
      kvShare: mixed && engine === "sglang" ? 1 / (1 + SGLANG_STATE_RATIO) : 1,
    };
    const stateBytes = (mixed?.stateBytes ?? 0) / tp;
    if (engine === "vllm") {
      // A share of total memory, which must be free at startup.
      memFraction = Math.min(VLLM_MAX_UTILIZATION, roundDown(free / total));
      poolMiB = total * memFraction - weightsMiB - nonKv;
    } else {
      // A share of free memory; weights and KV cache come out of it.
      memFraction = roundDown((free - reserve) / free);
      poolMiB = free * memFraction - weightsMiB;
    }
    let local: Fit["local"] = null;
    let capacityBytes = poolMiB * inputs.kvShare * MiB;
    let tokenBytes = kvBytes;
    if (windows) {
      const heads = Math.max(1, windows.local.kvHeads / tp);
      const bytesPerToken = 2 * windows.local.layers * heads * windows.local.headDim * kvValueBytes;
      const kept = keptTokens(engine, windows.window);
      // Both engines prepare one step while another runs.
      const work = 2 * (engine === "vllm" ? vllmBatch(total) : beside ? SHARED_PREFILL : prefillTokens(total / 1024));
      const ratio = engine === "sglang" ? localRatio(capacityBytes, kvBytes, bytesPerToken, { tokens: options.requestTokens ?? contextLength, context: contextLength, kept, work }) : null;
      if (ratio === null) capacityBytes -= work * bytesPerToken;
      else tokenBytes += ratio * bytesPerToken;
      local = { layers: windows.local.layers, kvHeadsPerGpu: heads, headDim: windows.local.headDim, window: windows.window, bytesPerToken, keptTokens: kept, workTokens: work, poolTokens: null, ratio };
    }
    const kvCapacityTokens = Math.max(0, Math.floor(capacityBytes / tokenBytes));
    if (local?.ratio) local.poolTokens = Math.floor(kvCapacityTokens * local.ratio);
    const drivers = chosen.map((g) => g.driverVersion).filter((v): v is string => v !== null);
    return {
      gpuIds: chosen.map((g) => g.index).sort((a, b) => a - b),
      tpSize: tp,
      dpSize: dp,
      memFraction,
      memoryMiB: givenMiB,
      leastFree,
      inputs,
      driverVersion: drivers.sort((x, y) => parseInt(x, 10) - parseInt(y, 10))[0] ?? null,
      weightsMiBPerGpu: Math.ceil(weightsMiB),
      kvBytesPerTokenPerGpu: kvBytes,
      kvCapacityTokens,
      local,
      stateBytesPerRequest: stateBytes,
      stateSlots:
        mixed && engine === "sglang"
          ? Math.max(0, Math.floor((poolMiB * (1 - inputs.kvShare) * MiB) / stateBytes / SGLANG_STATES_PER_REQUEST))
          : null,
    };
  };

  const usable = (tp: number) => tp <= gpus.length && heads % tp === 0;
  if (options.tpSize !== undefined && !usable(options.tpSize)) {
    throw new Error(
      `Tensor-parallel size ${options.tpSize} needs that many GPUs and must divide ${heads} attention heads.`,
    );
  }
  const attempts = layouts(options, gpus.length, usable).map(attempt);

  const errors: string[] = [];
  let blocked: Fit["blocked"] = null;
  // Tested on an L40S: deterministic mode selects an attention backend that cannot read FP8.
  if (engine === "sglang" && kvCacheDtype === "fp8") {
    errors.push("SGLang does not start with an 8-bit cache in the version used here. Use vLLM, or a 16-bit cache.");
  }
  const best = attempts.find((a) => holdsOne(a, contextLength)) ?? attempts.at(-1);
  // vLLM shrinks each layer as it arrives; SGLang only once all are in.
  if (best && quantized?.byEngine && engine === "sglang") {
    const loading = Math.ceil((fullWeights * WEIGHT_OVERHEAD) / best.tpSize / MiB);
    if (loading > best.inputs.freeMiB) {
      if (share === 1 && canCopy(model)) quantized.copyMiB = Math.ceil(weights / MiB);
      else errors.push(`SGLang loads the full weights before it makes them smaller, and those take ${gb(loading * best.tpSize)} GiB. vLLM makes them smaller layer by layer.`);
    }
  }
  if (kind === "speech" && engine === "vllm") {
    errors.push("The vLLM version used here cannot read audio files. Use SGLang for speech.");
  }
  if (!options.otherImage && !runsOn(engine, architecture, model.config)) {
    const other = engine === "sglang" ? "vllm" : "sglang";
    errors.push(
      runsOn(other, architecture, model.config)
        ? `The ${ENGINE_NAMES[engine]} version used here does not know this model type (${architecture}). Use ${ENGINE_NAMES[other]}.`
        : notKnown(architecture),
    );
  } else if (model.mistralFormat && engine === "sglang") {
    errors.push("This model is published in Mistral's own format, which the SGLang setup here does not read. Use vLLM.");
  }
  if (errors.length) blocked = "engine";
  if (gpus.length === 0) {
    errors.push("The report of this machine lists no NVIDIA GPU.");
    blocked ??= "gpu";
  }

  if (best && best.memoryMiB !== null && best.memoryMiB > best.leastFree) {
    errors.push(`It was given ${gb(best.memoryMiB)} GiB, and ${gb(best.leastFree)} GiB are free${best.gpuIds.length > 1 ? " on the fuller GPU" : ` on GPU ${best.gpuIds[0]}`}.`);
    blocked ??= "busy";
  } else if (best && best.memoryMiB !== null && !holdsOne(best, contextLength)) {
    errors.push(`${gb(best.memoryMiB)} GiB${best.gpuIds.length > 1 ? " on each GPU" : ""} are too little: the weights take about ${gb(best.weightsMiBPerGpu)} GiB, and the engine and one request of ${contextLength} tokens need room too.`);
    blocked ??= "memory";
  } else if (best && !holdsOne(best, contextLength)) {
    const { why, busy } = memoryShort(
      gpus.filter((g) => best.gpuIds.slice(0, best.tpSize).includes(g.index)), best.weightsMiBPerGpu * best.tpSize,
      { tokens: contextLength, mib: (requestBytes(best, contextLength) * best.tpSize) / MiB },
    );
    errors.push(why);
    blocked ??= busy ? "busy" : "memory";
  }

  const problems = machineProblems(model, specs);
  errors.push(...problems.errors);
  if (problems.errors.length) blocked ??= "disk";
  if ((best?.dpSize ?? 1) > 1) {
    warnings.push(
      `Data parallel: ${best!.dpSize} copies of the model, each on ${best!.tpSize} GPU(s). A request is served by ` +
        "one copy, and engine limits and KV capacity are per copy.",
    );
  }
  warnings.push(...problems.warnings);

  // Files are only made for an answer that is not a No.
  if (!quantized?.copyMiB || !errors.length) aboutWeights();

  const { leastFree: _, ...sizing } = best ?? {
      leastFree: 0,
      memoryMiB: null,
      gpuIds: [],
      tpSize: 1,
      dpSize: 1,
      memFraction: 0,
      inputs: {
        layers: whole.layers, kvHeadsPerGpu: whole.kvHeads, headDim: whole.headDim, latent, kvValueBytes,
        weightsExactMiB: (weights * WEIGHT_OVERHEAD) / MiB, freeMiB: 0, totalMiB: 0, reserveMiB: 0, nonKvMiB: 0, kvShare: 1,
      },
      driverVersion: null,
      weightsMiBPerGpu: Math.ceil((weights * WEIGHT_OVERHEAD) / MiB),
      kvBytesPerTokenPerGpu: latent ? layers * latent * kvValueBytes : 2 * whole.layers * whole.kvHeads * whole.headDim * kvValueBytes,
      kvCapacityTokens: 0,
      local: null,
      stateBytesPerRequest: mixed?.stateBytes ?? 0,
      stateSlots: null,
  };
  const fit = {
    engine,
    kind,
    gpuShare: share,
    kvCacheDtype,
    quantized,
    unverified,
    fits: errors.length === 0,
    blocked,
    errors,
    warnings,
    contextLength,
    ...sizing,
    guaranteedRequests: 0,
  };
  return { ...fit, guaranteedRequests: requestsOf(fit, contextLength) };
}

/** Which GPUs of a table hold weights of this size, for a model that cannot be planned further. */
export function weightsAlone(bytes: number, gpus: { name: string; memoryGB: number }[]): string {
  const needed = (memoryGB: number) => Math.ceil((bytes * WEIGHT_OVERHEAD) / (memoryGB * 1e9 * VLLM_MAX_UTILIZATION));
  const one = gpus.filter((gpu) => needed(gpu.memoryGB) === 1).map((gpu) => gpu.name.replace(/^NVIDIA /, ""));
  if (one.length) return `Its weights alone would fit on one ${one.join(" or ")}.`;
  const largest = [...gpus].sort((a, b) => b.memoryGB - a.memoryGB)[0]!;
  return `Its weights alone need at least ${needed(largest.memoryGB)} × ${largest.name.replace(/^NVIDIA /, "")}.`;
}
