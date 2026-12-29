import { LLAMACPP_TYPES } from "./known.js";
import { CUDA_MIB, gb, machineProblems, memoryIn, memoryShort, requestsOf, WEIGHT_OVERHEAD } from "./fit.js";
import type { Fit, FitOptions, MachineSpecs, ModelInfo } from "./types.js";

const MiB = 1024 * 1024;
/**
 * Memory besides weights and cache. 250 MiB measured with Qwen3-8B on an L40S; larger models need
 * more, and llama.cpp itself aims to leave 1 GiB free.
 */
const NON_KV_MIB = 1024;
/** Types whose cache is the plain one in every layer. */
const PLAIN = ["llama", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "phi3"];

/** The memory check for llama.cpp: one GPU, and the whole context set aside for every request. */
export function fitGguf(model: ModelInfo, specs: MachineSpecs, options: FitOptions): Fit {
  const gguf = model.gguf!;
  if ((options.parallel ?? "auto") !== "auto" || (options.tpSize ?? 1) > 1 || (options.dpSize ?? 1) > 1) {
    throw new Error("llama.cpp is set up for one GPU here, so parallel modes do not apply.");
  }
  if (options.kvCacheDtype === "fp8") throw new Error("An 8-bit cache is not set up for llama.cpp.");
  if ((options.gpuShare ?? 1) !== 1) throw new Error("GGUF models cannot be planned beside others yet.");
  const longest = model.config.max_position_embeddings as number | undefined;
  let contextLength = options.contextLength ?? 8192;
  if (!Number.isInteger(contextLength) || contextLength <= 0) throw new Error("The context must be a whole number above zero.");

  const { errors, warnings } = machineProblems(model, specs);
  if (longest && contextLength > longest) {
    if (options.contextLength) warnings.push(`Context length lowered to the model maximum of ${longest}.`);
    contextLength = longest;
  }
  const unverified = !PLAIN.includes(gguf.architecture);
  warnings.push(
    unverified
      ? `The memory use of ${gguf.architecture} models is not confirmed, so the figures are rough. Figures for llama.cpp were checked with Qwen3-8B on one L40S.`
      : "Figures for llama.cpp were checked with one model (Qwen3-8B) on one L40S.",
  );
  let blocked: Fit["blocked"] = errors.length ? "disk" : null;
  if (gguf.readsImages) warnings.push("This model can also read images; here it is set up for text only.");
  if (specs.gpus.length > 1) warnings.push(`llama.cpp is set up for one GPU here; the other ${specs.gpus.length - 1} stay free.`);
  if (!options.otherImage && !LLAMACPP_TYPES.has(gguf.architecture)) {
    errors.push(`This model type (${gguf.architecture}) is not known to the llama.cpp version used here.`);
    blocked = "engine";
  }

  const gpu = [...specs.gpus].sort((a, b) => b.memoryFreeMiB - a.memoryFreeMiB || a.index - b.index)[0];
  if (!gpu) {
    errors.push("The report of this machine lists no NVIDIA GPU.");
    blocked ??= "gpu";
  }
  const weightsMiB = (gguf.bytes * WEIGHT_OVERHEAD) / MiB;
  // llama.cpp takes all it will use when it starts, so an amount only bounds how many requests are set up.
  const givenMiB = gpu && options.memory ? Math.floor(Math.min(memoryIn(options.memory, gpu.memoryTotalMiB), gpu.memoryTotalMiB)) : null;
  const freeMiB = gpu ? Math.max(1, Math.min(gpu.memoryFreeMiB, givenMiB ?? Infinity) - CUDA_MIB) : 0;
  const kvBytes = gguf.valuesPerToken * 2;
  const fit: Fit = {
    engine: "llamacpp",
    kind: "text",
    gpuShare: 1,
    memoryMiB: givenMiB,
    kvCacheDtype: "bfloat16",
    quantized: null,
    fits: true,
    blocked: null,
    unverified,
    errors,
    warnings,
    gpuIds: gpu ? [gpu.index] : [],
    tpSize: 1,
    dpSize: 1,
    contextLength,
    memFraction: 1,
    driverVersion: gpu?.driverVersion ?? null,
    weightsMiBPerGpu: Math.ceil(weightsMiB),
    kvBytesPerTokenPerGpu: kvBytes,
    inputs: {
      layers: gguf.layers, kvHeadsPerGpu: 0, headDim: 0, latent: 0, valuesPerToken: gguf.valuesPerToken, kvValueBytes: 2,
      weightsExactMiB: weightsMiB, freeMiB, totalMiB: gpu?.memoryTotalMiB ?? 0, reserveMiB: 0, nonKvMiB: NON_KV_MIB, kvShare: 1,
    },
    kvCapacityTokens: Math.max(0, Math.floor(((freeMiB - weightsMiB - NON_KV_MIB) * MiB) / kvBytes)),
    stateBytesPerRequest: gguf.bytesPerRequest,
    stateSlots: null,
    local: null,
    guaranteedRequests: 0,
  };
  fit.guaranteedRequests = requestsOf(fit, contextLength);
  if (gpu && givenMiB !== null && givenMiB > gpu.memoryFreeMiB) {
    errors.unshift(`It was given ${gb(givenMiB)} GiB, and ${gb(gpu.memoryFreeMiB)} GiB are free on GPU ${gpu.index}.`);
    if (blocked !== "engine") blocked = "busy";
  } else if (gpu && givenMiB !== null && fit.guaranteedRequests < 1) {
    errors.unshift(`${gb(givenMiB)} GiB are too little: the weights take about ${gb(weightsMiB)} GiB, and the engine and one request of ${contextLength} tokens need room too.`);
    if (blocked !== "engine") blocked = "memory";
  } else if (gpu && fit.guaranteedRequests < 1) {
    const { why, busy } = memoryShort([gpu], weightsMiB, { tokens: contextLength, mib: (contextLength * kvBytes + gguf.bytesPerRequest) / MiB });
    errors.unshift(why + (specs.gpus.length > 1 ? " llama.cpp is set up for one GPU here." : ""));
    if (blocked !== "engine") blocked = busy ? "busy" : "memory";
  }
  fit.fits = errors.length === 0;
  fit.blocked = blocked;
  return fit;
}
