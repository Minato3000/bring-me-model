import type { GgufModel } from "./gguf.js";

/** llama.cpp serves GGUF files, and the other two everything else. */
export type Engine = "sglang" | "vllm" | "llamacpp";
export const ENGINE_NAMES: Record<Engine, string> = { sglang: "SGLang", vllm: "vLLM", llamacpp: "llama.cpp" };

/** What a model takes and gives: text to text, images and text to text, text to a vector, or speech to text. */
export type ModelKind = "text" | "image" | "embedding" | "speech";

/** "fp8" halves KV cache memory; output quality should be checked. */
export type KvCacheDtype = "bfloat16" | "fp8";

export interface Gpu {
  index: number;
  name: string;
  memoryTotalMiB: number;
  memoryFreeMiB: number;
  driverVersion: string | null;
}

export interface MachineSpecs {
  os: string;
  arch: string;
  gpus: Gpu[];
  diskFreeMiB: number | null;
  dockerVersion: string | null;
  composeVersion: string | null;
  nvidiaContainerToolkit: boolean;
  /** Built from a GPU preset: empty GPUs are assumed and nothing was probed. */
  preset?: boolean;
}

/** A parser's name in each engine; absent where it has none for the model. */
export type ParserNames = Partial<Record<"sglang" | "vllm", string>>;
/** What turns tool calls into calls that applications understand, and keeps thoughts apart from answers. */
export interface Parsers { tool: ParserNames; reasoning: ParserNames }

export interface ModelInfo {
  id: string;
  /** Commit the metadata was read from; downloads are pinned to it. */
  revision: string;
  gated: boolean;
  /** Parameter count per safetensors dtype, e.g. { BF16: 7615616512 }. */
  parameters: Record<string, number>;
  /** Size of the safetensors files. */
  fileBytes: number | null;
  config: Record<string, unknown>;
  /** File names in the repository. */
  files: string[];
  /** What Hugging Face lists it for, e.g. "text-generation". */
  task?: string | null;
  /** For a quantized version: the model it was made from. */
  quantizedFrom?: string | null;
  /** Plan these full weights at fewer bits, because no ready-made quantized version is used. */
  quantizeTo?: 8 | 4;
  /** Published in Mistral's own format; `config` is then a translation of its params.json. */
  mistralFormat?: boolean;
  /** Read from its chat template; absent when that could not be read, or the model writes no text. */
  parsers?: Parsers;
  /** Set for a GGUF model: the version planned, and what its file says. */
  gguf?: GgufModel;
}

/**
 * How GPUs are used. "tensor" splits one copy of the model across them, "data" runs a copy on
 * each, "both" runs several split copies. "auto" splits only as far as needed.
 */
export type Parallel = "auto" | "tensor" | "data" | "both";

/** "%" is of a GPU's whole memory. GB as cards are sold, so 1024 MiB. */
export interface MemoryAmount { value: number; unit: "GB" | "%" }

export interface FitOptions {
  engine?: Engine;
  kvCacheDtype?: KvCacheDtype;
  contextLength?: number;
  /** Tensor-parallel size; chosen automatically when omitted. */
  tpSize?: number;
  /** Data-parallel size: copies of the model. Chosen from the mode when omitted. */
  dpSize?: number;
  parallel?: Parallel;
  /** Part of each GPU this model may use, when others run beside it; 1 when omitted. */
  gpuShare?: number;
  /** Memory this model may take on each of its GPUs, so that others can use the rest; all that is free when omitted. */
  memory?: MemoryAmount;
  /** Usual size of a request, prompt and reply together; with it SGLang's memory for local layers is divided. The whole context when omitted. */
  requestTokens?: number;
  /** Another engine image is used than the one whose model types are listed here. */
  otherImage?: boolean;
}

export interface Fit {
  engine: Engine;
  kind: ModelKind;
  /** Part of each GPU this model may use. */
  gpuShare: number;
  /** What it was given on each GPU; null when it may take all that is free. */
  memoryMiB: number | null;
  /** SGLang beside other models: the fraction to start with, given what those started earlier already hold. */
  startFraction?: number;
  kvCacheDtype: KvCacheDtype;
  /** Weights planned at fewer bits than they are published in: made by the engine while it loads, or only calculated. */
  quantized: { bits: 8 | 4; byEngine: boolean; /** Size of the 8-bit copy to make first, because the full weights do not fit while loading. */ copyMiB?: number } | null;
  fits: boolean;
  /** The main thing in the way when it does not fit; "busy" when memory in use by others is. */
  blocked: "engine" | "gpu" | "disk" | "memory" | "busy" | null;
  /** The memory formula is not confirmed for this architecture, so the figures are rough. */
  unverified: boolean;
  /** Why it does not fit; empty when it does. */
  errors: string[];
  warnings: string[];
  /** All GPUs used: tpSize times dpSize of them. */
  gpuIds: number[];
  /** GPUs one copy of the model is split across. */
  tpSize: number;
  /** Copies of the model. */
  dpSize: number;
  contextLength: number;
  /** SGLang: fraction of free memory. vLLM: fraction of total memory. */
  memFraction: number;
  /** Oldest driver among the chosen GPUs. */
  driverVersion: string | null;
  weightsMiBPerGpu: number;
  kvBytesPerTokenPerGpu: number;
  /** The values the figures were worked out from, for explaining them. */
  inputs: {
    /** Layers that keep a KV cache; in hybrid models, not all of them. */
    layers: number;
    kvHeadsPerGpu: number;
    headDim: number;
    /** Values each layer keeps for a token when it compresses its cache (DeepSeek, Mistral Large 3); else 0. */
    latent: number;
    /** llama.cpp only: values kept for a token over all layers, read from the file. */
    valuesPerToken?: number;
    kvValueBytes: number;
    /** Weights with their loading margin, per GPU. */
    weightsExactMiB: number;
    /** Least free memory among the chosen GPUs, after the CUDA context. */
    freeMiB: number;
    totalMiB: number;
    /** SGLang only: memory kept for activations and graphs. */
    reserveMiB: number;
    /** vLLM and llama.cpp: memory besides weights and KV cache. */
    nonKvMiB: number;
    /** Part of the cache memory that holds KV; below 1 for hybrid models on SGLang. */
    kvShare: number;
  };
  /** Estimated total tokens the KV pool of one copy can hold, across all its requests. */
  kvCapacityTokens: number;
  /** Fixed memory each request of a hybrid model takes besides its KV cache, per GPU; 0 for others. */
  stateBytesPerRequest: number;
  /** Layers that keep only the latest tokens, where the engine keeps them apart (Gemma 4, gpt-oss); else null. */
  local: {
    /** With the ones vLLM adds to fill its groups. */
    layers: number;
    kvHeadsPerGpu: number;
    headDim: number;
    /** Latest tokens such a layer looks at. */
    window: number;
    /** For each token, per GPU, over all local layers. */
    bytesPerToken: number;
    /** The most tokens one request keeps in them. */
    keptTokens: number;
    /** Room for the prompts being read. */
    workTokens: number;
    /** SGLang: tokens it sets aside for them, and that number as a share of kvCapacityTokens. */
    poolTokens: number | null;
    ratio: number | null;
  } | null;
  /** Requests one copy has fixed-state room for, where the engine sets that room aside; else null. */
  stateSlots: number | null;
  /** Requests that can run together, over all copies, even if every one uses the full context length. */
  guaranteedRequests: number;
}
