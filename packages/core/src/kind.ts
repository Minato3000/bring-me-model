import type { ModelInfo, ModelKind } from "./types.js";

/** Speech models that SGLang serves at /v1/audio/transcriptions. */
const SPEECH = ["WhisperForConditionalGeneration", "Qwen3ASRForConditionalGeneration"];
/** Encoders: they read a text whole and keep nothing between steps. */
const ENCODERS = ["BertModel", "XLMRobertaModel"];
const EMBEDDING = [...ENCODERS, "LlamaEmbeddingModel", "MistralModel", "Qwen2Model", "Qwen3Model", "LlamaModel"];

const architectureOf = (model: Pick<ModelInfo, "config">) => (model.config.architectures as string[] | undefined)?.[0] ?? "";

export const isEncoder = (model: ModelInfo): boolean => ENCODERS.includes(architectureOf(model));
export const isWhisper = (model: Pick<ModelInfo, "config">): boolean => architectureOf(model) === SPEECH[0];

/** Why a model cannot be served here at all; null when its kind is supported. */
export function unsupportedKind(model: ModelInfo): string | null {
  const architecture = architectureOf(model);
  if (/SequenceClassification|Reward/.test(architecture)) return "Rerankers and classifiers are not supported yet.";
  if (["text-to-speech", "text-to-audio", "text-to-image", "text-to-video"].includes(model.task ?? "")) {
    return "Models that make speech, images or video are not supported: neither engine serves them.";
  }
  if (model.task === "automatic-speech-recognition" && !SPEECH.includes(architecture)) {
    return "Of the speech models, only Whisper and Qwen3-ASR are supported.";
  }
  return null;
}

export function kindOf(model: ModelInfo): ModelKind {
  const architecture = architectureOf(model);
  if (SPEECH.includes(architecture)) return "speech";
  // Sentence Transformers repositories describe how the text's vector is taken.
  if (EMBEDDING.includes(architecture) || model.files.some((f) => /^\d_Pooling\/config\.json$/.test(f))) return "embedding";
  return model.config.vision_config ? "image" : "text";
}

/** The settings of the part that writes text, wherever the model's config keeps them. */
export function languageConfig(model: Pick<ModelInfo, "config">): Record<string, unknown> {
  const { config } = model;
  if (isWhisper(model)) {
    return {
      // SGLang sets cache aside for the encoder's layers and for both kinds of decoder attention.
      num_hidden_layers: Number(config.encoder_layers) + 2 * Number(config.decoder_layers),
      num_attention_heads: config.decoder_attention_heads,
      hidden_size: config.d_model,
      // SGLang counts the recording as part of the prompt (seen on a GPU: 1504 tokens for 30 seconds).
      max_position_embeddings: WHISPER_AUDIO + Number(config.max_target_positions),
    };
  }
  const thinker = config.thinker_config as Record<string, unknown> | undefined;
  const text = (thinker?.text_config ?? config.text_config ?? config) as Record<string, unknown>;
  // GPT-2 has names of its own; its cache follows the usual formula.
  if (typeof text.n_layer === "number" && text.num_hidden_layers === undefined) {
    return { ...text, num_hidden_layers: text.n_layer, num_attention_heads: text.n_head, hidden_size: text.n_embd, max_position_embeddings: text.n_positions };
  }
  // Newer Nemotron configs list the layers instead of counting them. All are counted as keeping a cache, which errs on the safe side.
  if (Array.isArray(text.layers_block_type) && text.num_hidden_layers === undefined) return { ...text, num_hidden_layers: text.layers_block_type.length };
  const longest = text.max_position_embeddings;
  // RoBERTa numbers positions from 2.
  return config.model_type === "xlm-roberta" && typeof longest === "number" ? { ...text, max_position_embeddings: longest - 2 } : text;
}

const IMAGE_SIDE = 1024;

/** Tokens that one 1024 x 1024 image takes; null when the config does not say. */
export function imageTokens(config: Record<string, unknown>): number | null {
  if (typeof config.mm_tokens_per_image === "number") return config.mm_tokens_per_image;
  const vision = config.vision_config as Record<string, unknown> | undefined;
  const merge = vision?.spatial_merge_size ?? config.spatial_merge_size;
  if (typeof vision?.patch_size !== "number" || typeof merge !== "number") return null;
  return Math.ceil(IMAGE_SIDE / (vision.patch_size * merge)) ** 2;
}

/** Whisper always takes a recording as 30 seconds, padded if shorter. */
const WHISPER_AUDIO = 1500;
/** Tokens a recording takes in the prompt: 13 a second for Qwen3-ASR. */
export const audioTokens = (model: ModelInfo, seconds: number): number => (isWhisper(model) ? WHISPER_AUDIO + 4 : Math.ceil(seconds * 13) + 20);

/** Bytes an image encoder's weights take, worked out from its settings; engines may leave it at full size. */
function visionBytes(config: Record<string, unknown>): number {
  const vision = config.vision_config as Record<string, unknown> | undefined;
  if (!vision) return 0;
  const n = (...names: string[]) => Number(names.map((name) => vision[name]).find((v) => typeof v === "number") ?? 0);
  // Qwen2-VL gives the encoder's width as embed_dim, and the language model's as hidden_size.
  const width = n("embed_dim", "hidden_size");
  const inner = n("intermediate_size") || width * (n("mlp_ratio") || 4);
  // Attention, a gated feed-forward part, and a tenth more for the rest.
  return n("depth", "num_hidden_layers") * (4 * width * width + 3 * width * inner) * 1.1 * 2;
}

/**
 * Bytes of a model's weights at fewer bits. Word tables and the image encoder stay at 16 bits, as in
 * published quantized versions; 4-bit weights carry a scale and an offset for every 128 of them.
 */
export function quantizedBytes(model: ModelInfo, bits: 8 | 4, fullBytes: number): number {
  const config = languageConfig(model);
  const tied = (config.tie_word_embeddings ?? model.config.tie_word_embeddings) === true;
  const table = Number(config.vocab_size ?? 0) * Number(config.hidden_size ?? 0) * 2;
  const kept = Math.min(fullBytes, table * (tied ? 1 : 2) + visionBytes(model.config));
  return kept + ((fullBytes - kept) * (bits === 4 ? 4 + 20 / 128 : 8)) / 16;
}

/**
 * Weights that work on each token when a model writes text: all but the word table, the image encoder
 * and the experts a token does not use. Null when the config does not say enough about the experts.
 */
export function writingWeights(model: ModelInfo): number | null {
  if (model.gguf) return model.gguf.weights && !model.config.num_experts ? model.gguf.weights : null;
  if (!Object.keys(model.parameters).length) return null;
  const all = activeWeights(model) - visionBytes(model.config) / 2;
  const config = languageConfig(model);
  const count = Number(config.num_experts ?? config.num_local_experts ?? config.n_routed_experts ?? 0);
  if (!count && !config.num_experts_per_tok) return all;
  const layers = Number(config.num_hidden_layers) - Number(config.first_k_dense_replace ?? 0);
  // Each expert is a gated feed-forward part: three tables.
  const experts = layers * count * 3 * Number(config.hidden_size) * Number(config.moe_intermediate_size ?? config.intermediate_size);
  const used = Number(config.num_experts_per_tok) / count;
  return experts > 0 && experts < all && used > 0 && used <= 1 ? all - experts * (1 - used) : null;
}

/** Weights that take part in reading each token: all but the word table. */
export function activeWeights(model: ModelInfo): number {
  const config = languageConfig(model);
  const counted = Object.values(model.parameters).reduce((sum, n) => sum + n, 0);
  const all = counted || (model.fileBytes ?? 0) / (config.torch_dtype === "float16" || config.torch_dtype === "bfloat16" ? 2 : 4);
  const table = Number(config.vocab_size ?? 0) * Number(config.hidden_size ?? 0);
  return Math.max(all / 10, all - table);
}
