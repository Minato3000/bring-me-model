/**
 * Mistral publishes many models in a format of its own: params.json and consolidated*.safetensors,
 * without a config.json. The names are translated as vLLM v0.32.0 does (transformers_utils/configs/mistral.py).
 */

type Params = Record<string, any>;

/** Parts of the newest models that neither engine image has. */
const NEWER: [string, string][] = [
  ["dsa", "sparse attention"],
  ["hybrid_layer_pattern", "mixed layer types"],
  ["gdp", "linear attention"],
  ["kv_sharing", "a cache shared between layers"],
  ["softmax_tanh_gating", "gated attention"],
  ["ragged_attention", "ragged attention"],
];

/** What the engine images lack for this model; empty when vLLM can read it. */
export function mistralMissing(params: Params): string[] {
  const missing = NEWER.filter(([key]) => params[key]).map(([, words]) => words);
  const { qformat_weight: format, qscheme_act: scheme } = params.quantization ?? {};
  // vLLM stops at any other scheme or format.
  if (params.quantization && params.quantization.quant_method !== "compressed-tensors" && (format !== "fp8_e4m3" || ![undefined, null, "TENSOR", "NO_SCALES"].includes(scheme))) {
    missing.push("its quantized format");
  }
  return missing;
}

/** params.json in the words of a config.json. */
export function mistralConfig(params: Params): Record<string, unknown> {
  const vision = params.vision_encoder ?? params.multimodal?.vision_encoder_args;
  const moe = params.moe;
  const packed = params.quantization_config ?? (params.quantization?.quant_method ? params.quantization : null);
  const quantization = packed ?? (params.quantization ? { quant_method: "fp8" } : null);
  const text = {
    architectures: [vision ? "PixtralForConditionalGeneration" : moe?.num_shared_experts ? "MistralLarge3ForCausalLM" : moe ? "MixtralForCausalLM" : "MistralForCausalLM"],
    hidden_size: params.dim,
    num_hidden_layers: params.n_layers,
    num_attention_heads: params.n_heads,
    num_key_value_heads: params.n_kv_heads,
    head_dim: params.head_dim,
    intermediate_size: params.hidden_dim,
    vocab_size: params.vocab_size,
    tie_word_embeddings: params.tied_embeddings ?? false,
    // vLLM's own value where the file gives none.
    max_position_embeddings: params.max_position_embeddings ?? 128000,
    torch_dtype: "bfloat16",
    ...(params.kv_lora_rank ? { kv_lora_rank: params.kv_lora_rank, qk_rope_head_dim: params.qk_rope_head_dim ?? 0 } : {}),
    ...(moe ? { num_experts: moe.num_experts, num_experts_per_tok: moe.num_experts_per_tok, moe_intermediate_size: moe.hidden_dim, first_k_dense_replace: moe.first_k_dense_replace } : {}),
    ...(quantization ? { quantization_config: quantization } : {}),
  };
  // Without a merge size each patch is one token.
  return vision ? { ...text, vision_config: { spatial_merge_size: 1, ...vision } } : text;
}
