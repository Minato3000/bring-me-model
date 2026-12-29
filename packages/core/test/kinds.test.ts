import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { parse } from "yaml";
import {
  answer, checkFit, deploymentFiles, explainPlan, fetchModel, filesTogether, findQuantized, imageTokens, kindOf, memoryNeeds, planCapacity, planTogether, presetSpecs, readRecords, weightsAlone,
  type ModelInfo, type PlanOptions,
} from "../src/index.js";

const file = (path: string) => readFileSync(new URL(`../../../${path}`, import.meta.url), "utf8");
const table = JSON.parse(file("data/gpus.json"));
const presets = JSON.parse(file("data/presets.json"));
const baselines = { sglang: file("model-compose-standards/compose.yaml"), vllm: file("model-compose-standards/compose.vllm.yaml") };
const l40s = presetSpecs(table, "L40S");
const plan = (model: ModelInfo, options: PlanOptions = {}) => planCapacity(model, l40s, table, presets, options);

const make = (id: string, weights: number, config: Record<string, unknown>, more: Partial<ModelInfo> = {}): ModelInfo => ({
  id, revision: "a".repeat(40), gated: false, parameters: { BF16: weights }, fileBytes: weights * 2, files: ["model.safetensors"], config, ...more,
});
const qwen = make("Qwen/Qwen2.5-7B-Instruct", 7615616512, {
  architectures: ["Qwen2ForCausalLM"], num_hidden_layers: 28, num_attention_heads: 28, num_key_value_heads: 4, hidden_size: 3584, vocab_size: 152064, max_position_embeddings: 32768,
});
const vision = make("Qwen/Qwen2.5-VL-7B-Instruct", 8292166656, {
  ...qwen.config, architectures: ["Qwen2_5_VLForConditionalGeneration"], vision_config: { patch_size: 14, spatial_merge_size: 2 },
});
const bge = make("BAAI/bge-m3", 568000000, {
  architectures: ["XLMRobertaModel"], model_type: "xlm-roberta", num_hidden_layers: 24, num_attention_heads: 16, hidden_size: 1024, vocab_size: 250002, max_position_embeddings: 8194,
});
const embedder = make("Qwen/Qwen3-Embedding-0.6B", 595776512, {
  architectures: ["Qwen3ForCausalLM"], num_hidden_layers: 28, num_attention_heads: 16, num_key_value_heads: 8, head_dim: 128, hidden_size: 1024, vocab_size: 151669, max_position_embeddings: 32768,
}, { files: ["1_Pooling/config.json", "model.safetensors"] });
const whisper = make("openai/whisper-large-v3", 1543490560, {
  architectures: ["WhisperForConditionalGeneration"], d_model: 1280, encoder_layers: 32, decoder_layers: 32, decoder_attention_heads: 20, max_target_positions: 448, max_source_positions: 1500,
}, { files: ["model.safetensors", "model.fp32-00001-of-00002.safetensors", "pytorch_model.bin"] });
const hears = make("Qwen/Qwen3-ASR-1.7B", 2349217408, {
  architectures: ["Qwen3ASRForConditionalGeneration"],
  thinker_config: { text_config: { num_hidden_layers: 28, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 128, hidden_size: 2048, max_position_embeddings: 65536 } },
});
const command = (model: ModelInfo, options: PlanOptions = {}) => {
  const made = plan(model, options);
  const { files } = deploymentFiles(baselines[made.fit.engine], model, made, l40s);
  return { files, args: parse(files["compose.yaml"]!).services.inference.command as string[] };
};

describe("weights at fewer bits", () => {
  const sizes = { vocab_size: 152064, tie_word_embeddings: false };
  const full: Record<string, ModelInfo> = {
    "7B": { ...qwen, config: { ...qwen.config, ...sizes } },
    "32B": make("Qwen/Qwen3-32B", 32762123264, { ...qwen.config, ...sizes, vocab_size: 151936, hidden_size: 5120, num_attention_heads: 64, num_key_value_heads: 8, head_dim: 128 }),
    "VL": { ...vision, config: { ...vision.config, ...sizes, vision_config: { depth: 32, hidden_size: 1280, intermediate_size: 3420, patch_size: 14, spatial_merge_size: 2 } } },
  };

  it("comes within 3% of the published quantized versions", () => {
    // File sizes on Hugging Face: Qwen's own AWQ and FP8 versions, and RedHatAI's FP8 ones.
    const published = [
      ["7B", 4, 5570892422], ["7B", 8, 8708833385], ["32B", 4, 19325613342], ["32B", 8, 34322666860], ["VL", 4, 6924061977], ["VL", 8, 10062004445],
    ] as const;
    for (const [name, bits, bytes] of published) {
      const worked = checkFit({ ...full[name]!, quantizeTo: bits }, l40s).inputs.weightsExactMiB * 1048576 / 1.04;
      expect(Math.abs(worked / bytes - 1), `${name} at ${bits} bits`).toBeLessThan(0.03);
    }
  });

  it("lets the engine make 8-bit weights, and remembers it", () => {
    const eight = { ...full["7B"]!, quantizeTo: 8 as const };
    expect(command(eight).args).toContain("--quantization=fp8");
    const { args, files } = command(eight, { engine: "vllm" });
    expect(args).toContain("--quantization=fp8_per_channel");
    expect(readRecords(files["bring-me-model.json"]!)[0]).toMatchObject({ quantization: "fp8" });
    expect(plan(eight).theoreticalRequests.value).toBeGreaterThan(plan(full["7B"]!).theoreticalRequests.value);
    // A result for the full weights must not be used for it.
    const stored = [JSON.parse(file("data/benchmarks/benchmark-qwen-qwen2.5-7b-instruct-1x-l40s-sglang-32768-4000-500.json"))];
    const known = { ...full["7B"]!, revision: stored[0].revision };
    expect(plan(known, { stored }).speedBasis).toBe("measured");
    expect(plan({ ...known, quantizeTo: 8 }, { stored }).speedBasis).toBe("estimated");
  });

  it("only calculates 4-bit weights, and those of models the engines cannot shrink", () => {
    const four = { ...full["7B"]!, quantizeTo: 4 as const };
    expect(answer(plan(four), four.id).verdict).toBe("yes");
    expect(plan(four).fit.warnings.join()).toMatch(/4-bit figures are a calculation/);
    expect(() => command(four)).toThrow(/4-bit version must be made first/);
    expect(checkFit({ ...bge, quantizeTo: 8 }, l40s).quantized).toEqual({ bits: 8, byEngine: false });
  });

  it("makes an 8-bit copy first when the full weights do not fit while SGLang loads", () => {
    const large = { ...full["32B"]!, quantizeTo: 8 as const, files: ["model-00001-of-00017.safetensors"] };
    const made = plan(large, { contextLength: 8192 });
    expect(made.fit).toMatchObject({ fits: true, quantized: { byEngine: true, copyMiB: expect.any(Number) } });
    expect(answer(made).because).toMatch(/An 8-bit copy of this model is made first, once/);
    const { files } = deploymentFiles(file("model-compose-standards/compose.yaml"), large, made, l40s, { apiKey: "bmm-0123456789" });
    expect(files["compose.yaml"]).toContain(`--model-path=/models/${large.id}-FP8-copy`);
    expect(files["compose.yaml"]).not.toContain("--quantization");
    expect(files["commands.txt"]).toMatch(new RegExp(`hf download ${large.id} [^]*docker run --rm --network none --user "\\$\\(id -u\\):\\$\\(id -g\\)" [^]*/make-8bit.py /models/${large.id} /models/${large.id}-FP8-copy ${large.revision}[^]*docker compose up`));
    expect(files["make-8bit.py"]).toContain("float8_e4m3fn");
    expect(readRecords(files["bring-me-model.json"]!)[0]).toMatchObject({ model: large.id, copy: true, quantization: "fp8" });
  });

  it("makes no copy where the full weights fit, for vLLM, or of a type that was not compared", () => {
    expect(checkFit({ ...full["7B"]!, quantizeTo: 8, files: ["model.safetensors"] }, l40s).quantized).toEqual({ bits: 8, byEngine: true });
    const large = { ...full["32B"]!, quantizeTo: 8 as const, files: ["model-00001-of-00017.safetensors"] };
    expect(checkFit(large, l40s, { engine: "vllm", contextLength: 8192 }).quantized).toEqual({ bits: 8, byEngine: true });
    expect(checkFit({ ...large, files: ["pytorch_model.bin"] }, l40s, { contextLength: 8192 }).errors.join()).toMatch(/loads the full weights before it makes them smaller/);
    expect(checkFit(large, l40s, { engine: "vllm", contextLength: 8192 }).fits).toBe(true);
    expect(checkFit(large, presetSpecs(table, "L40S", 2), { contextLength: 8192, tpSize: 2 }).fits).toBe(true);
  });
});

describe("kinds of model", () => {
  it("tells them apart", () => {
    expect([qwen, vision, bge, embedder, whisper, hears].map(kindOf)).toEqual(["text", "image", "embedding", "embedding", "speech", "speech"]);
  });

  it("adds an image's tokens to the request, and leaves them out for none", () => {
    expect(imageTokens(vision.config)).toBe(37 ** 2);
    expect(imageTokens({ mm_tokens_per_image: 256 })).toBe(256);
    expect(plan(vision, { images: 2 }).workings).toMatchObject({ inputTokens: 1000 + 2 * 1369, images: { count: 2, tokens: 2738 } });
    expect(plan(vision, { images: 0 }).workings.images).toBeNull();
    expect(plan(vision, { images: 4 }).theoreticalRequests.value).toBeLessThan(plan(vision, { images: 1 }).theoreticalRequests.value);
    expect(command(vision).args).toContain("--enable-multimodal");
  });

  it("counts embeddings by processing power, and explains the count", () => {
    const made = plan(bge, { inputTokens: 500, maxFirstTokenSeconds: 1 });
    const weights = 568000000 - 250002 * 1024;
    expect(made.perSecond!.theoretical).toBe(Math.floor(362e12 / (2 * weights * 500)));
    expect(made.expectedRequests.value).toBe(Math.floor(made.theoreticalRequests.value * presets.promptShare.encoder));
    expect(made).toMatchObject({ speedCeiling: null, benchmark: null, workings: { outputTokens: 0 }, fit: { contextLength: 8192 } });
    expect(explainPlan(made, bge).find((e) => e.name.startsWith("Texts at once"))!.value).toBe(made.theoreticalRequests.value);
    expect(answer(made).headline).toMatch(/texts at once/);
    // A longer text takes more work.
    expect(plan(bge, { inputTokens: 1000 }).theoreticalRequests.value).toBeLessThan(plan(bge, { inputTokens: 500 }).theoreticalRequests.value);
  });

  it("keeps the measured working space for text encoders beside others", () => {
    const given = (model: typeof bge, value: number) => checkFit(model, l40s, { engine: "sglang", contextLength: 8192, memory: { value, unit: "GB" } });
    // 1126 MiB of weights, a 1495 MiB cache, and at most 4108 MiB in all were measured.
    expect(given(bge, 7).inputs.reserveMiB).toBe(1536);
    expect(given(embedder, 7).inputs.reserveMiB).toBeGreaterThan(3000);
    const { suggestedGB } = memoryNeeds(bge, l40s, { engine: "sglang", contextLength: 8192 }, { requests: 12, tokens: 1220 });
    expect(suggestedGB).toBe(5);
  });

  it("starts embedding models with their own settings", () => {
    const { args, files } = command(bge);
    expect(args).toEqual(expect.arrayContaining(["--is-embedding", "--attention-backend=triton", "--chunked-prefill-size=-1"]));
    expect(args).not.toContain("--enable-deterministic-inference");
    expect(args).toContain("--chunked-prefill-size=-1");
    expect(command(embedder).args).not.toContain("--attention-backend=triton");
    expect(command(embedder, { engine: "vllm" }).args).toContain("--runner=pooling");
    expect(files["commands.txt"]).toContain("/v1/embeddings");
    expect(files["commands.txt"]).not.toContain("bench");
  });

  it("plans speech by the length of a recording, on SGLang only", () => {
    expect(plan(hears, { audioSeconds: 60 }).workings).toMatchObject({ inputTokens: 800, outputTokens: 240, audioSeconds: 60 });
    expect(plan(whisper).fit).toMatchObject({ contextLength: 1948, inputs: { layers: 96 } });
    expect(plan(whisper).workings.inputTokens).toBe(1504);
    expect(() => plan(whisper, { audioSeconds: 60 })).toThrow(/30 seconds/);
    expect(plan(hears, { engine: "vllm" }).fit.errors.join()).toMatch(/cannot read audio/);
    const { args, files } = command(whisper);
    expect(args).not.toContain("--enable-deterministic-inference");
    expect(args).toContain("--chunked-prefill-size=-1");
    expect(files["commands.txt"]).toContain("/v1/audio/transcriptions");
    expect(readRecords(files["bring-me-model.json"]!)[0]!.exclude).toEqual(["model.fp32*", "pytorch_model*"]);
  });
});

describe("reading from Hugging Face", () => {
  const hub = (info: object, config: object = qwen.config, sized: object = {}) =>
    (async (url: string) => Response.json(url.includes("blobs=true") ? sized : url.includes("/api/") ? { sha: "a".repeat(40), siblings: [], ...info } : config)) as typeof fetch;

  it("sizes an older repository by its files", async () => {
    const siblings = [{ rfilename: "config.json" }, { rfilename: "pytorch_model.bin", size: 2271145830 }, { rfilename: "onnx/model.onnx_data", size: 9 }];
    const model = await fetchModel("BAAI/bge-m3", { fetch: hub({ siblings }, bge.config, { siblings }) });
    expect(model).toMatchObject({ fileBytes: 2271145830, parameters: {} });
    expect(checkFit(model, l40s).weightsMiBPerGpu).toBeGreaterThan(2100);
    expect(checkFit({ ...model, config: { ...model.config, torch_dtype: "float32" } }, l40s).weightsMiBPerGpu).toBeLessThan(1100);
    expect(plan(model).perSecond!.expected).toBeGreaterThan(0);
  });

  const params = { dim: 5120, n_layers: 40, head_dim: 128, hidden_dim: 14336, n_heads: 32, n_kv_heads: 8, vocab_size: 131072, max_position_embeddings: 131072 };
  const native = (bytes: number, settings: object, id = "mistralai/M") => {
    const siblings = [{ rfilename: "params.json" }, { rfilename: "tekken.json", size: 9 }, { rfilename: "consolidated-00001-of-00001.safetensors", size: bytes }];
    return fetchModel(id, { fetch: hub({ siblings }, { ...params, ...settings }, { siblings }) });
  };

  it("shares the free GPU when another is nearly full", () => {
    const two = presetSpecs(table, "L40S", 2);
    two.gpus[1]!.memoryFreeMiB = 4758;
    const result = planTogether([{ model: qwen, options: { requests: 4 } }, { model: bge, options: { requests: 8 } }], two, table, presets);
    expect(result.placed.map((p) => p.gpu)).toEqual([0, 0]);
  });

  it("reads Mistral's own format, and serves it with vLLM only", async () => {
    const model = await native(13.6e9, { quantization: { qformat_weight: "fp8_e4m3" } });
    expect(model).toMatchObject({ mistralFormat: true, fileBytes: 13.6e9, config: { architectures: ["MistralForCausalLM"], num_key_value_heads: 8 } });
    const fit = checkFit(model, l40s, { engine: "vllm" });
    expect(fit.weightsMiBPerGpu).toBeCloseTo((13.6e9 * 1.01) / 1048576, -1);
    expect(fit.kvBytesPerTokenPerGpu).toBe(2 * 40 * 8 * 128 * 2);
    expect(checkFit(model, l40s).errors.join()).toMatch(/Use vLLM/);
    expect(plan(model).fit.blocked).toBe("engine");
    const made = deploymentFiles(baselines.vllm, model, plan(model, { engine: "vllm" }), l40s);
    expect(parse(made.files["compose.yaml"]!).services.inference.command).toEqual(expect.arrayContaining(["--config-format=mistral", "--load-format=mistral", "--tokenizer-mode=mistral"]));
    expect(kindOf(await native(25e9, { vision_encoder: { patch_size: 16, hidden_size: 1024 } }))).toBe("image");
  });

  it("refuses a model type the engine does not know", () => {
    const typed = (architecture: string, more = {}) => ({ ...qwen, config: { ...qwen.config, architectures: [architecture], ...more } });
    expect(plan(typed("Qwen4MoeForConditionalGeneration")).fit.errors.join()).toMatch(/not known to the SGLang and vLLM/);
    expect(answer(plan(typed("Qwen4MoeForConditionalGeneration")), "x").headline).toMatch(/cannot run/);
    expect(plan(typed("NemotronHForCausalLM")).fit.errors.join()).not.toMatch(/not known/);
    expect(plan(typed("Brand9ForCausalLM"), { engineImage: "vllm/vllm-openai:nightly", engine: "vllm" }).fit.fits).toBe(true);
    expect(plan(typed("Brand9ForCausalLM", { auto_map: { AutoModel: "x.Y" } })).fit.fits).toBe(true);
    expect(plan(typed("Qwen3Model")).fit.fits).toBe(true);
    for (const model of [qwen, vision, bge, embedder, whisper, hears]) expect(plan(model).fit.fits, model.id).toBe(true);
  });

  it("sizes a compressed cache by its latent vector", async () => {
    const model = await native(120e9, { n_layers: 36, n_heads: 32, n_kv_heads: 32, kv_lora_rank: 256, qk_rope_head_dim: 64, moe: { num_experts: 128, num_shared_experts: 1 } });
    const four = presetSpecs(table, "L40S", 4);
    const result = planCapacity(model, four, table, presets, { engine: "vllm" });
    expect(result.fit).toMatchObject({ fits: true, tpSize: 4, kvBytesPerTokenPerGpu: 36 * 320 * 2 });
    expect(explainPlan(result, model)[0]!.inputs).toEqual({ layers: 36, latent: 320, bytesPerValue: 2 });
  });

  it("gives the size of a model too new for the engines, and says what else cannot run", async () => {
    const newest = await native(63.3e9, { dsa: { topk: 2048 }, quantization: { qformat_weight: "fp8_e4m3", qscheme_act: "BLOCK" } }).catch((e) => e);
    expect(newest.message).toMatch(/takes 59 GiB, but .*sparse attention, its quantized format/);
    expect(weightsAlone(newest.weightBytes, table.gpus)).toMatch(/fit on one .*H100/);
    expect(weightsAlone(610e9, table.gpus)).toMatch(/at least \d+ × /);
    await expect(native(1e8, {}, "mistralai/M-eagle")).rejects.toThrow(/helper/);
    const only = (...names: string[]) => fetchModel("a/b", { fetch: hub({ siblings: names.map((rfilename) => ({ rfilename })) }) });
    await expect(only("adapter_config.json", "adapter_model.safetensors")).rejects.toThrow(/LoRA/);
    await expect(only("model_index.json")).rejects.toThrow(/images or video/);
    await expect(only("README.md")).rejects.toThrow(/no config\.json/);
    await expect(only("config.json")).rejects.toThrow(/no weight files/);
  });

  it("says what is wrong with files and kinds it cannot serve", async () => {
    const info = { safetensors: { parameters: { BF16: 1 } } };
    await expect(fetchModel("a/b", { fetch: hub({ ...info, tags: ["mlx"] }, { quantization: { bits: 6 } }) })).rejects.toThrow(/Apple/);
    await expect(fetchModel("a/b", { fetch: hub(info, { architectures: ["XLMRobertaForSequenceClassification"] }) })).rejects.toThrow(/Rerankers/);
    await expect(fetchModel("a/b", { fetch: hub({ ...info, pipeline_tag: "text-to-speech" }) })).rejects.toThrow(/speech, images or video/);
  });

  it("reads configs that name or count their layers in another way", async () => {
    const read = async (config: object) => checkFit(await fetchModel("a/b", { fetch: hub({ safetensors: { parameters: { BF16: 1e8 } } }, config) }), presetSpecs(table, "NVIDIA L40S", 1));
    const gpt2 = await read({ architectures: ["GPT2LMHeadModel"], n_layer: 12, n_head: 12, n_embd: 768, n_positions: 1024 });
    expect(gpt2).toMatchObject({ fits: true, contextLength: 1024, kvBytesPerTokenPerGpu: 2 * 12 * 768 * 2 });
    const heads = { num_attention_heads: 32, num_key_value_heads: 2, head_dim: 128 };
    expect((await read({ architectures: ["NemotronHForCausalLM"], layers_block_type: ["mamba", "attention", "moe"], ...heads })).inputs.layers).toBe(3);
    await expect(read({ architectures: ["BrandNewForCausalLM"], blocks: 3 })).rejects.toThrow(/not known to the SGLang and vLLM/);
    await expect(read({ architectures: ["LlamaForCausalLM"] })).rejects.toThrow(/no usable "num_attention_heads"/);
  });

  it("knows what a quantized version was made from, and leaves NVFP4 out of the 8-bit ones", async () => {
    const info = { safetensors: { parameters: { BF16: 1 } }, tags: ["base_model:quantized:Qwen/Qwen3-8B"] };
    expect((await fetchModel("Qwen/Qwen3-8B-AWQ", { fetch: hub(info) })).quantizedFrom).toBe("Qwen/Qwen3-8B");
    const list = ["r/Qwen3-8B-NVFP4", "r/Qwen3-8B-FP8"].map((id) => ({ id, tags: ["safetensors", "fp8", "compressed-tensors"] }));
    const found = await findQuantized("Qwen/Qwen3-8B", 8, { fetch: (async () => Response.json(list)) as typeof fetch });
    expect(found.map((f) => f.id)).toEqual(["r/Qwen3-8B-FP8"]);
  });
});

describe("several models on the same GPUs", () => {
  const both = (requests: [number, number], specs = l40s) => planTogether(
    [{ model: qwen, options: { requests: requests[0], engine: "sglang" } }, { model: bge, options: { requests: requests[1], engine: "vllm" } }], specs, table, presets,
  );

  it("gives each a share that meets its need, never more than the GPU has", () => {
    const result = both([4, 10]);
    expect(result.verdict).toBe("yes");
    expect(result.placed.map((p) => p.gpu)).toEqual([0, 0]);
    expect(result.placed.reduce((sum, p) => sum + p.share, 0)).toBeLessThanOrEqual(1);
    // Everything each one claims fits in the memory that is free.
    const claimed = result.placed.reduce((sum, { plan: { fit } }) => sum + 600 + fit.memFraction * (fit.engine === "vllm" ? fit.inputs.totalMiB : fit.inputs.freeMiB), 0);
    expect(claimed).toBeLessThanOrEqual(l40s.gpus[0]!.memoryFreeMiB);
  });

  it("spreads over the GPUs, and refuses what cannot fit", () => {
    expect(new Set(both([12, 100], presetSpecs(table, "L40S", 2)).placed.map((p) => p.gpu)).size).toBe(2);
    expect(both([500, 10]).verdict).toBe("no");
    const large = { ...qwen, id: "a/large", parameters: { BF16: 70e9 } };
    expect(planTogether([{ model: large }, { model: bge }], l40s, table, presets)).toMatchObject({ placed: [], because: expect.stringMatching(/does not fit on one GPU/) });
  });

  it("writes one folder with a service, port and key for each", () => {
    const together = both([4, 10]);
    const made = filesTogether(together, l40s, [
      { baseline: baselines.sglang, options: { port: 11502, apiKey: "key-one-111" } }, { baseline: baselines.vllm, options: { port: 11503, apiKey: "key-two-222" } },
    ]);
    const compose = parse(made.files["compose.yaml"]!);
    const [first, second] = ["qwen2-5-7b-instruct", "bge-m3"];
    expect(Object.keys(compose.services)).toEqual([first, second]);
    expect(compose.services[second!].ports).toEqual(["11503:8000"]);
    expect(compose.services[second!].depends_on).toEqual({ [first!]: { condition: "service_healthy" } });
    expect(compose.services[first!].healthcheck.test).toContain("http://127.0.0.1:8000/health");
    expect(compose.services[first!].command).toContain(`--max-total-tokens=${together.placed[0]!.plan.fit.kvCapacityTokens}`);
    expect(made.files[".env"]).toMatch(/API_KEY_1=key-one-111[\s\S]*API_KEY_2=key-two-222/);
    // Every variable used is set.
    const used = [...made.files["compose.yaml"]!.matchAll(/\$\{([A-Z_0-9]+):\?/g)].map((m) => m[1]);
    for (const name of used) expect(made.files[".env"]).toContain(`${name}=`);
    expect(readRecords(made.files["bring-me-model.json"]!).map((r) => r.service)).toEqual([first, second]);
    expect(made.files["commands.txt"]).toContain("s/^API_KEY_2=//p");
  });
});
