import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { checkFit, explainPlan, explainSteps, generate, maxActiveUsers, planCapacity, presetSpecs, requestsOf, type ModelInfo, type PlanOptions } from "../src/index.js";
import { requestBytes, windowsOf } from "../src/windows.js";

const root = new URL("../../../", import.meta.url);
const data = (name: string) => JSON.parse(readFileSync(new URL(`data/${name}`, root), "utf8"));
const table = data("gpus.json");
const presets = data("presets.json");
const types = (globals: number, locals: number) => [...Array(locals).fill("sliding_attention"), ...Array(globals).fill("full_attention")];

// The shape of google/gemma-4-26B-A4B-it, at a size that fits one L40S.
const gemma4: ModelInfo = {
  id: "google/gemma-4-26B-A4B-it", revision: "a".repeat(40), gated: false, parameters: {}, fileBytes: 27e9, files: [],
  config: {
    architectures: ["Gemma4ForConditionalGeneration"], quantization_config: { quant_method: "compressed-tensors" },
    text_config: {
      model_type: "gemma4_text", num_hidden_layers: 30, num_attention_heads: 16, num_key_value_heads: 8, head_dim: 256, hidden_size: 2816, vocab_size: 262144,
      num_global_key_value_heads: 2, global_head_dim: 512, sliding_window: 1024, layer_types: types(5, 25), max_position_embeddings: 262144,
    },
  },
};
const plan = (options: PlanOptions = {}, gpus = 1) => planCapacity(gemma4, presetSpecs(table, "L40S", gpus), table, presets, options);
const usual = { inputTokens: 4000, outputTokens: 500, contextLength: 32768 };

describe("models with local and global layers", () => {
  it("counts Gemma 4's two sorts of layers by their own sizes", () => {
    for (const engine of ["sglang", "vllm"] as const) {
      const { fit } = plan({ ...usual, engine });
      // 5 layers x 2 heads x 512, and 25 x 8 x 256, for keys and values of 2 bytes.
      expect(fit.kvBytesPerTokenPerGpu).toBe(20480);
      expect(fit.local).toMatchObject({ bytesPerToken: 204800, window: 1024 });
      expect(fit).toMatchObject({ fits: true, unverified: true });
    }
    // A long request takes little more than a short one, where all layers together would take 7.5 GiB.
    const { fit } = plan({ ...usual, engine: "vllm" });
    expect(requestBytes(fit, 32768) / 2 ** 30).toBeCloseTo(0.83, 2);
    expect(requestBytes(fit, 500)).toBe(500 * 225280);
  });

  it("splits SGLang's memory as SGLang does, and holds what it says", () => {
    const { fit } = plan({ ...usual, engine: "sglang" });
    const { ratio, poolTokens, bytesPerToken, workTokens, keptTokens } = fit.local!;
    const pool = (fit.inputs.freeMiB * fit.memFraction - fit.inputs.weightsExactMiB) * 2 ** 20;
    expect(fit.kvCapacityTokens).toBe(Math.floor(pool / (20480 + ratio! * bytesPerToken)));
    expect(poolTokens).toBe(Math.floor(fit.kvCapacityTokens * ratio!));
    const n = requestsOf(fit, 4500);
    expect(n * 4500).toBeLessThanOrEqual(fit.kvCapacityTokens);
    expect(n * keptTokens + workTokens).toBeLessThanOrEqual(poolTokens!);
    // The engine's own share, 0.8, holds fewer.
    expect(n).toBeGreaterThan(Math.floor(pool / (20480 + 0.8 * bytesPerToken) / 4500));
    expect(fit.guaranteedRequests).toBeGreaterThanOrEqual(1);
  });

  it("writes the share for SGLang only", () => {
    for (const engine of ["sglang", "vllm"] as const) {
      const made = plan({ ...usual, engine });
      const baseline = readFileSync(new URL(engine === "vllm" ? "model-compose-standards/compose.vllm.yaml" : "model-compose-standards/compose.yaml", root), "utf8");
      const text = JSON.stringify(generate(baseline, gemma4, made.fit));
      expect(text.includes(`--swa-full-tokens-ratio=${made.fit.local!.ratio}`)).toBe(engine === "sglang");
      expect(text.includes("--swa-full-tokens-ratio")).toBe(engine === "sglang");
    }
  });

  it("shows a working that gives the same figures", () => {
    for (const engine of ["sglang", "vllm"] as const) for (const gpus of [1, 2]) {
      const made = plan({ ...usual, engine, parallel: gpus > 1 ? "data" : "auto" }, gpus);
      const list = explainPlan(made, gemma4);
      expect(list.map((e) => e.name).join()).toMatch(/local layers/);
      for (const { name, formula, inputs, value } of list) {
        const names = ["floor", "ceil", "min", "maxActiveUsers", ...Object.keys(inputs)];
        expect(new Function(...names, `return ${formula}`)(Math.floor, Math.ceil, Math.min, maxActiveUsers, ...Object.values(inputs)), `${engine} ${name}`).toBeCloseTo(value, 6);
      }
      expect(explainSteps(made).length).toBeGreaterThan(3);
    }
  });

  it("holds one request that fills the context wherever it says it fits, at any size", () => {
    let fitted = 0;
    for (const engine of ["sglang", "vllm"] as const) for (const context of [500, 2048, 32768, 262144]) for (const requestTokens of [100, 4500, 200000]) for (const value of [28, 30, 32, 36, 44]) {
      const fit = checkFit(gemma4, presetSpecs(table, "L40S", 1), { engine, contextLength: context, requestTokens, memory: { value, unit: "GB" } });
      if (fit.fits) { fitted++; expect(fit.guaranteedRequests).toBeGreaterThanOrEqual(1); } else expect(fit.guaranteedRequests).toBe(0);
      if (fit.local!.ratio !== null) { expect(fit.local!.ratio).toBeGreaterThan(0); expect(fit.local!.ratio).toBeLessThanOrEqual(1); }
    }
    expect(fitted).toBeGreaterThan(40);
  });

  it("keeps every layer whole where the engine does", () => {
    const shape = { kvHeads: 8, headDim: 128 };
    const gemma3 = { model_type: "gemma3_text", num_hidden_layers: 62, sliding_window: 1024, sliding_window_pattern: 6 };
    expect(windowsOf("sglang", "Gemma3ForConditionalGeneration", gemma3, shape)).toBeNull();
    // 10 global and 52 local layers; vLLM fills the last of its groups of 10.
    expect(windowsOf("vllm", "Gemma3ForConditionalGeneration", gemma3, shape)).toMatchObject({ global: { layers: 10 }, local: { layers: 60 } });
    const qwen = { num_hidden_layers: 4, sliding_window: 4096, use_sliding_window: false };
    expect(windowsOf("vllm", "Qwen2ForCausalLM", qwen, shape)).toBeNull();
    expect(windowsOf("vllm", "MistralForCausalLM", { num_hidden_layers: 4, sliding_window: 4096 }, shape)).toBeNull();
    // gpt-oss, and layers that read the cache of others.
    const oss = { num_hidden_layers: 24, sliding_window: 128, layer_types: types(12, 12) };
    expect(windowsOf("sglang", "GptOssForCausalLM", oss, shape)).toMatchObject({ global: { layers: 12 }, local: { layers: 12 }, window: 128 });
    const small = { num_hidden_layers: 8, num_kv_shared_layers: 4, sliding_window: 512, layer_types: [...types(1, 3), ...types(1, 3)] };
    expect(windowsOf("vllm", "Gemma4ForConditionalGeneration", small, shape)).toMatchObject({ global: { layers: 1 }, local: { layers: 3 } });
    expect(windowsOf("sglang", "Gemma4ForConditionalGeneration", small, shape)).toMatchObject({ global: { layers: 2 }, local: { layers: 6 } });
  });
});
