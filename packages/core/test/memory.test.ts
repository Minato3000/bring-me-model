import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { checkFit, deploymentFiles, memoryGuide, memoryNeeds, memoryParts, parseSpecs, planCapacity, readRecord, requestsOf, type ModelInfo } from "../src/index.js";

const read = (path: string) => readFileSync(new URL(`../../../${path}`, import.meta.url), "utf8");
const model: ModelInfo = {
  id: "Qwen/Qwen3-8B", revision: "a".repeat(40), gated: false, fileBytes: 16.4e9, parameters: { BF16: 8.19e9 }, files: ["config.json", "model.safetensors"],
  config: { architectures: ["Qwen3ForCausalLM"], num_hidden_layers: 36, num_attention_heads: 32, num_key_value_heads: 8, head_dim: 128, hidden_size: 4096, max_position_embeddings: 40960 },
} as unknown as ModelInfo;
const machine = (...free: number[]) => parseSpecs(JSON.stringify({ schemaVersion: 1, os: "Linux", gpus: free.map((memoryFreeMiB, index) => ({ index, name: "NVIDIA L40S", memoryTotalMiB: 49140, memoryFreeMiB })) }));
const load = { requests: 12, tokens: 4096 };

describe("a chosen amount of GPU memory", () => {
  for (const engine of ["sglang", "vllm"] as const) {
    it(`finds the smallest and the suggested amount for ${engine}`, () => {
      const options = { engine, contextLength: 16384 };
      const { smallestGB, suggestedGB } = memoryNeeds(model, machine(48632), options, load);
      const at = (value: number) => checkFit(model, machine(48632), { ...options, memory: { value, unit: "GB" } });
      expect(at(smallestGB!).fits).toBe(true);
      expect(at(smallestGB! - 1)).toMatchObject({ fits: false, blocked: "memory" });
      expect(requestsOf(at(suggestedGB!), load.tokens)).toBeGreaterThanOrEqual(12);
      expect(requestsOf(at(suggestedGB! - 1), load.tokens)).toBeLessThan(12);
      const parts = memoryParts(at(suggestedGB!));
      expect(parts.weightsMiB + parts.requestsMiB + parts.engineMiB).toBeCloseTo(suggestedGB! * 1024, 0);
    });
  }

  it("needs that much free, and does not count what others leave over", () => {
    const beside = checkFit(model, machine(30000), { memory: { value: 26, unit: "GB" } });
    expect(beside).toMatchObject({ fits: true, memoryMiB: 26 * 1024 });
    expect(beside.kvCapacityTokens).toBe(checkFit(model, machine(48632), { memory: { value: 26, unit: "GB" } }).kvCapacityTokens);
    expect(checkFit(model, machine(20000), { memory: { value: 26, unit: "GB" } })).toMatchObject({ fits: false, blocked: "busy" });
    expect(checkFit(model, machine(48632), { memory: { value: 50, unit: "%" } }).memoryMiB).toBe(24570);
    expect(() => checkFit(model, machine(48632), { memory: { value: 101, unit: "%" } })).toThrow(/100%/);
  });

  it("gives each engine its own kind of fraction, and records the amount", () => {
    const [table, presets] = ["data/gpus.json", "data/presets.json"].map((f) => JSON.parse(read(f)));
    const files = (engine: "vllm" | "sglang", file: string) => {
      const plan = planCapacity(model, machine(48632), table, presets, { engine, contextLength: 16384, memory: { value: 26, unit: "GB" } });
      return deploymentFiles(read(`model-compose-standards/${file}`), model, plan, machine(48632), {}).files;
    };
    const vllm = files("vllm", "compose.vllm.yaml");
    // 26 GB less the CUDA context, of all 49140 MiB.
    expect(vllm["compose.yaml"]).toContain("--gpu-memory-utilization=0.529");
    expect(readRecord(vllm["bring-me-model.json"]!).memoryMiB).toBe(26624);
    const sglang = files("sglang", "compose.yaml");
    expect(sglang["compose.yaml"]).toMatch(/--max-total-tokens=\d+/);
    // One that may take the whole GPU is written as before.
    const whole = planCapacity(model, machine(48632), table, presets, { engine: "sglang" });
    expect(readRecord(deploymentFiles(read("model-compose-standards/compose.yaml"), model, whole, machine(48632), {}).files["bring-me-model.json"]!).memoryMiB).toBeUndefined();
  });
});

describe("the memory to look for in a GPU", () => {
  const [table, presets] = ["data/gpus.json", "data/presets.json"].map((f) => JSON.parse(read(f)));
  const guide = (free: number[], options: object) => {
    const specs = machine(...free);
    return memoryGuide(model, planCapacity(model, specs, table, presets, { engine: "vllm", ...options }), specs, table, presets, options)!;
  };
  /** The plan on one L40S that had this much memory. */
  const at = (gb: number, requests?: number) => planCapacity(model, parseSpecs(JSON.stringify({ schemaVersion: 1, os: "Linux", gpus: [{ index: 0, name: "NVIDIA L40S", memoryTotalMiB: gb * 1024, memoryFreeMiB: gb * 1024 }] })), table, presets, { engine: "vllm", requests });

  it("gives the least to load, for the need, and the most that helps", () => {
    const { load, need, most, tooSlow, gpus } = guide([48632], { requests: 8 });
    expect({ gpus, tooSlow }).toEqual({ gpus: 1, tooSlow: false });
    expect([at(load).fit.fits, at(load - 1).fit.fits]).toEqual([true, false]);
    const tokens = at(48).workings.tokensPerRequest;
    expect(requestsOf(at(need!).fit, tokens)).toBeGreaterThanOrEqual(8);
    expect(requestsOf(at(need! - 1).fit, tokens)).toBeLessThan(8);
    const limit = (gb: number) => at(gb).theoreticalRequests.value;
    expect(limit(most!)).toBe(limit(1000));
    expect(limit(most! - 1)).toBeLessThan(limit(1000));
  });

  it("does not depend on what is free now, and says when speed is the problem", () => {
    expect(guide([9000], { requests: 8 })).toEqual(guide([48632], { requests: 8 }));
    expect(guide([48632], { requests: 500 }).tooSlow).toBe(true);
    expect(guide([48632], {}).need).toBeNull();
    expect(guide([48632, 48632], { parallel: "data" }).gpus).toBe(2);
    expect(guide([48632], { minTokensPerSecond: 500 })).toMatchObject({ most: null, tooSlow: true });
  });
});
