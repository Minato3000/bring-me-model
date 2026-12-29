import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { explainPlan, maxActiveUsers, parseSpecs, planCapacity, type ModelInfo, type PlanOptions } from "../src/index.js";

const data = (name: string) => JSON.parse(readFileSync(new URL(`../../../data/${name}`, import.meta.url), "utf8"));
const model: ModelInfo = {
  id: "Qwen/Qwen2.5-7B-Instruct",
  revision: "a09a35458c702b33eeacc393d103063234e8bc28",
  gated: false,
  parameters: { BF16: 7615616512 },
  fileBytes: 15231299640,
  files: [],
  config: {
    architectures: ["Qwen2ForCausalLM"],
    num_hidden_layers: 28,
    num_attention_heads: 28,
    num_key_value_heads: 4,
    hidden_size: 3584, vocab_size: 152064,
    max_position_embeddings: 32768,
  },
};
const gpu = (index: number) => ({ index, name: "NVIDIA L40S", memoryTotalMiB: 49140, memoryFreeMiB: 48632 });
const specs = parseSpecs(JSON.stringify({ schemaVersion: 1, gpus: [gpu(0), gpu(1)] }));
const plan = (options: PlanOptions) => planCapacity(model, specs, data("gpus.json"), data("presets.json"), options);

/** Works out an explanation's formula from its shown inputs alone. */
function recalculate(formula: string, inputs: Record<string, number>): number {
  const names = ["floor", "ceil", "min", "maxActiveUsers", ...Object.keys(inputs)];
  const values = [Math.floor, Math.ceil, Math.min, maxActiveUsers, ...Object.values(inputs)];
  return new Function(...names, `return ${formula};`)(...values);
}

describe("explainPlan", () => {
  const cases: PlanOptions[] = [
    { workload: "chat", minTokensPerSecond: 20 },
    { workload: "rag", engine: "vllm", minTokensPerSecond: 20 },
    { engine: "vllm", kvCacheDtype: "fp8" },
    { tpSize: 2, contextLength: 8192 },
  ];

  it.each(cases)("gives formulas that reproduce every figure for %j", (options) => {
    const list = explainPlan(plan(options), model);
    expect(list.length).toBeGreaterThanOrEqual(5);
    for (const item of list) {
      expect([item.name, recalculate(item.formula, item.inputs)]).toEqual([item.name, item.value]);
      expect(item.source).not.toBe("");
    }
  });

  it("covers speed and users when they are worked out", () => {
    const names = explainPlan(plan(cases[0]!), model).map((e) => e.name);
    expect(names).toEqual(expect.arrayContaining(["Speed ceiling per request", "Active users"]));
  });

  it("has nothing to explain when the model does not fit", () => {
    expect(explainPlan(plan({ kvCacheDtype: "fp8" }), model)).toEqual([]);
  });
});
