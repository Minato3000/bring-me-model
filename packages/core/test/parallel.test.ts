import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  benchmarkMismatches, checkFit, explainPlan, generate, maxActiveUsers, planCapacity, presetSpecs,
  PRESET_COUNTS, type ModelInfo, type PlanOptions,
} from "../src/index.js";

const file = (path: string) => readFileSync(new URL(`../../../${path}`, import.meta.url), "utf8");
const table = JSON.parse(file("data/gpus.json"));
const presets = JSON.parse(file("data/presets.json"));
const model: ModelInfo = {
  id: "Qwen/Qwen2.5-7B-Instruct",
  revision: "a09a35458c702b33eeacc393d103063234e8bc28",
  gated: false,
  parameters: { BF16: 7615616512 },
  fileBytes: 15231299640,
  files: [],
  config: {
    architectures: ["Qwen2ForCausalLM"], num_hidden_layers: 28, num_attention_heads: 28,
    num_key_value_heads: 4, hidden_size: 3584, vocab_size: 152064, max_position_embeddings: 32768,
  },
};
const four = presetSpecs(table, "L40S", 4);
const plan = (options: PlanOptions, specs = four) => planCapacity(model, specs, table, presets, options);

describe("GPU presets", () => {
  it("builds empty GPUs from sourced memory sizes and says nothing was probed", () => {
    expect(four.gpus).toHaveLength(4);
    expect(four.gpus[3]).toMatchObject({ index: 3, name: "NVIDIA L40S", memoryTotalMiB: 49140, driverVersion: null });
    // Without an idle reading: the data sheet's GB as 10^9 bytes, below what nvidia-smi reports.
    expect(presetSpecs(table, "nvidia h200").gpus[0]!.memoryTotalMiB).toBe(134468);
    for (const gpu of table.gpus) expect(gpu.memoryGB).toBeGreaterThan(0);
    for (const n of PRESET_COUNTS) expect(presetSpecs(table, "L40S", n).gpus).toHaveLength(n);
    const fit = checkFit(model, four);
    expect(fit.warnings.join(" ")).toMatch(/Assumes 4 empty NVIDIA L40S/);
    expect(fit.warnings.join(" ")).not.toMatch(/was not detected/);
  });

  it("refuses unknown GPUs and other counts", () => {
    expect(() => presetSpecs(table, "GTX 1", 1)).toThrow(/not in the list/);
    expect(() => presetSpecs(table, "L40S", 3)).toThrow(/1, 2, 4, 8/);
  });
});

describe("parallel modes", () => {
  it.each([
    ["auto", 1, 1], ["tensor", 4, 1], ["data", 1, 4], ["both", 2, 2],
  ] as const)("%s uses TP %i and DP %i on four GPUs", (parallel, tp, dp) => {
    const fit = checkFit(model, four, { parallel });
    expect([fit.tpSize, fit.dpSize, fit.gpuIds.length]).toEqual([tp, dp, tp * dp]);
    expect(fit.guaranteedRequests).toBe(dp * Math.floor(fit.kvCapacityTokens / fit.contextLength));
  });

  it("counts capacity per copy and the engine limit per copy", () => {
    const one = plan({ workload: "chat" }, presetSpecs(table, "L40S", 1));
    const copies = plan({ workload: "chat", parallel: "data" });
    expect(copies.fit.kvCapacityTokens).toBe(one.fit.kvCapacityTokens);
    expect(copies.typicalRequests!.value).toBe(4 * one.typicalRequests!.value);
    const asked = plan({ parallel: "data", requests: 30 });
    expect(asked.requirement?.met).toBe(true);
    expect(asked.settings.maxRunningRequests).toBe(8 + 1);
    expect(plan({ parallel: "data", requests: 999 }).requirement?.met).toBe(false);
  });

  it("divides the speed ceiling's load between the copies", () => {
    const options = { inputTokens: 4000, outputTokens: 500, requests: 8 };
    expect(plan({ ...options, parallel: "data" }).speedCeiling!.tokensPerSecond.value).toBe(
      plan({ ...options, requests: 2 }, presetSpecs(table, "L40S", 1)).speedCeiling!.tokensPerSecond.value,
    );
  });

  it("refuses layouts that cannot be built", () => {
    const one = presetSpecs(table, "L40S", 1);
    for (const parallel of ["tensor", "data", "both"] as const) {
      expect(() => checkFit(model, one, { parallel })).toThrow(/needs at least/);
    }
    expect(() => checkFit(model, presetSpecs(table, "L40S", 2), { parallel: "both" })).toThrow(/at least 4/);
    expect(() => checkFit(model, four, { parallel: "data", tpSize: 2 })).toThrow(/does not split/);
    expect(() => checkFit(model, four, { parallel: "tensor", dpSize: 2 })).toThrow(/one copy/);
    expect(() => checkFit(model, four, { tpSize: 4, dpSize: 2 })).toThrow(/cannot be divided over/);
    expect(() => checkFit(model, four, { dpSize: 0 })).toThrow(/whole number/);
    expect(() => checkFit(model, four, { parallel: "rows" as "auto" })).toThrow(/auto, tensor, data or both/);
  });

  it.each([
    ["sglang", "compose.yaml", "--tp-size=2", "--dp-size=2"],
    ["vllm", "compose.vllm.yaml", "--tensor-parallel-size=2", "--data-parallel-size=2"],
  ] as const)("writes the %s flags and GPU ids", (engine, baseline, tp, dp) => {
    const fit = checkFit(model, four, { engine, parallel: "both" });
    const files = generate(file(`model-compose-standards/${baseline}`), model, fit);
    expect(files.compose).toContain(tp);
    expect(files.compose).toContain(dp);
    expect(files.compose).toContain('device_ids: ["0", "1", "2", "3"]');
    const single = generate(file(`model-compose-standards/${baseline}`), model, checkFit(model, four, { engine }));
    expect(single.compose).not.toContain(dp.split("=")[0]);
    // Without this, vLLM tensor parallel hangs on GPUs that cannot reach each other directly.
    expect(files.compose.includes('VLLM_SKIP_P2P_CHECK: "0"')).toBe(engine === "vllm");
  });

  it("explains figures that still recalculate exactly", () => {
    for (const parallel of ["tensor", "data", "both"] as const) {
      const list = explainPlan(plan({ parallel, workload: "chat", minTokensPerSecond: 20, requests: 9 }), model);
      expect(list.map((e) => e.name)).toContain("Speed ceiling per request");
      for (const { formula, inputs, value, name } of list) {
        const names = ["floor", "ceil", "min", "maxActiveUsers", ...Object.keys(inputs)];
        const values = [Math.floor, Math.ceil, Math.min, maxActiveUsers, ...Object.values(inputs)];
        expect([name, new Function(...names, `return ${formula};`)(...values)]).toEqual([name, value]);
      }
    }
  });

  it("does not apply a tensor benchmark to a data-parallel setup", () => {
    const setup = {
      model: model.id, revision: model.revision, engine: "vllm", image: "i", kvCacheDtype: "bfloat16",
      contextLength: 32768, gpuNames: ["a", "a"], inputTokens: 1, outputTokens: 1, tpSize: 1, dpSize: 2,
    };
    const older = { ...setup, tpSize: undefined, dpSize: undefined, schemaVersion: 1 as const, steps: [] };
    expect(benchmarkMismatches(older, setup)).toEqual(["tpSize", "dpSize"]);
    expect(benchmarkMismatches(older, { ...setup, tpSize: 2, dpSize: 1 })).toEqual([]);
  });
});
