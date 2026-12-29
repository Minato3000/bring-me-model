import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  answer,
  contextChoices,
  presetSpecs,
  maxActiveUsers,
  parseSpecs,
  planCapacity,
  type BenchmarkResult,
  type ModelInfo,
  type PlanOptions,
} from "../src/index.js";
import { writingWeights } from "../src/kind.js";

const data = (name: string) => JSON.parse(readFileSync(new URL(`../../../data/${name}`, import.meta.url), "utf8"));
const table = data("gpus.json");
const presets = data("presets.json");

const qwen: ModelInfo = {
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

const machine = (count = 1, name = "NVIDIA L40S") =>
  parseSpecs(
    JSON.stringify({
      schemaVersion: 1,
      os: "Linux",
      gpus: Array.from({ length: count }, (_, index) => ({
        index,
        name,
        memoryTotalMiB: 49140,
        memoryFreeMiB: 48632,
        driverVersion: "550.163.01",
      })),
      diskFreeMiB: 400000,
      dockerVersion: "29",
      composeVersion: "5",
      nvidiaContainerToolkit: true,
    }),
  );

const plan = (options: PlanOptions = {}, specs = machine(), model = qwen) =>
  planCapacity(model, specs, table, presets, options);
const chat = { inputTokens: 4000, outputTokens: 500 };

describe("planCapacity", () => {
  it("separates guaranteed from typical requests", () => {
    const result = plan(chat);
    expect(result.guaranteedRequests).toEqual({ value: 14, basis: "calculated" });
    expect(result.typicalRequests).toEqual({ value: 106, basis: "assumed" });
  });

  it("keeps the speed ceiling above what was measured", () => {
    // Measured with SGLang: 28.6 tokens/s for 1 request, 24.8 for 12.
    for (const [requests, measured] of [[1, 28.6], [12, 24.8]] as const) {
      const ceiling = plan({ ...chat, requests }).speedCeiling!.tokensPerSecond.value;
      expect(ceiling).toBeGreaterThan(measured);
      expect(ceiling).toBeLessThan(measured * 2.5);
    }
  });

  it("limits requests by the speed target", () => {
    const result = plan({ ...chat, minTokensPerSecond: 40 });
    expect(result.theoreticalRequests.value).toBeLessThan(result.typicalRequests!.value);
    const at = plan({ ...chat, requests: result.theoreticalRequests.value }).speedCeiling!.tokensPerSecond.value;
    expect(at).toBeGreaterThanOrEqual(40);
    expect(plan({ ...chat, minTokensPerSecond: 1000 }).theoreticalRequests.value).toBe(0);
  });

  it("estimates active users until a speed is measured", () => {
    const result = plan({ ...chat, minTokensPerSecond: 25, requestsPerMinutePerUser: 1 });
    // 3 s to the first token plus 500 tokens at 25 tokens/s.
    expect(result.activeUsers).toEqual({ value: maxActiveUsers(result.runningRequests, 1, 23), basis: "estimated" });
  });

  it("uses a measured speed in place of the ceiling", () => {
    const options = { ...chat, requestsPerMinutePerUser: 1, minTokensPerSecond: 20 };
    const good = plan({ ...options, measured: { requests: 32, tokensPerSecond: 25, firstTokenSeconds: 5 } });
    expect(good.activeUsers).toEqual({ value: maxActiveUsers(32, 1, 25), basis: "assumed" });
    expect(good.settings).toEqual({ maxRunningRequests: 33 });
    const slow = plan({ ...options, requests: 32, measured: { requests: 32, tokensPerSecond: 10 } });
    expect(slow.requirement!.met).toBe(false);
    expect(slow.activeUsers).toBeNull();
  });

  const step = (concurrency: number, tokensPerSecondMean: number) => ({
    concurrency,
    completed: concurrency,
    failed: 0,
    preemptions: 0,
    firstTokenP99Seconds: 2,
    tokensPerSecondMean,
  });
  const result: BenchmarkResult = {
    schemaVersion: 1,
    model: qwen.id,
    revision: qwen.revision,
    engine: "sglang",
    image: "lmsysorg/sglang:v0.5.16-cu129",
    kvCacheDtype: "bfloat16",
    contextLength: 32768,
    gpuNames: ["NVIDIA L40S"],
    inputTokens: 4000,
    outputTokens: 500,
    steps: [step(8, 26), step(32, 21), step(64, 15), step(96, 22)],
  };

  it("takes capacity from a matching benchmark, below the first failing load", () => {
    const planned = plan({ ...chat, requestsPerMinutePerUser: 1, benchmark: result });
    expect(planned.expectedRequests).toEqual({ value: 32, basis: "measured" });
    expect(planned.theoreticalRequests.value).toBe(106);
    expect(planned.settings).toEqual({ maxRunningRequests: 33 });
  });

  it("says when no higher load was seen to fail", () => {
    const capped = plan({ ...chat, benchmark: { ...result, steps: [step(8, 26), step(32, 21)] } });
    expect(capped.notes.join(" ")).toMatch(/may be higher/);
    expect(plan({ ...chat, benchmark: result }).notes.join(" ")).not.toMatch(/may be higher/);
  });

  it("ignores a benchmark of another setup", () => {
    const planned = plan({ ...chat, engine: "vllm", benchmark: result });
    expect(planned.notes.join(" ")).toMatch(/Benchmark ignored: it differs in engine, image/);
    expect(planned.speedBasis).toBe("estimated");
  });

  it("supports nothing when no tested load meets the targets", () => {
    const planned = plan({ ...chat, requests: 8, benchmark: { ...result, steps: [step(1, 5)] } });
    expect(planned.expectedRequests.value).toBe(0);
    expect(planned.requirement!.met).toBe(false);
    expect(planned.settings).toEqual({});
  });

  it("meets a need up to the expected figure and rules it out above the theoretical one", () => {
    // 24 of 105 is what the benchmark behind the estimate reached.
    expect(plan(chat)).toMatchObject({ expectedRequests: { value: 24, basis: "estimated" }, theoreticalRequests: { value: 106 } });
    expect([24, 25, 106, 107].map((requests) => plan({ ...chat, requests }).requirement!.met)).toEqual([true, null, null, false]);
    expect(plan({ ...chat, requests: 12, minTokensPerSecond: 1000 }).requirement!.met).toBe(false);
  });

  it("sets the engine limit to the count behind the figures", () => {
    const result = plan(chat);
    expect(result.runningRequests).toBe(24);
    expect(result.settings).toEqual({ maxRunningRequests: 25 });
  });

  it("uses a typical request when no size is given, smaller for a short context", () => {
    expect(plan().workings).toMatchObject({ inputTokens: 4000, outputTokens: 500 });
    expect(plan({ contextLength: 4096 }).workings).toMatchObject({ inputTokens: 2048, outputTokens: 1024 });
    expect(() => plan({ ...chat, contextLength: 4096 })).toThrow(/4500 tokens does not fit in a context of 4096/);
  });

  it("finds more GPUs where one is not enough", () => {
    expect(plan({ inputTokens: 30000, outputTokens: 2000, requests: 20 }, machine(2)).requirement!.tpSize).toBe(2);
    const result = plan({ inputTokens: 30000, outputTokens: 2000, requests: 20 });
    expect(result.requirement).toMatchObject({ met: false, tpSize: null });
  });

  it("always gives an expected figure, and says what it could not include", () => {
    const unknown = plan({}, machine(1, "NVIDIA GeForce RTX 4090"));
    expect(unknown).toMatchObject({ speedCeiling: null, limitedBy: "memory", expectedRequests: { value: 24 } });
    expect(unknown.notes.join(" ")).toMatch(/memory speed of this GPU is not known/);
    const moe = plan({}, machine(), { ...qwen, config: { ...qwen.config, num_experts: 8 } });
    expect(moe.expectedRequests.value).toBe(24);
    expect(moe.notes.join(" ")).toMatch(/every expert/);
  });

  it("counts processing power, which ends first on a card with much memory", () => {
    const empty = (name: string) => presetSpecs(table, name, 1);
    const h200 = plan({ ...chat, engine: "vllm" }, empty("NVIDIA H200"));
    // 989 TFLOPS, over 2 x 7.07 billion weights x 4500 tokens in the 25 seconds a reply takes.
    expect(h200).toMatchObject({ limitedBy: "processing", theoreticalRequests: { value: 388 }, expectedRequests: { value: 114 } });
    expect(answer(h200).because).toMatch(/hardware limit is 388, set by processing power/);
    // The card that was measured keeps its own figures.
    expect(plan({ ...chat, engine: "vllm" })).toMatchObject({ limitedBy: "speed", expectedRequests: { value: 42 } });
    // Short prompts are less work, and two cards do twice as much.
    expect(plan({ inputTokens: 500, outputTokens: 500 }, empty("NVIDIA H200")).workings.power!.limit).toBeGreaterThan(388 * 4);
    expect(plan({ ...chat, tpSize: 2 }, machine(2)).workings.power!.limit).toBeCloseTo(142 * 2, -1);
  });

  it("counts only the experts a token uses, and says when it cannot tell", () => {
    const experts = { num_hidden_layers: 48, hidden_size: 2048, vocab_size: 151936, num_experts: 128, num_experts_per_tok: 8, moe_intermediate_size: 768 };
    const moe = { ...qwen, parameters: { BF16: 30532122624 }, config: { ...qwen.config, ...experts } };
    expect(writingWeights(moe)! / 1e9).toBeCloseTo(3.04, 1);
    expect(writingWeights({ ...moe, config: { ...moe.config, num_experts_per_tok: undefined } })).toBeNull();
    const unknown = plan({}, machine(), { ...qwen, config: { ...qwen.config, num_experts: 8 } });
    expect(unknown.workings.power).toBeNull();
    expect(unknown.notes.join(" ")).toMatch(/processing power is left out/);
  });

  it("counts only the layers of a hybrid model that keep a cache, plus its fixed state", () => {
    const config = {
      architectures: ["Qwen3_5ForConditionalGeneration"],
      text_config: {
        num_hidden_layers: 32, num_attention_heads: 16, num_key_value_heads: 4, head_dim: 256, hidden_size: 4096,
        layer_types: Array.from({ length: 32 }, (_, i) => (i % 4 === 3 ? "full_attention" : "linear_attention")),
        linear_num_key_heads: 16, linear_num_value_heads: 32, linear_key_head_dim: 128, linear_value_head_dim: 128, linear_conv_kernel_dim: 4,
      },
    };
    const mixed = { ...qwen, config };
    const [vllm, sglang] = (["vllm", "sglang"] as const).map((engine) => plan({ ...chat, engine }, machine(), mixed));
    expect(vllm!.fit).toMatchObject({ unverified: false, kvBytesPerTokenPerGpu: 2 * 8 * 4 * 256 * 2, stateSlots: null });
    // 24 layers of 32 x 128 x 128 float32 values and an 8192 x 3 bfloat16 window.
    expect(vllm!.fit.stateBytesPerRequest).toBe(24 * (32 * 128 * 128 * 4 + 8192 * 3 * 2));
    expect(vllm!.typicalRequests!.value).toBe(Math.floor(vllm!.fit.kvCapacityTokens / (4500 + vllm!.fit.stateBytesPerRequest / 32768)));
    expect(sglang!.fit.stateSlots).toBeGreaterThan(0);
    expect(sglang!.typicalRequests!.value).toBeLessThanOrEqual(sglang!.fit.stateSlots!);
  });

  it("rejects requests longer than the context", () => {
    expect(() => plan({ inputTokens: 40000, outputTokens: 500 })).toThrow(/does not fit in a context/);
    expect(() => plan({ requests: 0 })).toThrow(/greater than zero/);
  });

  it("gives rough figures for an unknown architecture, and says so", () => {
    const odd = { ...qwen, config: { ...qwen.config, architectures: ["NemotronHForCausalLM"] } };
    const result = plan({ requests: 2 }, machine(), odd);
    expect(result).toMatchObject({ status: "fits", fit: { unverified: true }, requirement: { met: true } });
    expect(result.fit.warnings.join(" ")).toMatch(/not confirmed/);
  });

  it("describes one consistent setup when more GPUs are needed", () => {
    const result = plan({ inputTokens: 30000, outputTokens: 2000, requests: 20 }, machine(2));
    expect(result.fit.tpSize).toBe(2);
    expect(result.values.gpus.value).toBe(2);
    expect(result.guaranteedRequests.value).toBe(result.fit.guaranteedRequests);
    expect(result.settings).toEqual({ maxRunningRequests: 21 });
    expect(result.notes.join(" ")).toMatch(/Using 2 GPUs/);
  });

  it("gives the engine its spare slot only where needed", () => {
    expect(plan({ requests: 12 }).settings).toEqual({ maxRunningRequests: 13 });
    expect(plan({ requests: 12, engine: "vllm" }).settings).toEqual({ maxRunningRequests: 12 });
  });

  it("says when others use the memory", () => {
    const small = parseSpecs(JSON.stringify({
      schemaVersion: 1,
      gpus: [{ index: 0, name: "NVIDIA L40S", memoryTotalMiB: 49140, memoryFreeMiB: 23000 }],
    }));
    const result = plan({}, small);
    expect(result.status).toBe("does-not-fit");
    expect(result.fit.blocked).toBe("busy");
  });

  it("fills values from a named workload", () => {
    expect(plan({ workload: "chat" }).typicalRequests!.value).toBe(106);
    expect(plan({ workload: "chat", outputTokens: 1000 }).typicalRequests!.value).toBe(96);
    expect(() => plan({ workload: "nope" })).toThrow(/Choose one of: chat, rag, coding/);
  });

  it("says when a requirement holds only at the expected size", () => {
    expect(plan({ ...chat, requests: 32 }).notes.join(" ")).toMatch(/at the full context of 32768, 14 fit/);
    expect(plan({ ...chat, requests: 12 }).notes).toEqual([]);
  });

  it("flags a request rate that the reply speed cannot support", () => {
    const result = plan({ workload: "coding", minTokensPerSecond: 20 });
    expect(result.notes.join(" ")).toMatch(/cannot make 4 requests a minute/);
  });

  it("has a source for every GPU figure", () => {
    for (const gpu of table.gpus) expect(gpu.source).toMatch(/^https:\/\//);
  });

  it("knows the RTX PRO Blackwell cards", () => {
    const name = "NVIDIA RTX PRO 6000 Blackwell Server Edition";
    expect(plan({}, machine(1, name)).speedCeiling).not.toBeNull();
  });

  it("disables context presets above the model maximum", () => {
    const enabled = contextChoices(qwen, presets).filter((c) => c.enabled).map((c) => c.tokens);
    expect(enabled).toEqual([4096, 8192, 16384, 32768]);
  });
});
