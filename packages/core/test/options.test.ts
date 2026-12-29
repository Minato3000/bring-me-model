import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  answer,
  capacityOf,
  compareHardware,
  deploymentFiles,
  maxActiveUsers,
  planCapacity,
  presetSpecs,
  rankSettings,
  slotsForUsers,
  withCustomGpu,
  type BenchmarkResult,
  type ModelInfo,
  type PlanOptions,
  explainSteps,
  findQuantized,
  quantizations,
  newApiKey,
  readRecord,
  weightBits,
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
const l40s = (count = 1) => presetSpecs(table, "L40S", count);
const plan = (options: PlanOptions, specs = l40s()) => planCapacity(model, specs, table, presets, options);
const chat = { workload: "chat" };

/** A vLLM benchmark of this setup in which 42 requests met the targets. */
const benchmark: BenchmarkResult = {
  schemaVersion: 1, model: model.id, revision: model.revision, engine: "vllm", image: "vllm/vllm-openai:v0.32.0-cu129",
  kvCacheDtype: "bfloat16", contextLength: 32768, gpuNames: ["NVIDIA L40S"], inputTokens: 4000, outputTokens: 500,
  steps: [[42, 20.3], [43, 19.7]].map(([concurrency, speed]) => ({
    concurrency: concurrency!, completed: 100, failed: 0, preemptions: 0, firstTokenP99Seconds: 2, tokensPerSecondMean: speed!,
  })),
};

describe("users as the need", () => {
  it("inverts the user count: the fewest slots that serve them", () => {
    for (const users of [1, 7, 48, 500, 5000]) {
      const slots = slotsForUsers(users, 1, 28);
      expect(maxActiveUsers(slots, 1, 28)).toBeGreaterThanOrEqual(users);
      if (slots > 1) expect(maxActiveUsers(slots - 1, 1, 28)).toBeLessThan(users);
    }
  });

  it("turns users into requests at the slowest speed accepted", () => {
    // 3 s to the first token + 500 tokens at 20 tokens/s = 28 s per request.
    const result = plan({ ...chat, users: 48 });
    expect(result.requirement).toMatchObject({ activeUsers: 48, requests: slotsForUsers(48, 1, 28), met: null });
    expect(result.activeUsers!.value).toBeGreaterThanOrEqual(48);
    expect(plan({ ...chat, users: 480, activeShare: 0.1 }).requirement).toEqual(result.requirement);
  });

  it("uses the measured speed once there is one", () => {
    const options = { ...chat, engine: "vllm", users: 60 } as const;
    // 2 s + 500 / 20.3 = 26.6 s, shorter than the 28 s assumed without a benchmark.
    const measured = plan({ ...options, benchmark });
    expect(measured.requirement).toMatchObject({ requests: slotsForUsers(60, 1, 2 + 500 / 20.3), met: true });
    expect(measured.requirement!.requests).toBeLessThan(plan(options).requirement!.requests);
  });

  it("refuses a need it cannot work out", () => {
    expect(() => plan({ ...chat, users: 5, requests: 5 })).toThrow(/not both/);
    expect(() => plan({ ...chat, users: 5, activeShare: 2 })).toThrow(/active share/);
    expect(() => plan({ ...chat, users: -1 })).toThrow(/Users must be/);
  });

  it("does not change the caller's options", () => {
    const options = { inputTokens: 100, outputTokens: 100, requestsPerMinutePerUser: 1, users: 5 };
    plan(options);
    expect(options).not.toHaveProperty("minTokensPerSecond");
  });
});

describe("answer", () => {
  const say = (options: PlanOptions) => answer(plan(options));
  const vllm = { ...chat, engine: "vllm" as const };

  it("says yes up to the expected figure, tight up to the theoretical one, then no", () => {
    // SGLang reached 24 here in a benchmark.
    expect([24, 25, 105, 107].map((requests) => say({ ...chat, requests }).verdict)).toEqual(["yes", "tight", "tight", "no"]);
    expect(say({ ...chat, requests: 12 })).toMatchObject({ because: expect.stringMatching(/Plan for about 24 at once; the hardware limit is \d+, set by GPU memory\. This is an estimate/) });
  });

  it("names a benchmark behind the figures", () => {
    expect(say({ ...vllm, requests: 42, benchmark })).toMatchObject({ verdict: "yes", measured: true, because: expect.stringMatching(/Plan for about 42 .*Measured in your benchmark/) });
    expect(say({ ...vllm, requests: 43, benchmark }).verdict).toBe("tight");
    const short = { ...benchmark, steps: [{ ...benchmark.steps[0]!, concurrency: 12 }] };
    expect(say({ ...vllm, requests: 13, benchmark: short }).because).toMatch(/about 12 or more at once/);
    const slow = { ...benchmark, steps: [{ ...benchmark.steps[0]!, tokensPerSecondMean: 5 }] };
    expect(say({ ...vllm, requests: 1, benchmark: slow })).toMatchObject({ verdict: "no", because: expect.stringMatching(/No load in your benchmark/) });
  });

  it("answers for an architecture whose memory use is not confirmed", () => {
    const odd = { ...model, config: { ...model.config, architectures: ["NemotronHForCausalLM"] } };
    const result = planCapacity(odd, l40s(), table, presets, { ...chat, requests: 2 });
    expect(capacityOf(result).expectedRequests).toBe(24);
    expect(answer(result).verdict).toBe("yes");
  });
});

describe("rankSettings", () => {
  const rank = (options = {}, specs = l40s(2)) => rankSettings(model, specs, table, presets, { ...chat, ...options });

  it("prefers the fewest GPUs that are likely to do", () => {
    const [small] = rank({ requests: 20 });
    expect(small!.answer.verdict).toBe("yes");
    expect(small!.plan.fit.gpuIds).toHaveLength(1);
    expect(rank({ requests: 60 })[0]!.plan.fit.gpuIds).toHaveLength(2);
    expect(rank({ requests: 20, useAllGpus: true })[0]!.plan.fit.gpuIds).toHaveLength(2);
  });

  it("prefers whole copies to a split one of similar promise", () => {
    const two = rank({ engine: "vllm", requests: 80 });
    expect(two.slice(0, 2).map((s) => [s.plan.fit.tpSize, s.plan.fit.dpSize])).toEqual([[1, 2], [2, 1]]);
  });

  it("tries each setup once, and only what was asked for", () => {
    const setups = rank().map((s) => `${s.engine} ${s.plan.fit.tpSize}x${s.plan.fit.dpSize}`);
    expect(new Set(setups).size).toBe(setups.length);
    expect(setups).toHaveLength(6);
    expect(rank({ engine: "sglang", parallel: "data" }).map((s) => s.engine)).toEqual(["sglang"]);
    expect(() => rank({ parallel: "both" })).toThrow(/at least 4/);
  });

  it("uses a benchmark for the setup it measured", () => {
    const measured = rank({ stored: [benchmark] }, l40s()).find((s) => s.engine === "vllm")!;
    expect(measured.capacity).toMatchObject({ expectedRequests: 42 });
    expect(measured.plan.measuredSpeed).toBe(20.3);
  });
});

describe("compareHardware", () => {
  const compare = (options = {}) => compareHardware(model, table, presets, { ...chat, ...options });

  it("counts servers from what one serves", () => {
    const [option] = compare({ gpus: ["L40S"], count: 1, engine: "vllm", requests: 100 }).options;
    // 107 in theory, 42 benchmarked.
    expect(option).toMatchObject({ gpu: "NVIDIA L40S", gpusPerServer: 1, servers: { atLeast: 1, expected: 3 } });
  });

  it("chooses the server size with the fewest GPUs, and lists GPUs in that order", () => {
    const { options } = compare({ users: 1000 });
    const totals = options.map((o) => o.servers!.expected * o.gpusPerServer);
    expect(totals).toEqual([...totals].sort((a, b) => a - b));
    for (const o of options) {
      expect(o.setting.capacity.expectedUsers * o.servers!.expected).toBeGreaterThanOrEqual(1000);
      expect(o.servers!.atLeast).toBeLessThanOrEqual(o.servers!.expected);
    }
    const small = compare({ users: 100, gpus: ["L40S"] }).options[0]!;
    const share = compare({ users: 1000, activeShare: 0.1, gpus: ["L40S"] }).options[0]!;
    expect(share.servers).toEqual(small.servers);
  });

  it("compares side by side without a need, and explains what cannot run", () => {
    const big = { ...model, parameters: { BF16: 32e9 }, fileBytes: 64e9 };
    const { options, rejected } = compareHardware(big, table, presets, { ...chat, count: 1 });
    expect(options.every((o) => o.servers === null)).toBe(true);
    expect(options[0]!.gpu).toBe("NVIDIA H200");
    expect(rejected.find((r) => r.gpu === "NVIDIA L40S")!.reason).toMatch(/too big for one L40S\. The model alone takes about 60 GiB/);
  });

  it("counts users at the default rate", () => {
    expect(compareHardware(model, table, presets, { users: 10 }).options.length).toBeGreaterThan(0);
    expect(compare().options.some((o) => o.gpu.includes("Max-Q"))).toBe(false);
    expect(() => compare({ users: 10, requests: 10 })).toThrow(/not both/);
  });
});

describe("custom GPU", () => {
  it("is planned like a listed one", () => {
    const own = withCustomGpu(table, { name: "Next GPU", memoryGB: 96, bandwidthGBs: 1728 });
    const { options } = compareHardware(model, own, presets, { ...chat, count: 1, engine: "vllm", gpus: ["Next GPU", "L40S"] });
    expect(options[0]!.gpu).toBe("Next GPU");
    expect(table.gpus.some((g: { name: string }) => g.name === "Next GPU")).toBe(false);
    expect(() => withCustomGpu(table, { name: "l40s", memoryGB: 1, bandwidthGBs: 1 })).toThrow(/already/);
    expect(() => withCustomGpu(table, { memoryGB: 0, bandwidthGBs: 1 })).toThrow(/memory in GB/);
  });
});

describe("deploymentFiles", () => {
  const baseline = file("model-compose-standards/compose.yaml");
  it("makes three files and the record, or none when the need is ruled out", () => {
    const made = deploymentFiles(baseline, model, plan({ requests: 12 }), l40s());
    expect(Object.keys(made.files)).toEqual(["compose.yaml", ".env", "commands.txt", "bring-me-model.json"]);
    expect(made.files["compose.yaml"]!.split("\n").length).toBeLessThan(45);
    expect(made.files["commands.txt"]!.split("\n").length).toBeLessThan(25);
    expect(made.files["compose.yaml"]).toContain("--max-running-requests=13\n");
    expect(made.steps.map((s) => s.title)).toEqual(["Prepare", "Download", "Start", "Check", "Use it", "Stop or remove"]);
    expect(made.actions).toEqual([]);
    expect(readRecord(made.files["bring-me-model.json"]!)).toMatchObject({ model: model.id, revision: model.revision, engine: "sglang", gpuNames: ["NVIDIA L40S"], servedName: "qwen2-5-7b-instruct" });
    expect(() => readRecord("name: other")).toThrow(/not created/);
    expect(() => readRecord(made.files["bring-me-model.json"]!.replace(model.revision, "$(x)"))).toThrow(/not valid/);
    expect(() => deploymentFiles(baseline, model, plan({ requests: 999 }), l40s())).toThrow(/No files/);
  });

  it("keeps an API key in .env only, for the server and its benchmark tool", () => {
    const apiKey = newApiKey();
    expect(apiKey).toMatch(/^bmm-[0-9a-f]{48}$/);
    for (const engine of ["sglang", "vllm"] as const) {
      const text = file(`model-compose-standards/${engine === "vllm" ? "compose.vllm.yaml" : "compose.yaml"}`);
      const { files } = deploymentFiles(text, model, plan({ engine }), l40s(), { apiKey });
      expect(files[".env"]).toContain(`API_KEY=${apiKey}\n`);
      expect(files["compose.yaml"]! + files["commands.txt"]).not.toContain(apiKey);
      expect(files["compose.yaml"]).toContain(engine === "vllm" ? "VLLM_API_KEY:" : "--api-key=${API_KEY:?");
      expect(deploymentFiles(text, model, plan({ engine }), l40s()).files["compose.yaml"]).not.toContain("API_KEY");
    }
    expect(() => deploymentFiles(baseline, model, plan(), l40s(), { apiKey: "short" })).toThrow(/API key/);
    expect(() => deploymentFiles(baseline, model, plan(), l40s(), { apiKey: "has $(command)" })).toThrow(/API key/);
  });
});

describe("explainSteps", () => {
  it("tells the working in plain sentences with the plan's own figures", () => {
    const text = explainSteps(plan({ ...chat, users: 20 })).map((s) => s.text).join(" ");
    expect(text).toMatch(/48 GiB of memory.*leaves \d+ GiB.*246 MB.*plan for 24 at once.*20 people/);
  });
});

describe("quantized versions", () => {
  const hit = (id: string, downloads: number, ...tags: string[]) => ({ id, downloads, tags: ["safetensors", ...tags] });
  const hub = (async () => Response.json([
    hit("other/Qwen2.5-7B-Instruct-AWQ", 900, "4-bit", "awq"), hit("Qwen/Qwen2.5-7B-Instruct-AWQ", 100, "4-bit", "awq"),
    hit("x/Qwen2.5-7B-Instruct-GGUF", 999, "gguf"), hit("y/Qwen2.5-7B-Instruct-bnb-4bit", 999, "4-bit", "bitsandbytes"),
    hit("Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8", 50, "8-bit", "gptq"), hit("z/Another-7B-AWQ", 999, "4-bit", "awq"),
  ])) as unknown as typeof fetch;

  it("finds ready-made ones both engines load, the publisher's own first", async () => {
    expect((await findQuantized(model.id, 4, { fetch: hub })).map((h) => h.id)).toEqual(["Qwen/Qwen2.5-7B-Instruct-AWQ", "other/Qwen2.5-7B-Instruct-AWQ"]);
    expect((await findQuantized(model.id, 8, { fetch: hub })).map((h) => h.id)).toEqual(["Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8"]);
  });

  it("lists FP8 made by the engine, then one ready-made version of each method, and no changed models", async () => {
    const all = await quantizations(model, { fetch: hub });
    expect(all).toEqual([
      { value: "fp8", method: "FP8", bits: 8, id: null },
      { value: "gptq-int8", method: "GPTQ", bits: 8, id: "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8" },
      { value: "awq", method: "AWQ", bits: 4, id: "Qwen/Qwen2.5-7B-Instruct-AWQ" },
    ]);
    const others = (async () => Response.json([
      hit("a/Qwen2.5-7B-Instruct-abliterated-FP8", 999, "fp8"), hit("b/Qwen2.5-7B-Instruct-FP8-dynamic", 5, "fp8", "compressed-tensors"),
      hit("b/Qwen2.5-7B-Instruct-quantized.w4a16", 5, "4-bit", "gptq", "compressed-tensors"),
    ])) as unknown as typeof fetch;
    expect((await quantizations(model, { fetch: others })).map((q) => [q.value, q.id])).toEqual([["fp8", null], ["fp8", "b/Qwen2.5-7B-Instruct-FP8-dynamic"], ["int4", "b/Qwen2.5-7B-Instruct-quantized.w4a16"]]);
    // One that is quantized already, and one that no engine can quantize.
    expect(await quantizations({ ...model, config: { ...model.config, quantization_config: { bits: 4 } } }, { fetch: hub })).toEqual([]);
    const none = (async () => Response.json([])) as unknown as typeof fetch;
    expect(await quantizations({ ...model, config: { ...model.config, architectures: ["XLMRobertaModel"] } }, { fetch: none })).toEqual([]);
  });

  it("reads how a model is stored", () => {
    expect(weightBits({})).toBe(16);
    expect(weightBits({ quantization_config: { quant_method: "awq", bits: 4 } })).toBe(4);
    expect(weightBits({ quantization_config: { quant_method: "compressed-tensors", config_groups: { group_0: { weights: { num_bits: 8 } } } } })).toBe(8);
    expect(weightBits({ quantization_config: { quant_method: "odd" } })).toBeNull();
  });
});
