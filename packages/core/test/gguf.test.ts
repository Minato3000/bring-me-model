import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  answer, benchmarkCommand, checkFit, planTogether, deploymentFiles, explainPlan, explainSteps, fetchModel, planCapacity, presetSpecs, rankSettings,
  readBenchmark, readRecord, withVersion, type GpuTable, type PlanOptions, type Presets,
} from "../src/index.js";

const root = new URL("../../../", import.meta.url);
const read = (path: string) => readFileSync(new URL(path, root), "utf8");
const table = JSON.parse(read("data/gpus.json")) as GpuTable;
const presets = JSON.parse(read("data/presets.json")) as Presets;
const baseline = read("model-compose-standards/compose.llamacpp.yaml");

type Value = string | number | boolean | number[] | boolean[];
/** The start of a GGUF file with these settings. */
function file(settings: Record<string, Value>): Uint8Array<ArrayBuffer> {
  const out: number[] = [];
  const u32 = (n: number) => out.push(n & 255, (n >>> 8) & 255, (n >>> 16) & 255, (n >>> 24) & 255);
  const u64 = (n: number) => { u32(n); u32(0); };
  const text = (s: string) => { const b = new TextEncoder().encode(s); u64(b.length); out.push(...b); };
  const typeOf = (v: Value) => (typeof v === "string" ? 8 : typeof v === "boolean" ? 7 : 4);
  const one = (v: Value) => (typeof v === "string" ? text(v) : typeof v === "boolean" ? out.push(Number(v)) : u32(v as number));
  out.push(...new TextEncoder().encode("GGUF"));
  u32(3); u64(1); u64(Object.keys(settings).length + 1);
  for (const [key, value] of Object.entries({ ...settings, "tokenizer.ggml.model": "gpt2" })) {
    text(key);
    if (Array.isArray(value)) { u32(9); u32(typeOf(value[0]!)); u64(value.length); value.forEach(one); }
    else { u32(typeOf(value)); one(value); }
  }
  return new Uint8Array(out);
}

const qwen3 = {
  "general.architecture": "qwen3", "qwen3.block_count": 36, "qwen3.context_length": 40960, "qwen3.embedding_length": 4096,
  "qwen3.attention.head_count": 32, "qwen3.attention.head_count_kv": 8, "qwen3.attention.key_length": 128, "qwen3.attention.value_length": 128,
};
const FILES: [string, number][] = [["Q-8B-Q4_K_M.gguf", 5027783488], ["Q-8B-Q8_0.gguf", 8709518624], ["BF16/Q-8B-BF16-00001-of-00002.gguf", 9e9], ["BF16/Q-8B-BF16-00002-of-00002.gguf", 7e9]];
const hub = (settings: Record<string, Value> = qwen3, files = FILES, asked: string[] = []) =>
  (async (url: string, init?: RequestInit) => {
    const siblings = files.map(([rfilename, size]) => ({ rfilename, size }));
    if (url.includes("/api/")) return Response.json({ sha: "a".repeat(40), siblings, tags: ["base_model:quantized:o/Q-8B"] });
    asked.push(`${url.split("/resolve/")[1]} ${new Headers(init?.headers).get("Range")}`);
    return new Response(file(settings), { status: 206 });
  }) as typeof fetch;
const one = presetSpecs(table, "L40S", 1);
const model = await fetchModel("o/Q-8B-GGUF", { fetch: hub() });
const plan = (options: PlanOptions = {}, m = model, specs = one) => planCapacity(m, specs, table, presets, options);

describe("GGUF models", () => {
  it("reads the usual version, or the one named, from the first bytes of its first part", async () => {
    expect(model.gguf).toMatchObject({ version: "Q4_K_M", bytes: 5027783488, original: "o/Q-8B", architecture: "qwen3", valuesPerToken: 36 * 8 * 256, bytesPerRequest: 0 });
    expect(model.gguf!.versions.map((v) => v.name)).toEqual(["Q4_K_M", "Q8_0", "BF16"]);
    const asked: string[] = [];
    const whole = await fetchModel("o/Q-8B-GGUF", { fetch: hub(qwen3, FILES, asked), version: "bf16" });
    expect(whole.gguf).toMatchObject({ bytes: 16e9, files: [FILES[2]![0], FILES[3]![0]] });
    expect(asked).toEqual([`${"a".repeat(40)}/${FILES[2]![0]} bytes=0-65535`]);
    expect(withVersion(model, whole.gguf!.versions[2]!)).toMatchObject({ fileBytes: 16e9, gguf: { version: "BF16" } });
    await expect(fetchModel("o/Q-8B-GGUF", { fetch: hub(), version: "Q2_K" })).rejects.toThrow(/no version Q2_K.*Q4_K_M, Q8_0, BF16/);
  });

  it("refuses files that are no text model, unsafe names, and a whole file sent for a piece", async () => {
    const only = (settings: Record<string, Value>, files = FILES) => fetchModel("o/x", { fetch: hub(settings, files) });
    await expect(only({ ...qwen3, "qwen3.pooling_type": 3 })).rejects.toThrow(/embedding models and rerankers/);
    await expect(only({ "general.architecture": "clip" })).rejects.toThrow(/does not say enough/);
    await expect(only(qwen3, [["a;b-Q4_K_M.gguf", 1]])).rejects.toThrow(/cannot be used safely/);
    await expect(only(qwen3, [["mmproj-F16.gguf", 1]])).rejects.toThrow(/only helper files/);
    const all = (async (url: string, init?: RequestInit) => { const r = await hub()(url, init); return url.includes("/api/") ? r : new Response(await r.arrayBuffer()); }) as typeof fetch;
    await expect(fetchModel("o/x", { fetch: all })).rejects.toThrow(/start of the model file could not be read/);
    expect(plan({}, await only({ ...Object.fromEntries(Object.entries(qwen3).map(([k, v]) => [k.replace("qwen3", "brand9"), v])), "general.architecture": "brand9" })).fit.errors.join()).toMatch(/not known to the llama\.cpp/);
  });

  it("agrees with the memory measured on an L40S, for which the allowance leaves room", () => {
    // 23,464 MiB in use with 16 requests of 8192 tokens, less 600 MiB of CUDA context.
    const { fit } = plan({ contextLength: 8192 });
    const used = fit.weightsMiBPerGpu + (16 * 8192 * fit.kvBytesPerTokenPerGpu) / 1024 ** 2;
    expect(used).toBeGreaterThan(23464 - 600 - 300);
    expect(used + fit.inputs.nonKvMiB).toBeGreaterThan(23464 - 600);
  });

  it("shares a GPU when it is given an amount of memory", () => {
    const given = (value: number, free = 48632) => plan({ contextLength: 8192, requests: 4, memory: { value, unit: "GB" } }, model, { ...one, gpus: one.gpus.map((g) => ({ ...g, memoryFreeMiB: free })) }).fit;
    // 4 requests: 4.8 GiB of weights, 4.5 GiB of context, and the allowance.
    expect(given(11)).toMatchObject({ fits: true, memoryMiB: 11264, guaranteedRequests: 4 });
    expect(given(5)).toMatchObject({ fits: false, blocked: "memory", errors: [expect.stringMatching(/5 GiB are too little/)] });
    expect(given(9, 8000)).toMatchObject({ fits: false, blocked: "busy" });
  });

  it("counts the whole context for every request, and picks one that just holds them", () => {
    const usual = plan({ requests: 4 });
    expect(usual.fit).toMatchObject({ engine: "llamacpp", contextLength: 8192, tpSize: 1, dpSize: 1, fits: true });
    expect(usual.typicalRequests!.value).toBe(usual.guaranteedRequests.value);
    expect(plan({ contextLength: 32768 }).guaranteedRequests.value).toBeLessThan(usual.guaranteedRequests.value / 3);
    expect(answer(usual)).toMatchObject({ verdict: "yes" });
    expect(explainPlan(usual, model)[0]!.inputs).toEqual({ valuesPerToken: 73728, bytesPerValue: 2 });
    expect(explainSteps(usual, model).length).toBeGreaterThan(2);
    expect(JSON.stringify(explainSteps(usual, model))).toMatch(/sets the whole 8192 token context aside/);
  });

  it("uses one GPU, and only llama.cpp", () => {
    const two = rankSettings(model, presetSpecs(table, "L40S", 2), table, presets, { useAllGpus: true });
    expect(two).toHaveLength(1);
    expect(two[0]!.plan.fit).toMatchObject({ gpuIds: [0] });
    expect(two[0]!.plan.fit.warnings.join()).toMatch(/the other 1 stay free/);
    expect(() => plan({ engine: "vllm" })).toThrow(/Only llama\.cpp/);
    expect(() => checkFit({ ...model, gguf: undefined }, one, { engine: "llamacpp" })).toThrow(/has no GGUF files/);
    expect(() => plan({ kvCacheDtype: "fp8" })).toThrow(/8-bit cache/);
    expect(() => plan({ parallel: "data" }, model, presetSpecs(table, "L40S", 2))).toThrow(/one GPU/);
    expect(() => planTogether([{ model }, { model }], one, table, presets)).toThrow(/beside others/);
  });

  it("does not count layers that keep a state or look back over a window as a cache for every token", async () => {
    const as = (name: string, more: Record<string, Value>) =>
      fetchModel("o/x", { fetch: hub({ ...Object.fromEntries(Object.entries(qwen3).map(([k, v]) => [k.replace("qwen3", name), v])), "general.architecture": name, ...more }) });
    const state = await as("qwen35", { "qwen35.full_attention_interval": 4, "qwen35.ssm.inner_size": 1024, "qwen35.ssm.state_size": 16, "qwen35.ssm.conv_kernel": 4 });
    expect(state.gguf).toMatchObject({ valuesPerToken: 9 * 8 * 256 });
    expect(state.gguf!.bytesPerRequest).toBeGreaterThan(0);
    const window = await as("gemma3", { "gemma3.attention.sliding_window": 1024, "gemma3.attention.sliding_window_pattern": Array.from({ length: 36 }, (_, i) => i % 6 !== 5) });
    expect(window.gguf).toMatchObject({ valuesPerToken: 6 * 8 * 256, bytesPerRequest: 30 * 8 * 256 * 2 * 1536 });
  });

  it("writes files for that version alone, with the shared context spelled out", () => {
    const made = deploymentFiles(baseline, model, plan({ requests: 4 }), one, { apiKey: "secret-key-1" });
    expect(made.files["compose.yaml"]).toMatch(/LLAMA_ARG_MODEL: \S*\/Q-8B-Q4_K_M\.gguf\n[^]*N_PARALLEL: "4"\n\s*LLAMA_ARG_CTX_SIZE: "32768"\n/);
    expect(made.files["compose.yaml"]).toMatch(/LLAMA_API_KEY: "\$\{API_KEY/);
    expect(made.files["compose.yaml"]).not.toMatch(/secret-key-1|^\s*- --\S+=/m);
    expect(made.files["commands.txt"]).toMatch(/hf download o\/Q-8B-GGUF Q-8B-Q4_K_M\.gguf --revision a{40}/);
    expect(made.files["commands.txt"]).not.toMatch(/BF16|secret-key-1/);
    const record = readRecord(made.files["bring-me-model.json"]!);
    expect(record).toMatchObject({ engine: "llamacpp", quantization: "Q4_K_M", files: ["Q-8B-Q4_K_M.gguf"] });
    expect(() => readRecord(made.files["bring-me-model.json"]!.replace("Q-8B-Q4_K_M.gguf", "../x.gguf"))).toThrow(/not valid/);
    expect(() => deploymentFiles(baseline, model, plan({ requests: 4 }), one, { maxRunningRequests: 500 })).toThrow(/needs the memory for all 500/);
  });

  it("reads what its benchmark command prints", () => {
    expect(benchmarkCommand({ engine: "llamacpp", model: model.id, servedName: "q", inputTokens: 200, outputTokens: 20, requests: 4 })).toMatch(/for n in 1 2 4; do/);
    const line = (at_once: number, round: number, seconds: number, reply: object | null = { timings: { predicted_n: 20, predicted_ms: 200 } }) =>
      JSON.stringify({ backend: "llamacpp", model_id: model.id, input: 200, output: 20, at_once, round, reply, seconds });
    const setup = {
      model: model.id, revision: model.revision, engine: "llamacpp" as const, image: "x", kvCacheDtype: "bfloat16" as const, quantization: "Q4_K_M",
      contextLength: 8192, gpuNames: ["NVIDIA L40S"], tpSize: 1, dpSize: 1,
    };
    const lines = [line(1, 1, 9), line(1, 2, 0.5), line(1, 3, 0.5), line(2, 1, 9), line(2, 1, 9), line(2, 2, 1.2), line(2, 2, 1.2, null)];
    const result = readBenchmark(lines.join("\n"), setup);
    expect(result).toMatchObject({ engine: "llamacpp", inputTokens: 200, outputTokens: 20, quantization: "Q4_K_M" });
    expect(result.steps[0]).toMatchObject({ concurrency: 1, completed: 2, failed: 0 });
    expect(result.steps[0]!.firstTokenP99Seconds).toBeCloseTo(0.3);
    expect(result.steps[1]).toMatchObject({ concurrency: 2, completed: 1, failed: 1 });
  });
});
