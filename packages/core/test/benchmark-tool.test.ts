import { describe, expect, it } from "vitest";
import { benchmarkCommand, benchmarkLevels, benchmarkName, lettersToTokens, readBenchmark, type BenchmarkSetup } from "../src/index.js";

const setup: BenchmarkSetup = {
  model: "Qwen/Qwen2.5-7B-Instruct",
  revision: "a09a35458c702b33eeacc393d103063234e8bc28",
  engine: "sglang",
  image: "lmsysorg/sglang:v0.5.16-cu129",
  kvCacheDtype: "bfloat16",
  contextLength: 32768,
  gpuNames: ["NVIDIA L40S"],
  tpSize: 1,
  dpSize: 1,
};
const options = { engine: "sglang" as const, model: setup.model, servedName: "qwen", inputTokens: 4000, outputTokens: 500, requests: 12 };

/** A line as the tools write it: slow first requests, then steady ones at 1/gap tokens/s. */
const line = (n: number, extra: object, gap = 0.04) => {
  const all = Array.from({ length: n * 4 }, (_, i) => i);
  return JSON.stringify({
    max_concurrency: n,
    output_lens: all.map(() => 11),
    ttfts: all.map((i) => (i < n ? 9 : 0.5)),
    itls: all.map((i) => Array(10).fill(i < n ? 1 : gap)),
    errors: all.map(() => ""),
    ...extra,
  });
};
const sglang = { backend: "sglang", random_input_len: 4000, random_output_len: 500, server_info: { model_path: `/models/${setup.model}` } };
const vllm = { backend: "openai", bmm_input: "4000", bmm_output: "500", model_id: `/models/${setup.model}` };

describe("benchmark command", () => {
  it("tests one request, half the load and the load, with random prompts of the size asked", () => {
    expect(benchmarkLevels(12)).toEqual([1, 6, 12]);
    expect(benchmarkLevels(1)).toEqual([1]);
    const text = benchmarkCommand(options);
    expect(text).toContain("for n in 1 6 12; do");
    expect(text).toContain("sglang.bench_serving");
    expect(text).toContain("--random-input-len 4000 --random-output-len 500");
    expect(text).toContain("./benchmark-4000-500.jsonl");
    expect(benchmarkCommand({ ...options, engine: "vllm" })).toContain("--served-model-name qwen");
    expect(() => benchmarkCommand({ ...options, requests: 1.5 })).toThrow(/whole number/);
    expect(lettersToTokens(16001)).toBe(4001);
  });
});

describe("reading results", () => {
  it("reads both tools' files, leaving out the requests that start together", () => {
    // SGLang writes a bare Infinity, which is not JSON.
    const text = [line(1, sglang), line(3, sglang, 0.05)].join("\n").replace(/"backend"/g, '"request_rate": Infinity, "backend"');
    const result = readBenchmark(text, setup);
    expect(result).toMatchObject({ ...setup, inputTokens: 4000, outputTokens: 500 });
    expect(result.steps.map((s) => [s.concurrency, s.completed, s.failed, s.firstTokenP99Seconds])).toEqual([[1, 3, 0, 0.5], [3, 9, 0, 0.5]]);
    expect(result.steps[0]!.tokensPerSecondMean).toBeCloseTo(25);
    expect(result.steps[1]!.tokensPerSecondMean).toBeCloseTo(20);
    expect(readBenchmark(line(2, vllm), { ...setup, engine: "vllm" }).steps[0]!.completed).toBe(6);
    expect(readBenchmark(JSON.stringify(result), null)).toEqual(result);
    expect(benchmarkName(result)).toBe("benchmark-qwen-qwen2.5-7b-instruct-1x-l40s-sglang-32768-4000-500.json");
  });

  it("counts every failure", () => {
    const errors = ["refused", "", "", "", "", "", "", "late"];
    expect(readBenchmark(line(2, { ...sglang, errors }), setup).steps[0]).toMatchObject({ completed: 5, failed: 2 });
  });

  it.each([
    ["junk", /not a benchmark result/],
    ["[1]", /lacks the details|not a benchmark/],
    ['{"max_concurrency": 2}', /lacks the details/],
    [line(2, vllm), /from vllm, not sglang/],
    [line(2, { ...sglang, server_info: { model_path: "/models/other/model" } }), /is for .*other/],
    [`${line(1, sglang)}\n${line(2, { ...sglang, random_input_len: 9 })}`, /mixes request sizes/],
  ])("refuses %.20s", (text, message) => {
    expect(() => readBenchmark(text, setup)).toThrow(message);
  });

  it("needs to be told the setup of a tool's file", () => {
    expect(() => readBenchmark(line(1, sglang), null)).toThrow(/deployment folder/);
  });
});
