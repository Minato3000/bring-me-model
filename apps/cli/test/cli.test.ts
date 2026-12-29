import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, describe, expect, it } from "vitest";
import { readRecord } from "@bring-me-model/core";
import { run } from "../src/cli.js";

// Scratch files stay inside the repository's git-ignored workspace.
const base = fileURLToPath(new URL("../../../workspace/", import.meta.url));
mkdirSync(base, { recursive: true });
const dir = mkdtempSync(join(base, "cli-test-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const specs = join(dir, "specs.json");
writeFileSync(
  specs,
  JSON.stringify({
    schemaVersion: 1,
    os: "Linux",
    gpus: [{ index: 0, name: "NVIDIA L40S", memoryTotalMiB: 49140, memoryFreeMiB: 48632, driverVersion: "550.1" }],
    diskFreeMiB: 400000,
    dockerVersion: "29",
    composeVersion: "5",
    nvidiaContainerToolkit: true,
  }),
);

const info = {
  sha: "a09a35458c702b33eeacc393d103063234e8bc28",
  gated: false,
  safetensors: { parameters: { BF16: 7615616512 }, totalFileSize: 15231299640 },
  siblings: [{ rfilename: "config.json" }, { rfilename: "model-00001-of-00004.safetensors" }],
};
const config = {
  architectures: ["Qwen2ForCausalLM"],
  num_hidden_layers: 28,
  num_attention_heads: 28,
  num_key_value_heads: 4,
  hidden_size: 3584, vocab_size: 152064,
  max_position_embeddings: 32768,
};

async function cli(args: string[], env: Record<string, string> = {}) {
  const out: string[] = [];
  const err: string[] = [];
  const headers: unknown[] = [];
  const fake = (async (url: string, init?: RequestInit) => {
    headers.push(init?.headers);
    return Response.json(url.includes("/api/models/") ? info : config);
  }) as typeof fetch;
  const code = await run(args, { out: (l) => out.push(l), err: (l) => err.push(l), env, fetch: fake });
  return { code, out: out.join("\n"), err: err.join("\n"), headers };
}
const model = "Qwen/Qwen2.5-7B-Instruct";

describe("presets and parallel modes", () => {
  it("plans from a GPU preset without a report and says so", async () => {
    const result = await cli(["plan", model, "--gpu", "L40S", "--gpu-count", "4", "--parallel", "data"]);
    expect(result.code).toBe(0);
    expect(result.out).toMatch(/4 GPU\(s\) \(4 copies on 1 each\) \[0, 1, 2, 3\]/);
    expect(result.out).toMatch(/Assumes 4 empty NVIDIA L40S/);
  });

  it("refuses a preset together with a report, a count alone, and an impossible mode", async () => {
    expect((await cli(["plan", model, "--gpu", "L40S", "--specs", specs])).err).toMatch(/not both/);
    expect((await cli(["plan", model, "--specs", specs, "--gpu-count", "2"])).err).toMatch(/needs --gpu/);
    expect((await cli(["plan", model, "--specs", specs, "--parallel", "data"])).err).toMatch(/at least 2/);
  });
});

describe("together", () => {
  it("writes one folder for several models, each with its own key and port", async () => {
    const out = join(dir, "both");
    const result = await cli(["together", `${model},requests=3`, `${model},requests=3,engine=vllm`, "--gpu", "L40S", "--out", out]);
    expect(result.err).toMatch(/Wrote compose\.yaml/);
    expect(result.code).toBe(0);
    expect(result.out).toMatch(/^Yes\. These models can run together/);
    const env = readFileSync(join(out, ".env"), "utf8");
    const keys = [...env.matchAll(/API_KEY_\d=(bmm-\w+)/g)].map((m) => m[1]);
    expect(new Set(keys).size).toBe(2);
    expect(statSync(join(out, ".env")).mode & 0o777).toBe(0o600);
    expect(readFileSync(join(out, "compose.yaml"), "utf8")).toMatch(/11502:8000[^]*11503:8000/);
  });

  it("refuses what cannot run together, and needs it cannot read", async () => {
    const out = join(dir, "none");
    expect((await cli(["together", `${model},requests=300`, model, "--gpu", "L40S", "--out", out])).code).toBe(2);
    expect(existsSync(out)).toBe(false);
    expect((await cli(["together", model, "--gpu", "L40S"])).err).toMatch(/at least two/);
    expect((await cli(["together", `${model},speed=3`, model, "--gpu", "L40S"])).err).toMatch(/not understood/);
  });
});

describe("weights", () => {
  it("changes only the weights of the model that was named, and never uses another", async () => {
    const ready = "Qwen/Qwen2.5-7B-Instruct-AWQ";
    const asked: string[] = [];
    const fake = (async (url: string) => asked.push(url) && Response.json(url.includes("filter=") ? [{ id: ready, downloads: 9, tags: ["safetensors", "4-bit", "awq"] }, { id: `${model}-FP8`, downloads: 9, tags: ["safetensors", "fp8"] }] : url.includes("/api/models/") ? info : config)) as typeof fetch;
    const ask = async (args: string[]) => {
      const lines: string[] = [];
      const io = { out: (l: string) => lines.push(l), err: (l: string) => lines.push(l), env: {}, fetch: fake };
      return { code: await run([...args, "--gpu", "L40S"], io), text: lines.join("\n") };
    };
    const eight = await ask(["generate", model, "--weights", "8", "--out", join(dir, "eight")]);
    expect(eight.code).toBe(0);
    expect(readFileSync(join(dir, "eight/compose.yaml"), "utf8")).not.toContain("-FP8");
    expect(readFileSync(join(dir, "eight/compose.yaml"), "utf8")).toContain("--quantization=fp8");
    const made = await ask(["generate", model, "--weights", "fp8", "--out", join(dir, "made")]);
    expect(readFileSync(join(dir, "made/compose.yaml"), "utf8")).toContain("--quantization=fp8");
    expect((await ask(["plan", model, "--weights", "awq"])).text).toMatch(/cannot make awq weights[^]*name it: Qwen\/Qwen2.5-7B-Instruct-AWQ/);
    expect(asked.some((url) => url.includes(`${ready}/`) || url.endsWith(ready))).toBe(false);
    expect((await ask(["plan", model, "--weights", "5"])).text).toMatch(/must be 16, 8 or 4/);
    expect((await ask(["plan", model, "--weights", "4"])).text).toMatch(/Yes\.[^]*4-bit figures are a calculation/);
    expect(await ask(["generate", model, "--weights", "4", "--out", join(dir, "four")])).toMatchObject({ code: 2 });
    expect(existsSync(join(dir, "four"))).toBe(false);
  });
});

describe("plan", () => {
  it("reports the fit and the requirement", async () => {
    const result = await cli(["plan", model, "--specs", specs, "--requests", "12"]);
    expect(result.code).toBe(0);
    expect(result.out).toMatch(/^Yes\. One L40S can handle 12 requests at once/);
    expect(result.out).toMatch(/Requests at once    24          106/);
    expect(result.out).toMatch(/filled the context, 14 would fit/);
  });

  it("accepts sizes such as 8k and exits 2 when the requirement is not met", async () => {
    expect((await cli(["plan", model, "--specs", specs, "--context", "8k"])).out).toMatch(/context 8192/);
    const result = await cli(["plan", model, "--specs", specs, "--requests", "200"]);
    expect(result.code).toBe(2);
    expect(result.out).toMatch(/What you can do:\n  - Plan for \d+ at once  \(--requests \d+\)/);
  });

  it("says whether the figures are measured or estimated", async () => {
    const args = ["plan", model, "--specs", specs, "--context", "16k", "--workload", "chat", "--min-speed", "20"];
    expect((await cli(args)).out).toMatch(/Expected is estimated/);
    const measured = await cli([...args, "--measured-speed", "25", "--measured-requests", "32"]);
    expect(measured.out).toMatch(/Requests at once    32 [^]*Expected is measured/);
    expect((await cli([...args, "--measured-speed", "25"])).err).toMatch(/given together/);
  });

  it("shows formulas and sources only when asked", async () => {
    const args = ["plan", model, "--specs", specs, "--workload", "chat"];
    const short = (await cli(args)).out;
    expect(short).not.toMatch(/KV capacity|How these figures/);
    const long = (await cli([...args, "--explain"])).out;
    expect(long).toMatch(/The room: [^]*The formulas:[^]*2 \* layers \* kvHeads \* headDim \* bytesPerValue/);
    expect(long).toMatch(/config\.json of Qwen/);
    expect(long.startsWith(short)).toBe(true);
  });

  it("sends the token from HF_TOKEN only", async () => {
    const result = await cli(["plan", model, "--specs", specs], { HF_TOKEN: "secret" });
    expect(result.headers[0]).toEqual({ Authorization: "Bearer secret" });
    expect(result.out).not.toContain("secret");
  });
});

describe("generate", () => {
  it("writes the three files and will not overwrite them", async () => {
    const folder = join(dir, "out");
    const args = ["generate", model, "--specs", specs, "--out", folder, "--requests", "12"];
    expect((await cli(args)).code).toBe(0);
    expect(readFileSync(join(folder, "compose.yaml"), "utf8")).toContain("--max-running-requests=13\n");
    expect(existsSync(join(folder, "compose.yaml")) && existsSync(join(folder, "commands.txt"))).toBe(true);
    const again = await cli(args);
    expect(again.code).toBe(1);
    expect(again.err).toMatch(/already exist/);
    expect((await cli([...args, "--force"])).code).toBe(0);
  });

  it("uses the vLLM baseline when asked", async () => {
    const folder = join(dir, "vllm");
    await cli(["generate", model, "--specs", specs, "--engine", "vllm", "--fp8-kv", "--out", folder]);
    const compose = readFileSync(join(folder, "compose.yaml"), "utf8");
    expect(compose).toContain("vllm/vllm-openai");
    expect(compose).toContain("--kv-cache-dtype=fp8_e4m3");
  });

  it("protects the server with a key unless told not to", async () => {
    const make = (name: string, mode: string[], env = {}) => cli(["generate", model, "--specs", specs, "--out", join(dir, name), ...mode], env);
    const env = (name: string) => readFileSync(join(dir, name, ".env"), "utf8");
    const made = await make("key-new", []);
    const key = /API_KEY=(bmm-\w+)/.exec(env("key-new"))![1]!;
    expect(made.out).not.toContain(key);
    expect(statSync(join(dir, "key-new/.env")).mode & 0o077).toBe(0);
    await make("key-own", ["--api-key", "env"], { BMM_API_KEY: "my-own-key" });
    expect(env("key-own")).toContain("API_KEY=my-own-key\n");
    expect((await make("key-none", ["--api-key", "none"])).out).toMatch(/No API key/);
    expect(env("key-none")).not.toContain("API_KEY");
    expect((await make("key-bad", ["--api-key", "secret"])).err).toMatch(/not on the command line/);
  });

  it("writes nothing when the requirement is not met", async () => {
    const folder = join(dir, "none");
    const result = await cli(["generate", model, "--specs", specs, "--requests", "200", "--out", folder]);
    expect(result.code).toBe(2);
    expect(existsSync(folder)).toBe(false);
  });
});

describe("deployment commands", () => {
  it("records what it generated, and asks before acting on it", async () => {
    const folder = join(dir, "act");
    await cli(["generate", model, "--specs", specs, "--out", folder]);
    const record = readRecord(readFileSync(join(folder, "bring-me-model.json"), "utf8"));
    expect(record).toMatchObject({ model, gpuNames: ["NVIDIA L40S"] });
    expect(existsSync(join(folder, "bmm.json"))).toBe(false);

    const ran: string[] = [];
    const asked: string[] = [];
    const system = {
      capture: async (_program: string, args: string[]) =>
        args.includes("config")
          ? JSON.stringify({ name: record.project, services: { inference: { volumes: [{ target: "/models", source: folder }] } } })
          : "[]",
      stream: async (program: string) => void ran.push(program),
      portFree: async () => true,
    };
    const err: string[] = [];
    const io = { out: () => {}, err: (l: string) => err.push(l), env: {}, system };
    const no = { ...io, confirm: async (m: string) => (asked.push(m), false) };
    expect(await run(["download", folder], no)).toBe(1);
    expect(asked[0]).toContain(`hf download ${model}`);
    expect(ran).toEqual([]);
    expect(await run(["download", folder], { ...io, confirm: async () => true })).toBe(0);
    expect(ran).toEqual(["hf"]);
    expect(await run(["down", join(dir, "nowhere")], io)).toBe(1);
    expect(err.join()).toMatch(/nowhere does not exist[^]*What to do: Check the path[^]*Code: FILE-MISSING/);
  });

  it("sums a prompt design", async () => {
    const result = await cli(["prompt-size", "rag", "--system", "500", "--chunks", "5", "--chunk-size", "400", "--history", "0", "--question", "100"]);
    expect(result.out).toMatch(/^2600 input tokens/);
    expect((await cli(["prompt-size", "chat"])).err).toMatch(/needs --system/);
  });
});

describe("benchmarks", () => {
  const sizes = ["--input-letters", "16000", "--output", "500"];

  it("prints a benchmark command, and stores a result", async () => {
    const folder = join(dir, "bench");
    await cli(["generate", model, "--specs", specs, "--workload", "chat", "--requests", "12", "--out", folder]);

    const { project } = readRecord(readFileSync(join(folder, "bring-me-model.json"), "utf8"));
    const service = { image: "lmsysorg/sglang:v0.5.16-cu129", command: ["--context-length=32768", "--max-running-requests=13"] };
    const out: string[] = [];
    const err: string[] = [];
    const system = {
      capture: async () => JSON.stringify({ name: project, services: { inference: service } }),
      stream: async () => { throw new Error("Nothing may run."); },
      portFree: async () => true,
    };
    const io = { out: (l: string) => out.push(l), err: (l: string) => err.push(l), env: {}, system };
    expect(await run(["benchmark", folder, "--command", ...sizes, "--requests", "20"], io)).toBe(0);
    expect(out.join("\n")).toMatch(/runs 12 at once[^]*for n in 1 10 20; do[^]*--random-input-len 4000/);

    const file = join(folder, "benchmark-4000-500.jsonl");
    writeFileSync(file, JSON.stringify({
      backend: "sglang", max_concurrency: 1, random_input_len: 4000, random_output_len: 500,
      output_lens: [11, 11], ttfts: [1, 0.5], itls: [Array(10).fill(0.04), Array(10).fill(0.04)], errors: ["", ""],
    }));
    const store = join(dir, "store");
    expect(await run(["benchmarks", "add", file, "--out", store], io)).toBe(1);
    expect(err.join()).toMatch(/deployment folder/);
    expect(await run(["benchmarks", "add", file, "--folder", folder, "--out", store], io)).toBe(0);
    expect(out.at(-2)).toMatch(/1 at once at 25\.0 tokens/);
    expect(await run(["benchmarks", "add", file, "--folder", folder, "--out", store], io)).toBe(1);
  });

  it("answers from a stored result only for the setup it measured", async () => {
    expect((await cli(["benchmarks", "list"])).out).toMatch(/vllm, 1 x NVIDIA L40S.*42 at once/);
    const ask = (...more: string[]) => cli(["plan", model, "--gpu", "L40S", "--workload", "chat", "--min-speed", "20", ...more]);
    expect((await ask("--requests", "24")).out).toMatch(/^Yes\.[^]*Expected is measured/);
    expect((await ask("--requests", "30")).out).toMatch(/^Tight\./);
    expect((await ask("--requests", "20", "--context", "16k")).out).toMatch(/^Yes\.[^]*Expected is estimated/);
  });
});

describe("finding models", () => {
  it("needs words to search for, and never says which model to use", async () => {
    expect((await cli(["search"])).err).toMatch(/search for/);
    expect((await cli(["suggest"])).err).toMatch(/no command "suggest"/);
  });
});

describe("asking from different sides", () => {
  const chat = ["--workload", "chat"];

  it("plans for users and answers first", async () => {
    const result = await cli(["plan", model, "--specs", specs, ...chat, "--context", "16k", "--users", "100", "--active-share", "20"]);
    expect(result.out).toMatch(/^Yes\. One L40S can handle 20 active users/);
    expect((await cli(["plan", model, "--specs", specs, "--active-share", "20"])).err).toMatch(/needs --users/);
  });

  it("ranks settings, and generates with the best", async () => {
    const result = await cli(["settings", model, "--gpu", "L40S", "--gpu-count", "2", ...chat, "--requests", "60"]);
    expect(result.out).toMatch(/1\. --engine vllm --tp \d --dp \d, 2 GPU\(s\): yes/);
    const folder = join(dir, "best");
    expect((await cli(["generate", model, "--specs", specs, ...chat, "--engine", "best", "--out", folder])).code).toBe(0);
    expect(readFileSync(join(folder, "compose.yaml"), "utf8")).toContain("vllm/vllm-openai");
  });

  it("sizes hardware for a need, including a GPU that is not listed", async () => {
    const own = ["--gpu", "Next GPU", "--gpu-memory", "192", "--gpu-bandwidth", "6000", "--gpus", "Next GPU,L40S"];
    const result = await cli(["size", model, ...chat, "--users", "500", ...own]);
    expect(result.code).toBe(0);
    expect(result.out).toMatch(/^Need: 500 active users\nFewest GPUs: .*Next GPU/);
    expect(result.out).toMatch(/Prices are not considered/);
    expect((await cli(["size", model])).err).toMatch(/--requests or --users/);
    expect((await cli(["size", model, ...chat, "--users", "5", "--specs", specs])).err).toMatch(/takes no --specs/);
  });

  it("compares GPUs and lists context lengths", async () => {
    const result = await cli(["compare", model, ...chat, "--gpus", "L40S,H200", "--json"]);
    expect(JSON.parse(result.out).options.map((o: { gpu: string }) => o.gpu)).toEqual(["NVIDIA H200", "NVIDIA L40S"]);
    expect((await cli(["contexts", model])).out).toMatch(/--context 32k .*\n.*--context 64k .*above this model's maximum/);
  });
});

describe("errors", () => {
  it.each([
    [["plan"], /exactly one model/],
    [["nope", model], /no command "nope"/],
    [["plan", model, "--engine", "tgi"], /sglang, vllm, llamacpp or best/],
    [["plan", model, "--specs", specs, "--requests", "many"], /needs a whole number above zero/],
    [["plan", model, "--bogus"], /Unknown option/],
  ])("%j", async (args, message) => {
    const result = await cli(args);
    expect(result.code).toBe(1);
    expect(result.err).toMatch(message);
  });
});
