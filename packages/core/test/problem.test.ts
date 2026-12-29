import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  answer, fetchModel, fixes, hideSecrets, parseSpecs, planCapacity, presetSpecs, Problem, problemOf, rankSettings, searchModels,
  type GpuTable, type MachineSpecs, type ModelInfo, type PlanOptions, type Presets,
} from "../src/index.js";

const root = new URL("../../../data/", import.meta.url);
const table = JSON.parse(readFileSync(new URL("gpus.json", root), "utf8")) as GpuTable;
const presets = JSON.parse(readFileSync(new URL("presets.json", root), "utf8")) as Presets;

describe("what Hugging Face can do wrong", () => {
  const cases: [string, () => Promise<Response>, RegExp][] = [
    ["HF-OFFLINE", async () => { throw new TypeError("fetch failed"); }, /cannot be reached.*Check the internet connection/],
    ["HF-SLOW", async () => { throw new DOMException("timed out", "TimeoutError"); }, /did not answer in time.*try again/],
    ["HF-BUSY", async () => new Response("", { status: 429 }), /asks you to wait.*few minutes/],
    ["HF-DOWN", async () => new Response("", { status: 503 }), /has a problem right now.*503/],
    ["HF-REPLY", async () => new Response("<html>"), /could not be read.*Try again/],
  ];
  for (const [code, send, words] of cases) {
    it(`says ${code} in plain words, for a model and for a search`, async () => {
      for (const ask of [fetchModel("a/b", { fetch: send as typeof fetch, token: "hf_secretsecret" }), searchModels("b", { fetch: send as typeof fetch })]) {
        const problem = await ask.catch((e) => e);
        expect(problem).toBeInstanceOf(Problem);
        expect(problem).toMatchObject({ code, message: expect.stringMatching(words) });
        expect(problem.message).not.toMatch(/fetch failed|Unexpected token|HTTP/);
        expect(problem.details).toMatch(/huggingface\.co/);
        expect(problem.details).not.toContain("hf_secret");
      }
    });
  }

  it("tells a locked model from one that does not exist, with the next step", async () => {
    const page = { sha: "a".repeat(40), gated: "manual", siblings: [{ rfilename: "config.json" }], safetensors: { parameters: { BF16: 1 } } };
    const send = (async (url: string) => (url.includes("/api/models/a/b") ? Response.json(page) : new Response("", { status: 401 }))) as typeof fetch;
    await expect(fetchModel("a/b", { fetch: send })).rejects.toMatchObject({ code: "MODEL-LOCKED", reason: "gated", next: expect.stringMatching(/Accept them at huggingface\.co\/a\/b/) });
    await expect(fetchModel("a/b", { fetch: send, token: "x" })).rejects.toMatchObject({ why: expect.stringMatching(/did not accept your key/) });
    await expect(fetchModel("a/c", { fetch: send })).rejects.toMatchObject({ code: "MODEL-NOT-FOUND", next: expect.stringMatching(/spelling/) });
    await expect(fetchModel("qwen", { fetch: send })).rejects.toMatchObject({ code: "MODEL-NAME" });
  });
});

describe("problemOf", () => {
  it("keeps messages written for people, and hides faults of the application behind one", () => {
    expect(problemOf(new Error("The file mixes sizes. Keep one."))).toMatchObject({ code: "INPUT", title: "The file mixes sizes.", why: "Keep one." });
    expect(problemOf(new Error("Needs vLLM v0.32.0 or newer."))).toMatchObject({ title: "Needs vLLM v0.32.0 or newer.", why: "" });
    for (const fault of [new TypeError("x is undefined"), new RangeError("y"), "text", null]) {
      const problem = problemOf(fault);
      expect(problem).toMatchObject({ code: "UNEXPECTED", next: expect.stringMatching(/Try again/) });
      expect(problem.message).not.toMatch(/undefined/);
    }
    expect(problemOf(new TypeError("x is undefined")).details).toMatch(/x is undefined/);
    expect(problemOf(Object.assign(new Error("ENOENT: no such file, open '/a'"), { code: "ENOENT", path: "/a" }))).toMatchObject({ code: "FILE-MISSING", title: "/a does not exist." });
  });
});

describe("hideSecrets", () => {
  it("takes out the keys given and whatever looks like one, and nothing else", () => {
    const text = hideSecrets("Bearer abc.def-1 HF_TOKEN=hf_AbCdEf123456 api_key='sk-0123456789' said mykey-99", "mykey-99");
    expect(text).toBe("Bearer (hidden) HF_TOKEN=(hidden) api_key='(hidden)' said (hidden)");
    const plain = "max_total_tokens=32768 tokens: 500 Authorization: Bearer $API_KEY api_key=None token usage 0.1";
    expect(hideSecrets(plain, "", null, undefined)).toBe(plain);
  });
});

const model = (gb: number, more: Partial<ModelInfo> = {}): ModelInfo => ({
  id: "o/m", revision: "a".repeat(40), gated: false, parameters: { BF16: (gb * 1e9) / 2 }, fileBytes: gb * 1e9, files: ["config.json"], task: null, quantizedFrom: null,
  config: { architectures: ["Qwen2ForCausalLM"], num_hidden_layers: 80, num_attention_heads: 64, num_key_value_heads: 8, hidden_size: 8192, max_position_embeddings: 131072, torch_dtype: "bfloat16" },
  ...more,
});

describe("answers that are not a yes", () => {
  const ask = (m: ModelInfo, options: PlanOptions = {}, specs: MachineSpecs = presetSpecs(table, "L40S", 1)) => {
    const plan = planCapacity(m, specs, table, presets, options);
    return { said: answer(plan), list: fixes(m, specs, table, presets, options, plan) };
  };

  it("says a model is too big in GiB, and offers what was checked to work", () => {
    const { said, list } = ask(model(145), { requests: 4 });
    expect(said).toMatchObject({ verdict: "no", title: "This model is too big for one L40S.", because: "The model alone takes about 136 GiB, and the card has 48 GiB." });
    expect(list.at(-1)).toEqual({ text: "Choose a smaller model", change: { model: true } });
    expect(list.length).toBeGreaterThan(1);
    for (const { change } of list) {
      if (!change || !("gpu" in change)) continue;
      expect(rankSettings(model(145), presetSpecs(table, change.gpu, change.count), table, presets, { requests: 4 })[0]!.answer.verdict).toBe("yes");
    }
  });

  it("offers the load that works when too much is asked", () => {
    const { said, list } = ask(model(15), { requests: 5000 });
    expect(said.title).toBe("5000 requests at once are too many for one L40S.");
    expect(list[0]!.text).toMatch(/^Plan for \d+ at once$/);
    expect(ask(model(15), { requests: (list[0]!.change as { requests: number }).requests }).said.verdict).toBe("yes");
    const users = ask(model(15), { users: 90000, activeShare: 0.5 });
    const fix = users.list[0]!.change as { users: number };
    expect(ask(model(15), { users: fix.users, activeShare: 0.5 }).said.verdict).toBe("yes");
  });

  it("gives the speed when that is the reason, and advice that is about speed", () => {
    const { said, list } = ask(model(36), { minTokensPerSecond: 40, contextLength: 4096, inputTokens: 1000, outputTokens: 200 });
    expect(said).toMatchObject({ title: "This model is too slow on one L40S.", because: expect.stringMatching(/reaches about \d+ tokens a second, and you need at least 40/) });
    expect(list.map((f) => f.text).join()).not.toMatch(/Limit each request/);
  });

  it("knows a GPU that others use from one that is too small, and a full disk", () => {
    const busy = (free: number, disk = 900000) => parseSpecs(JSON.stringify({
      schemaVersion: 1, os: "Linux", diskFreeMiB: disk, gpus: [{ index: 0, name: "NVIDIA L40S", memoryTotalMiB: 49140, memoryFreeMiB: free }],
    }));
    const used = ask(model(15), {}, busy(5000));
    expect(used.said).toMatchObject({ title: "Too little GPU memory is free for this model.", because: expect.stringMatching(/of which 4\.9 GiB are free/) });
    expect(used.list[0]!.text).toMatch(/Free the GPU/);
    const full = ask(model(15), {}, busy(48000, 2000));
    expect(full.said.title).toMatch(/not enough disk space/);
    expect(full.list[0]!.text).toMatch(/Free some disk space/);
    const none = ask(model(15), {}, parseSpecs('{"schemaVersion":1,"gpus":[]}'));
    expect(none.said.title).toMatch(/No NVIDIA GPU/);
  });

  it("names the other engine when only that one runs the model, and nothing about memory", () => {
    const { said, list } = ask(model(15), { kvCacheDtype: "fp8" });
    expect(said.title).toBe("SGLang cannot run this model.");
    expect(list[0]).toMatchObject({ text: "Use vLLM", change: { engine: "vllm" } });
    const unknown = ask(model(15, { config: { ...model(1).config, architectures: ["Brand9ForCausalLM"] } }));
    expect(unknown.list).toEqual([{ text: "Choose another model", change: { model: true } }]);
  });

  it("never speaks in MiB, half sentences or code", () => {
    for (const size of [5, 15, 30, 44, 60, 145, 600]) for (const requests of [1, 12, 60, 500]) for (const engine of ["sglang", "vllm"] as const) {
      const { said, list } = ask(model(size), { requests, engine });
      for (const text of [said.title, said.because, said.headline, ...list.map((f) => `${f.text}.`)]) {
        expect(text).toMatch(/^[A-Z0-9].*[.]$/);
        expect(text).not.toMatch(/MiB|undefined|NaN|null|GPU\(s\)|^Or /);
      }
      expect(said.verdict === "yes" ? list.length : list.length || 1).toBe(said.verdict === "yes" ? 0 : list.length || 1);
    }
  });
});
