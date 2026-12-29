import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { answer, Problem, problemOf, readRecord, type ModelInfo } from "@bring-me-model/core";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { App } from "../src/App.js";
import { Answer, Calculation, figuresOf, Versions } from "../src/Answer.js";
import {
  applyFix, boxOf, fixesFor, memoryFor, chooseModel, modelName, numberText, pickUseCase, useCaseOf, compareGpus, CUSTOM_GPU, gpus, loadResult, makeFiles, makePlan, memoryParts, pickContext, settingsFor, shortGpu, sizeHardware, startForm, stored, versionsFor,
  type Form,
} from "../src/logic.js";
import { zip } from "../src/host.js";
import { Files, FileSettings, Run } from "../src/Files.js";
import { NoAnswer, wordFor } from "../src/Trouble.js";
import { weightsNote } from "../src/Question.js";
import { encodePlan, planLink, readPlan } from "../src/share.js";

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
const report = JSON.stringify({
  schemaVersion: 1,
  gpus: [{ index: 0, name: "NVIDIA L40S", memoryTotalMiB: 49140, memoryFreeMiB: 48632 }],
});

const form = (patch: Partial<Form> = {}): Form => ({ ...startForm, ...patch });

describe("GPUs and servers needed", () => {
  it("counts them for people and for requests, fewest GPUs first, and changes nothing in the question", () => {
    const asked = form({ requests: "4" });
    const need = { needBy: "users" as const, users: "2000", activeShare: "20", requests: "" };
    const { options } = sizeHardware(model, asked, need);
    const totals = options.map((o) => o.servers!.expected * o.gpusPerServer);
    expect(totals.length).toBeGreaterThan(3);
    expect(totals).toEqual([...totals].sort((a, b) => a - b));
    expect(totals[0]).toBeGreaterThan(1);
    const less = sizeHardware(model, asked, { ...need, needBy: "requests", requests: "10" }).options[0]!;
    expect(less.servers!.expected * less.gpusPerServer).toBeLessThan(totals[0]!);
    expect(asked.requests).toBe("4");
    expect(() => sizeHardware(model, asked, { ...need, users: "" })).toThrow(/how many/);
  });
});

describe("the check", () => {
  it("answers the first screen from the stored benchmark", () => {
    const plan = makePlan(model, "", form({ engine: "vllm" }));
    expect(startForm.engine).toBe("sglang");
    expect(plan.benchmark).toMatchObject({ origin: "stored", requests: 42 });
    expect(figuresOf(plan, form({ engine: "vllm" })).slice(0, 3)).toMatchObject([
      { value: "about 42", text: "at once, 20+ tokens/s each", from: "vLLM, measured" }, { value: expect.stringMatching(/^or \d+$/), text: "if every request fills 32K" }, { value: "at most 107", text: "the hardware limit, set by memory speed", from: "not reached in practice" },
    ]);
    expect(makePlan(model, "", form({ engine: "sglang" })).benchmark).toMatchObject({ requests: 24 });
  });

  it("always has an expected and a theoretical figure for a model that fits", () => {
    for (const { name } of gpus.gpus) {
      const plan = makePlan(model, "", form({ gpuModel: name }));
      expect(plan.expectedRequests.value).toBeGreaterThan(0);
      expect(plan.expectedRequests.value).toBeLessThan(plan.theoreticalRequests.value);
    }
    expect(figuresOf(makePlan(model, "", form({ gpuModel: "NVIDIA H200" })), form())[0]).toMatchObject({ from: "SGLang, estimated" });
    const small = form({ gpuModel: CUSTOM_GPU, gpuName: "small", gpuMemory: "8", gpuBandwidth: "100" });
    expect(figuresOf(makePlan(model, "", small), small)).toEqual([]);
  });

  it("takes the engine that serves more when asked for the best", () => {
    expect(makePlan(model, "", form({ engine: "best" })).fit.engine).toBe("vllm");
    expect(makePlan(model, "", form({ engine: "best", parallel: "data", gpuCount: "2" })).fit).toMatchObject({ engine: "vllm", dpSize: 2 });
    expect(readPlan(encodePlan({ modelId: model.id, report: "", form: form({ engine: "best" }) })).form.engine).toBe("best");
  });

  it("shrinks a request for a short context and restores it for a longer one", () => {
    const short = { ...startForm, ...pickContext(startForm, 4096) };
    expect(makePlan(model, "", short).workings).toMatchObject({ inputTokens: 2048, outputTokens: 1024 });
    expect(makePlan(model, "", { ...short, ...pickContext(short, 32768) }).workings).toMatchObject({ inputTokens: 4000, outputTokens: 500 });
    expect(pickContext(form({ input: "6000", output: "100" }), 8192)).toEqual({ context: "8192" });
    expect(pickContext(form({ input: "6000", output: "100" }), 4096)).toMatchObject({ input: "", output: "" });
  });

  it("uses all the GPUs picked from the list", () => {
    const [one, four] = ["1", "4"].map((gpuCount) => makePlan(model, "", form({ gpuCount })));
    expect(four!.fit.gpuIds).toHaveLength(4);
    expect(four!.expectedRequests.value).toBe(4 * one!.expectedRequests.value);
  });

  it("holds more with a quantized cache but promises no more, and keeps to the model named", async () => {
    // It frees memory, not processing power.
    const smaller = makePlan(model, "", form({ fp8: true, engine: "vllm" }));
    expect(smaller.theoreticalRequests.value).toBeGreaterThan(107);
    expect(smaller.expectedRequests.value).toBe(42);
    const quantized = "Qwen/Qwen2.5-7B-Instruct-AWQ";
    const hub = (async (url: string) => {
      if (url.includes("filter=")) return Response.json(url.includes("quantized") ? [{ id: quantized, downloads: 1, tags: ["safetensors", "4-bit", "awq"] }] : []);
      if (url.includes("/api/models/meta/")) return Response.json({ sha: model.revision, safetensors: { parameters: model.parameters }, siblings: [], gated: "manual" });
      if (url.includes("/meta/")) return new Response("", { status: 403 });
      if (url.includes("/api/")) return Response.json({ tags: url.includes("AWQ") ? [`base_model:quantized:${model.id}`] : [], sha: model.revision, safetensors: { parameters: model.parameters }, siblings: [] });
      return Response.json({ ...model.config, ...(url.includes("AWQ") ? { quantization_config: { quant_method: "awq", bits: 4 } } : {}) });
    }) as typeof fetch;
    // Fewer bits are of the model named, also when somebody published a quantized copy.
    const four = await chooseModel(model.id, "4", undefined, hub);
    expect(four).toMatchObject({ model: { id: model.id, quantizeTo: 4 }, bits: 4, others: true });
    expect(weightsNote(four, makePlan(four.model, "", form()).fit)).toMatch(/calculation only/);
    const made = await chooseModel(model.id, "8", undefined, hub);
    expect(made).toMatchObject({ model: { id: model.id, quantizeTo: 8 }, bits: 8 });
    expect(weightsNote(made, makePlan(made.model, "", form()).fit)).toMatch(/engine makes the 8-bit weights each time/);
    expect((await chooseModel(model.id, "16", undefined, hub)).model.quantizeTo).toBeUndefined();
    // One that is quantized already stays as it is.
    for (const weights of ["", "16", "8"] as const) expect(await chooseModel(quantized, weights, undefined, hub)).toMatchObject({ model: { id: quantized }, bits: 4, others: false });
    // A restricted model needs a key at any size.
    for (const weights of ["", "8", "4"] as const) await expect(chooseModel("meta/Qwen2.5-7B-Instruct", weights, undefined, hub)).rejects.toMatchObject({ reason: "gated" });
  });

  it("plans the version of a GGUF model that was picked, whatever is set for the other engines", () => {
    const versions = [{ name: "Q4_K_M", bytes: 5e9, files: ["m-Q4_K_M.gguf"] }, { name: "Q8_0", bytes: 9e9, files: ["m-Q8_0.gguf"] }];
    const gguf: ModelInfo = {
      ...model, id: "o/m-GGUF", parameters: {}, config: { max_position_embeddings: 40960 },
      gguf: { original: "o/m", versions, version: "Q4_K_M", bytes: 5e9, files: ["m-Q4_K_M.gguf"], architecture: "qwen3", layers: 36, valuesPerToken: 73728, bytesPerRequest: 0, readsImages: false },
    };
    const set = form({ engine: "vllm", fp8: true, parallel: "tensor", gpuCount: "2", requests: "4" });
    const plan = makePlan(gguf, "", set);
    expect(plan.fit).toMatchObject({ engine: "llamacpp", tpSize: 1, kvCacheDtype: "bfloat16", fits: true });
    expect(makeFiles(gguf, "", plan, set).files["compose.yaml"]).toMatch(/m-Q4_K_M\.gguf/);
    const rows = versionsFor(gguf, "", set);
    expect(rows.map((r) => r.version.name)).toEqual(["Q4_K_M", "Q8_0"]);
    expect(rows[1]!.setting!.capacity.expectedRequests).toBeLessThan(rows[0]!.setting!.capacity.expectedRequests);
    expect(compareGpus(gguf, set)[0]!.setting!.engine).toBe("llamacpp");
    const table = renderToStaticMarkup(createElement(Versions, { model: gguf, rows, problem: null }));
    expect(table).toMatch(/aria-current="true"[^>]*><span[^>]*>Q4_K_M/);
    expect(table).toMatch(/Use the original, o\/m/);
    expect(readPlan(encodePlan({ modelId: gguf.id, report: "", form: form({ gguf: "Q8_0" }) })).form.gguf).toBe("Q8_0");
  });

  it("uses only the need chosen, a report before a listed GPU, and refuses bad input", () => {
    const users = makePlan(model, "", form({ needBy: "users", users: "100", activeShare: "20" }));
    expect(users.requirement).toMatchObject({ activeUsers: 20 });
    expect(makePlan(model, report, form({ gpuModel: "NVIDIA H200" })).fit.inputs.totalMiB).toBe(49140);
    expect(() => makePlan(model, "", form({ requests: "many" }))).toThrow(/requests at once must be a number above zero/);
    expect(() => makePlan(model, "junk", form())).toThrow(/probe\.sh/);
  });

  it("divides a GPU's memory without losing any", () => {
    const parts = memoryParts(makePlan(model, report, form()));
    expect(parts.reduce((sum, p) => sum + p.gib, 0)).toBeCloseTo(49140 / 1024, 3);
  });
});

describe("the two questions", () => {
  it("offers only those, and numbers to type or to take from a list", () => {
    const page = renderToStaticMarkup(createElement(App));
    expect(page).toMatch(/Will it run\?[^]*Compare GPUs[^]*Model[^]*Hardware[^]*Load[^]*Use case/);
    expect(page).not.toMatch(/What hardware|Several models|Prove/);
    expect(page.match(/<input[^>]*role="combobox"/g)).toHaveLength(1);
    expect(page.match(/<button[^>]*role="combobox"/g)).toHaveLength(4);
    expect(page).toMatch(/Assumed[^]*Input[^]*4000 tokens[^]*Reply[^]*500 tokens[^]*Precision[^]*16-bit[^]*Engine[^]*SGLang/);
  });

  it("compares every listed GPU, and one described by hand", () => {
    const own = form({ gpuModel: CUSTOM_GPU, gpuName: "Next GPU", gpuMemory: "192", gpuBandwidth: "6000" });
    const rows = compareGpus(model, own);
    expect(rows).toHaveLength(gpus.gpus.length + 1);
    expect(rows.find((r) => r.gpu === "NVIDIA L40S")!.setting!.answer.verdict).toBe("yes");
    expect(gpus.gpus.map((g) => shortGpu(g.name))).toEqual(["L40S", "RTX 6000 Ada", "RTX PRO 5000", "RTX PRO 6000", "H100", "H200"]);
    expect(rows.at(-1)).toMatchObject({ gpu: "Next GPU", setting: { answer: { verdict: "yes" } } });
    expect(() => compareGpus(model, { ...own, gpuMemory: "" })).toThrow(/memory in GB/);
    expect(new Set(gpus.gpus.map((g) => shortGpu(g.name))).size).toBe(gpus.gpus.length);
  });

  it("ranks settings with both engines", () => {
    const settings = settingsFor(model, "", form({ requests: "30" }));
    expect(settings.map((s) => [s.engine, s.answer.verdict])).toEqual([["vllm", "yes"], ["sglang", "tight"]]);
  });

});

describe("files and proof", () => {
  it("writes three files and the record", () => {
    const chosen = form({ port: "11599" });
    const { files, servedName } = makeFiles(model, "", makePlan(model, "", chosen), chosen, "bmm-test-key");
    expect(Object.keys(files)).toEqual(["compose.yaml", ".env", "commands.txt", "bring-me-model.json"]);
    expect(files[".env"]).toContain("API_KEY=bmm-test-key\n");
    expect(readRecord(files["bring-me-model.json"]!)).toMatchObject({ model: model.id, servedName });
    expect(files["compose.yaml"]).toContain("11599:8000");
  });

  it("writes what was changed on the files page", () => {
    const chosen = form({ servedName: "chat", modelPath: "/data/models", engine: "vllm" });
    const { files } = makeFiles(model, "", makePlan(model, "", chosen), chosen);
    expect(files["compose.yaml"]).toMatch(/\/data\/models:\/models:ro[^]*--served-model-name=chat\n/);
    expect(files["compose.yaml"]).toContain("vllm/vllm-openai");
  });

  it("lets a loaded result replace the figures, for this setup only", () => {
    const vllm = form({ engine: "vllm" });
    const plan = makePlan(model, "", vllm);
    const run = {
      backend: "openai", model_id: `/models/${model.id}`, max_concurrency: 12, bmm_input: "4000", bmm_output: "500",
      output_lens: Array(48).fill(11), ttfts: Array(48).fill(0.5), itls: Array(48).fill(Array(10).fill(0.04)), errors: Array(48).fill(""),
    };
    const benchmark = loadResult(JSON.stringify(run), model, "", plan, vllm);
    expect(benchmark).toMatchObject({ gpuNames: ["NVIDIA L40S"], image: "vllm/vllm-openai:v0.32.0-cu129", steps: [{ concurrency: 12 }] });
    const proved = makePlan(model, "", { ...vllm, benchmark });
    expect(proved.benchmark).toMatchObject({ origin: "yours", requests: 12, higherFailed: false });
    expect(figuresOf(proved, vllm)[0]).toMatchObject({ value: "about 12+", from: "vLLM, measured" });
    const sglang = JSON.stringify(stored.find((b) => b.engine === "sglang"));
    expect(() => loadResult(sglang, model, "", plan, vllm)).toThrow(/another setup.*engine/);
    expect(() => loadResult("junk", model, "", plan, form())).toThrow(/not a benchmark result/);
  });
});

describe("sharing", () => {
  const chosen = form({ gpuModel: "NVIDIA H200", needBy: "users", users: "300", gpuName: "Größe 1", keyMode: "own" });

  it("carries a plan in a link", () => {
    const link = planLink({ modelId: model.id, report, form: chosen }, "http://host/page?x=1#old");
    expect(link).toMatch(/^http:\/\/host\/page\?x=1#p=[\w-]+$/);
    expect(readPlan(link)).toEqual({ modelId: model.id, report, form: chosen });
    const benchmark = stored[0]!;
    expect(readPlan(encodePlan({ modelId: model.id, report: "", form: form({ benchmark }) })).form.benchmark).toMatchObject({ origin: "community", steps: benchmark.steps });
  });

  it("refuses links that are cut or altered, and ignores unknown fields", () => {
    const make = (fields: object, more = {}) => btoa(JSON.stringify({ v: 1, model: model.id, form: fields, ...more }));
    expect(readPlan(make({ apiKey: "x", port: "9000" })).form).toEqual(form({ port: "9000", engine: "vllm" }));
    const link = planLink({ modelId: model.id, report, form: chosen }, "http://host/");
    for (const bad of ["", "nonsense", link.slice(0, -9), make({ engine: "other" }), make({ fp8: "yes" }), make({ port: 1 }), make({ users: "9".repeat(101) }), make({ benchmark: {} }), make({}, { report: "junk" }), make({}, { v: 3 })]) {
      expect(() => readPlan(bad)).toThrow(/plan link is not complete/);
    }
  });

  it("packs a folder that unzip accepts, with .env private", () => {
    const base = fileURLToPath(new URL("../../../workspace/", import.meta.url));
    mkdirSync(base, { recursive: true });
    const dir = mkdtempSync(join(base, "zip-test-"));
    try {
      const files = { "compose.yaml": "name: é\n", ".env": "A=1\n", "commands.txt": "" };
      writeFileSync(join(dir, "a.zip"), zip("my-model", files));
      execFileSync("unzip", ["-q", "a.zip"], { cwd: dir });
      for (const [name, content] of Object.entries(files)) expect(readFileSync(join(dir, "my-model", name), "utf8")).toBe(content);
      expect(statSync(join(dir, "my-model/.env")).mode & 0o777).toBe(0o600);
    } finally {
      rmSync(dir, { recursive: true });
    }
  });
});

describe("rendering", () => {
  it("opens on the example, with no figure until it is read", () => {
    const html = renderToStaticMarkup(createElement(App));
    expect(html).toMatch(/<textarea[^>]*>Qwen\/Qwen2\.5-7B-Instruct</);
    expect(html).not.toMatch(/Get the files|about \d|at most \d/);
    expect(html).not.toMatch(/\[n\]|Mockup/);
  });

  it("shows one box of commands for each stage", () => {
    const plan = makePlan(model, "", form());
    const { steps } = makeFiles(model, "", plan, form());
    const html = renderToStaticMarkup(createElement(Run, { steps, open: true }));
    expect(html.match(/<li/g)).toHaveLength(6);
    expect(html).toMatch(/Download[^]*hf download[^]*Start[^]*up -d[^]*Check[^]*\/v1\/models[^]*Stop or remove[^]*down/);
    expect(html).toContain("no API key");
  });

  it("labels every figure, and offers what fits the answer", () => {
    const draw = (patch: Partial<Form>) => {
      const chosen = form({ engine: "vllm", ...patch });
      const plan = makePlan(model, "", chosen);
      const said = answer(plan);
      return renderToStaticMarkup(createElement(Answer, { said, plan, form: chosen, files: said.verdict !== "no", help: said.verdict === "yes" ? [] : fixesFor(model, "", chosen, plan), guide: memoryFor(model, "", chosen, plan) }));
    };
    const yes = draw({});
    expect(yes).toMatch(/Yes\.[^]*about 42[^]*measured[^]*at most 107[^]*hardware limit[^]*Get the files/);
    expect(yes).not.toContain("What you can do");
    expect(draw({ gpuModel: "NVIDIA H200" })).toMatch(/vLLM, estimated/);
    const users = form({ engine: "vllm", needBy: "users", users: "100", activeShare: "20" });
    const plan = makePlan(model, "", users);
    expect(renderToStaticMarkup(createElement(Calculation, { plan, model, warnings: [], form: users, guide: memoryFor(model, "", users, plan) }))).toMatch(/requests your users need[^]*20 active at once[^]*To load: 21 GiB\.[^]*Most that helps: 47 GiB\./);
    // Without a number there is no figure for it; with several GPUs it is for each.
    expect(draw({ requests: "" })).toMatch(/GPU memory:<\/b> 21 GiB to load · 47 GiB is the most that helps\.</);
    expect(draw({ requests: "20" })).toMatch(/21 GiB to load · \d+ GiB for your load · 47 GiB/);
    expect(draw({ gpuCount: "2" })).toContain("GPU memory on each:");
    const no = draw({ requests: "500" });
    expect(no).toMatch(/500 requests at once are too many[^]*What you can do[^]*Plan for 42 at once[^]*No files are written[^]*Compare GPUs/);
    expect(no).not.toContain("Get the files");
    expect(no).toMatch(/Your load also needs more speed/);
  });

  it("offers only changes that give a yes once they are applied", () => {
    for (const patch of [{ requests: "500" }, { requests: "60" }, { needBy: "users", users: "3000" }, { requests: "4", minSpeed: "200" }, { engine: "sglang", fp8: true }] as Partial<Form>[]) {
      const typed = form({ engine: "vllm", ...patch });
      const list = fixesFor(model, "", typed, makePlan(model, "", typed));
      const changes = list.flatMap(({ change }) => (change && !("model" in change) && !("weights" in change) ? [change] : []));
      expect(changes.length, JSON.stringify(patch)).toBeGreaterThan(0);
      for (const change of changes) {
        const next = applyFix(typed, change);
        expect(answer(makePlan(model, next.report ?? "", { ...typed, ...next.form })).verdict, JSON.stringify([patch, change])).toBe("yes");
      }
    }
  });

  it("shows a problem in full, and points at the box it is about", () => {
    const problem = new Problem("HF-OFFLINE", "Hugging Face cannot be reached.", { why: "W.", next: "N.", details: "raw text" });
    const html = renderToStaticMarkup(createElement(NoAnswer, { word: wordFor(problem), problem }));
    expect(html).toMatch(/Offline\.[^]*cannot be reached[^]*W\.[^]*N\.[^]*HF-OFFLINE[^]*Details/);
    expect(html).not.toContain("raw text");
    const box = (patch: Partial<Form>) => { try { makePlan(model, "", form(patch)); return "none"; } catch (e) { return boxOf(problemOf(e)); } };
    expect([box({ requests: "x" }), box({ minSpeed: "-1" }), box({ input: "9000", context: "8192" })]).toEqual(["requests", "minSpeed", "context"]);
    const port = form({ port: "0" });
    try { makeFiles(model, "", makePlan(model, "", port), port, "k".repeat(20)); expect.unreachable(); } catch (e) { expect(boxOf(problemOf(e))).toBe("port"); }
  });
});

describe("what people type", () => {
  it("fills in a use case, and knows one from its sizes", () => {
    expect(useCaseOf(form())).toBe("chat");
    const documents = form({ context: "8192", ...pickUseCase(form({ context: "8192" }), "rag") });
    expect(documents).toMatchObject({ input: "8000", output: "1000", rate: "0.5", context: "" });
    expect(useCaseOf(documents)).toBe("rag");
    expect(pickUseCase(form({ context: "16384" }), "rag")).not.toHaveProperty("context");
    expect(useCaseOf(form({ input: "1234" }))).toBeNull();
  });

  it("reads a model with stray spaces, or a link to its page", () => {
    for (const typed of [` ${model.id} `, "Qwen/ Qwen2.5-7B-Instruct", `https://huggingface.co/${model.id}/tree/main`, `hf.co/${model.id}?x=1`]) expect(modelName(typed)).toBe(model.id);
  });

  it("keeps digits, and refuses a comma instead of guessing", () => {
    expect([numberText("48 GB"), numberText("2.5 s"), numberText("11 502", true), numberText("1,5")]).toEqual(["48", "2.5", "11502", "1,5"]);
    expect(() => makePlan(model, "", form({ firstToken: "1,5" }))).toThrow(/above zero/);
  });

  it("writes names without spaces", () => {
    const typed = form({ environment: " My Prod ", servedName: "my  model ", modelPath: " ./models " });
    const { files } = makeFiles(model, "", makePlan(model, "", typed), typed, "k".repeat(20));
    expect(files["compose.yaml"]).toMatch(/^name: qwen2-5-7b-instruct-my-prod$/m);
    expect(Object.values(files).join("\n")).toMatch(/served-model-name[= ]"?my-model\b|SERVED\w*=my-model\b/i);
    expect(files["compose.yaml"]).toContain("./models:/models:ro");
  });

  it("does not repeat a refused API key", () => {
    const plan = makePlan(model, "", form());
    expect(() => makeFiles(model, "", plan, form(), "short")).toThrow(/^That API key cannot be used\. Use 8 to 200/);
  });

  it("keeps the settings on screen while one of them is wrong", () => {
    const html = renderToStaticMarkup(createElement(Files, { files: null, folder: "", todo: [], problem: new Problem("INPUT", "The port cannot be 0.", { next: "Use a whole number from 1 to 65535.", field: "port" }), form: form({ keyMode: "own" }), ownKey: "a", kind: "text", model: null, engine: "sglang" }));
    expect(html).toMatch(/Port<[^]*Your API key</);
  });

  it("offers how replies are read, and puts the choice in the files", () => {
    const known = { ...model, parsers: { tool: { sglang: "qwen", vllm: "hermes" }, reasoning: {} } };
    const settings = (engine: "sglang" | "vllm" | "llamacpp") => renderToStaticMarkup(createElement(FileSettings, { form: form(), ownKey: "", kind: "text", model: known, engine, more: true, onMore: () => {} }));
    expect(settings("sglang")).toMatch(/Read tool calls as<[^]*>qwen<[^]*Keep thoughts apart as<[^]*none known[^]*Same answer every time/);
    expect(settings("vllm")).toMatch(/>hermes</);
    expect(settings("vllm")).not.toMatch(/Same answer/);
    expect(settings("llamacpp")).not.toMatch(/Read tool calls/);
    const command = (part: Partial<Form>) => makeFiles(known, report, makePlan(known, report, form(part)), form(part)).files["compose.yaml"]!;
    expect(command({})).toMatch(/--tool-call-parser=qwen\n/);
    expect(command({})).not.toMatch(/--reasoning-parser|deterministic/);
    expect(command({ toolParser: "none", reasoningParser: "qwen3", deterministic: true })).toMatch(/--reasoning-parser=qwen3[^]*--enable-deterministic-inference/);
    // A name of the other engine, as after a change of engine or from a link, goes back to the one for the model.
    expect(command({ toolParser: "llama3_json" })).toMatch(/--tool-call-parser=qwen\n/);
  });

  it("takes a context of the visitor's own", () => {
    expect(makePlan(model, report, form({ context: "20000" })).fit.contextLength).toBe(20000);
  });
});
