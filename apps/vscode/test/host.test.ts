import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { beforeEach, describe, expect, it } from "vitest";
import { machine, ONE, TWO } from "../../cli/test/machine.js";
import { makeHost } from "../src/host.js";
import type { Event, Form } from "../src/messages.js";

const FORM: Form = { model: ONE, gpus: [], split: "data", requests: "4", context: 16384, engine: "best", port: "", unit: "GB", own: "", version: "", weights: "", name: "", keyMode: "", input: "", output: "", toolParser: "auto", reasoningParser: "auto", deterministic: false, editing: "" };
let m: ReturnType<typeof machine>;
let events: Event[];
let asked: string[];
let opened: string[];
let alerts: string[];
let copied: string[];
let host: ReturnType<typeof makeHost>;
let env: Record<string, string | undefined>;

beforeEach(() => {
  m = machine();
  events = [];
  asked = [];
  opened = [];
  alerts = [];
  copied = [];
  env = { HOME: m.state.home };
  host = fresh();
});
/** A host that has read nothing yet. */
const fresh = () => makeHost({
    system: m.system, env, fetch: m.hub(env), here: m.state.home, probe: async () => m.probe(), send: (e) => events.push(e), log: () => {},
    confirm: async (message) => (asked.push(message), true), askKey: async () => "hf_right", browse: async () => undefined, copy: async (text) => { copied.push(text); }, openFile: async (path) => { opened.push(path); }, saveFiles: async () => {}, closeFiles: async () => {}, openLog: () => {}, benchmark: async () => {}, page: () => {}, pickFile: async () => undefined, version: "1.0.0", alert: (text) => { alerts.push(text); },
});
/** As the person does: review, then start. */
const load = async (form: Form) => {
  await host.prepare(form);
  const done = await host.start(undefined);
  if (done?.problem) throw new Error(done.problem);
  return done && done.name;
};
const folders = () => host.save({ models: join(m.state.home, "models"), files: "./deploy" });
const check = async (part: Partial<Form> = {}) => (await host.check({ ...FORM, ...part })).answer!;

describe("the first run", () => {
  it("asks for two folders once, and uses them", async () => {
    expect(await host.settings(undefined)).toMatchObject({ first: true, port: 11502, engine: "best", stored: [] });
    expect(await folders()).toMatchObject({ first: false, files: join(m.state.home, "deploy") });
    const name = await load(FORM);
    expect(readdirSync(join(m.state.home, "deploy", name!))).toEqual(expect.arrayContaining(["compose.yaml", ".env", "start.sh", "stop.sh"]));
    expect(await host.settings(undefined)).toMatchObject({ stored: [{ id: ONE, usedBy: [name] }] });
    await expect(host.save({ models: "a b", files: "x" })).rejects.toThrow(/cannot be used/);
  });
});

describe("another machine", () => {
  it("is only worked out, with GPUs from the list", async () => {
    const form = { model: ONE, gpu: "NVIDIA H200", count: 2, report: "", context: 16384, requests: "" };
    expect((await host.otherGpus(undefined)).map((g) => g.name)).toContain("NVIDIA H200");
    expect(await host.elsewhere(form)).toMatchObject({ locked: false, verdict: "yes", counts: expect.stringMatching(/regular requests/), setup: expect.stringMatching(/16K context\. Assumes empty GPUs/) });
    expect((await host.elsewhere({ ...form, requests: "99999" })).verdict).toBe("no");
    expect(m.state.ran).toEqual([]);
  });
});

describe("the answer", () => {
  it("tells regular requests from those that fill the context", async () => {
    const { counts, title } = await check();
    const [, holds] = /Holds (\d+)/.exec(title)!;
    const [, filled] = /If each fills 16K, it holds (\d+)\./.exec(counts)!;
    expect(Number(filled)).toBeLessThan(Number(holds));
    expect(Number(filled)).toBeGreaterThan(0);
  });

  it("suggests an amount that holds the requests, and says what is not measured", async () => {
    const answer = await check();
    expect(answer).toMatchObject({ can: "yes", portFree: true, port: 11502, context: 16384 });
    expect(answer.title).toMatch(/^Likely\. Holds \d+ requests at once\.$/);
    expect(answer.speed).toMatch(/^(Estimated|Measured) speed: (about \d+ at once with 20 tokens\/s each|20 tokens\/s each, also with all \d+ at once)/);
    const { suggested, givenGB, parts, totalGB } = answer.memory!;
    expect(givenGB).toBe(suggested);
    expect(totalGB).toBe(48);
    expect(parts[0] + parts[1] + parts[2]).toBeCloseTo(suggested, 0);
    // The same in percent, never less.
    const inPercent = (await check({ unit: "%" })).memory!;
    expect(inPercent.givenGB).toBeGreaterThanOrEqual(suggested - 0.05);
  });

  it("offers the quantization methods, and loads with the one chosen", async () => {
    const full = await check();
    expect(full.quantization).toMatchObject({ now: "", choices: [{ value: "8", label: "FP8 · 8-bit" }], ready: [], note: "", already: "" });
    const less = await check({ weights: "8" });
    expect(less.quantization).toMatchObject({ now: "8", note: expect.stringMatching(/Made by the engine/) });
    expect(less.memory!.parts[0]).toBeLessThan(full.memory!.parts[0] * 0.7);
    await folders();
    const name = (await load({ ...FORM, weights: "8" }))!;
    expect(readFileSync(join(m.state.home, "deploy", name, "compose.yaml"), "utf8")).toMatch(/--quantization=fp8/);
    const form = await host.form({ name });
    expect(form.weights).toBe("8");
    // Back to the weights as published.
    await load({ ...form, weights: "", own: "" });
    expect(readFileSync(join(m.state.home, "deploy", name, "compose.yaml"), "utf8")).not.toMatch(/--quantization/);
  });

  it("makes an 8-bit copy when SGLang cannot load the full weights in the memory, and deletes it with the model", async () => {
    await folders();
    const form = { ...FORM, weights: "8", engine: "sglang" as const, own: "14", context: 4096, requests: "2" };
    const answer = (await host.check(form)).answer!;
    expect(answer).toMatchObject({ can: "yes", quantization: { note: expect.stringMatching(/an 8-bit copy of this model is made first/) }, download: expect.stringMatching(/8-bit copy takes .* more/) });
    const review = await host.prepare(form);
    expect(review.files.map((f) => f.name)).toContain("make-8bit.py");
    const { name } = (await host.start(undefined))!;
    expect(events.some((e) => e.event === "progress" && /Making the 8-bit copy/.test(e.text))).toBe(true);
    expect((await host.settings(undefined)).stored.map((s) => s.id)).toEqual([ONE, `${ONE}-FP8-copy`]);
    await host.remove({ name, weights: true });
    expect((await host.settings(undefined)).stored).toEqual([]);
  });

  it("tells too small, too large and partly apart", async () => {
    const small = await check({ own: "10" });
    expect(small).toMatchObject({ can: "small", title: "No. It will not load." });
    const least = /at least (\d+) GiB for one 16K request/.exec(small.why)![1]!;
    expect((await check({ own: least, requests: "1" })).can).toBe("yes");
    expect((await check({ own: String(Number(least) - 1), requests: "1" })).can).toBe("small");
    expect(await check({ own: least, requests: "90" })).toMatchObject({ can: "partly", title: expect.stringMatching(/^Doubtful\. Holds \d+ of 90/) });
    m.state.used[0] = 30000;
    host = fresh();
    expect(await check({ gpus: [0], own: "30" })).toMatchObject({ can: "busy", title: expect.stringMatching(/^No\. Only 18\.\d GiB is free\.$/), other: 1 });
  });

  it("picks the emptier GPU, and splits over two", async () => {
    m.state.used[0] = 20000;
    expect((await host.check(FORM)).chosen).toEqual([1]);
    const tensor = (await check({ gpus: [0, 1], split: "tensor" })).memory!;
    expect(tensor.parts[0]).toBeLessThan((await check()).memory!.parts[0]);
  });

  it("explains wrong input, and asks for a key only when one is needed", async () => {
    // Half a name is not a mistake: nothing is said about it.
    expect(await host.check({ ...FORM, model: "qwen" })).toMatchObject({ answer: null, problem: "" });
    expect((await host.check({ ...FORM, requests: "x" })).problem).toMatch(/how many requests/);
    m.state.ports.add(9000);
    expect(await check({ port: "9000" })).toMatchObject({ can: "no", portFree: false });
    m.state.locked = "hf_right";
    host = fresh();
    expect(await host.check(FORM)).toMatchObject({ locked: true, answer: null });
    await host.key(undefined);
    expect(await host.check(FORM)).toMatchObject({ locked: false, answer: { can: "yes" } });
  });
});

describe("loading and managing", () => {
  beforeEach(folders);

  it("gives what an app needs, and shows the key only when asked", async () => {
    const name = (await load(FORM))!;
    const env = () => /API_KEY=(.+)/.exec(readFileSync(join(m.state.home, "deploy", name, ".env"), "utf8"))![1]!;
    const key = env();
    const reach = await host.access({ name });
    expect(reach).toMatchObject({ url: expect.stringMatching(/^http:\/\/\S+:11502\/v1$/), port: 11502, needsKey: true, ours: true });
    expect(JSON.stringify(reach)).not.toContain(key);
    expect(await host.showKey({ name })).toBe(key);
    await host.copyAccess({ name, what: "key" });
    await host.copyAccess({ name, what: "all" });
    expect(copied).toEqual([key, `BASE_URL=${reach.url}\nPORT=11502\nMODEL=${reach.model}\nAPI_KEY=${key}`]);
    expect(await host.changeKey({ name, key: "" })).toBe(true);
    expect(asked[0]).toMatch(/The model restarts/);
    expect(env()).not.toBe(key);
    await expect(host.changeKey({ name, key: "a b" })).rejects.toThrow(/cannot be used/);
    expect(await host.live({ name })).toEqual({ running: 3, waiting: 1, speed: 120 });
    expect(alerts).toEqual([]);
  });

  it("tells once when a model stopped that nobody stopped here", async () => {
    const name = (await load(FORM))!;
    await host.act({ name, action: "stop" });
    await host.act({ name, action: "up" });
    await host.watch();
    expect(alerts).toEqual([]);
    m.state.broken = name;
    await host.watch();
    await host.watch();
    expect(alerts).toEqual([expect.stringMatching(/stopped by itself\. The GPU has too little free memory/)]);
    await host.remove({ name, weights: false });
    expect(alerts).toHaveLength(1);
  });

  it("writes an issue about the last problem, with the log only when asked and nothing private", async () => {
    const name = (await load(FORM))!;
    expect(host.note(new Error("mistyped"), "check", {})).toBe(false);
    expect(host.note(new TypeError(`broken in ${m.state.home}/deploy`), "act", { name })).toBe(true);
    const plain = await host.issue({ said: "It broke", about: true, name: "", log: false });
    expect(plain).toMatchObject({ title: expect.stringMatching(/^UNEXPECTED/), log: name, wish: false });
    expect(plain.body).toMatch(/It broke[^]*VS Code extension 1\.0\.0[^]*Qwen2\.5-7B[^]*L40S/);
    expect(plain.body).not.toMatch(/End of the log/);
    const full = await host.issue({ said: "", about: true, name: "", log: true });
    expect(full.body).toMatch(/End of the log[^]*CUDA out of memory/);
    expect(full.body + decodeURIComponent(full.url)).not.toContain(m.state.home);
    expect((await host.issue({ said: "An idea", about: false, name: "", log: false })).title).toBe("An idea");
  });

  it("loads two models on one GPU, told apart, and shows their memory", async () => {
    const a = await load({ ...FORM, gpus: [0] });
    const amount = (await host.list(undefined))[0]!.memoryGB!;
    m.state.used[0] = amount * 1024;
    const b = await load({ ...FORM, gpus: [0], own: "18", context: 8192, requests: "1" });
    expect(a).not.toBe(b);
    const rows = await host.list(undefined);
    expect(rows).toHaveLength(2);
    expect(rows[1]).toMatchObject({ title: ONE.split("/")[1], state: "running", gpuIds: [0], memoryGB: 18, ours: true });
    expect(new Set(rows.map((r) => r.port)).size).toBe(2);
    expect(events.some((e) => e.event === "progress" && /ready|Starting/.test(e.text))).toBe(true);
  });

  it("keeps what a running model was given and does not hold yet", async () => {
    const name = (await load({ ...FORM, gpus: [0], own: "30" }))!;
    m.state.used[0] = 18 * 1024;
    m.state.holds = [{ name, gpu: 0, mib: 18 * 1024 }];
    host = fresh();
    expect(await host.list(undefined)).toMatchObject([{ memoryGB: 30, usedGB: 18 }]);
    // 29.5 GiB look free, and 12 of them are its own.
    expect((await host.check({ ...FORM, gpus: [0], own: "20" })).answer).toMatchObject({ can: "busy", title: expect.stringMatching(/Only 17\.\d GiB is free/) });
    // Changing that model gives back what it holds, and no more.
    expect((await host.check({ ...(await host.form({ name })), own: "47" })).gpus[0]!.freeGB).toBeCloseTo(47.5, 0);
    // One that is set up and stopped is held to the same when it is started again.
    m.state.holds = [];
    m.state.used[0] = 11;
    await host.act({ name, action: "stop" });
    host = fresh();
    const other = (await load({ ...FORM, gpus: [0], own: "20" }))!;
    m.state.used[0] = 15 * 1024;
    m.state.holds = [{ name: other, gpu: 0, mib: 15 * 1024 }];
    await expect(host.act({ name, action: "up" })).rejects.toThrow(/kept for models that run there/);
  });

  it("changes one in place, with its own memory counted as free", async () => {
    const name = (await load({ ...FORM, gpus: [0], own: "24" }))!;
    const form = await host.form({ name });
    expect(form).toMatchObject({ model: ONE, own: "24", unit: "GB", gpus: [0], requests: "4", editing: name });
    m.state.used[0] = 24 * 1024;
    expect((await host.check({ ...form, own: "26" })).answer).toMatchObject({ can: "yes", portFree: true });
    m.state.used[0] = 11;
    expect(await load({ ...form, own: "26", model: TWO })).toBe(name);
    expect(await host.list(undefined)).toMatchObject([{ name, model: TWO, memoryGB: 26, port: Number(form.port), state: "running" }]);
  });

  it("takes a context of one's own, keeps it when changed, and says what is too long", async () => {
    await folders();
    expect(await check({ context: 20000 })).toMatchObject({ context: 20000, longest: 32768 });
    expect((await host.check({ ...FORM, context: 40000 })).problem).toMatch(/32,768 tokens at most/);
    expect((await host.check({ ...FORM, context: 0 })).problem).toMatch(/20000 or 20k/);
    const name = (await load({ ...FORM, context: 20000 }))!;
    const form = await host.form({ name });
    expect(form.context).toBe(20000);
    await load({ ...form, requests: "2" });
    expect((await host.list(undefined))[0]!.context).toBe(20000);
  });

  it("takes a name, a key, sizes and parsers of one's own", async () => {
    await folders();
    const own = { ...FORM, name: "helper", keyMode: "own" as const, engine: "sglang" as const, input: "1000", output: "200", reasoningParser: "qwen3", deterministic: true };
    expect(await check(own)).toMatchObject({ usual: { input: expect.any(Number) }, parsers: { tool: { found: "qwen" }, reasoning: { found: "" }, same: true } });
    await expect(host.prepare(own)).rejects.toThrow(/Type your API key/);
    const review = await host.prepare({ ...own, ownKey: "my-own-key-1" });
    expect(Object.fromEntries(review.facts).Replies).toBe("tool calls read as qwen, thoughts kept apart as qwen3, same answer every time");
    expect(JSON.stringify([review, events])).not.toContain("my-own-key-1");
    expect((await host.start(undefined))!.name).toBe("helper");
    expect(readFileSync(join(m.state.home, "deploy/helper/.env"), "utf8")).toBe("API_KEY=my-own-key-1\n");
    expect(env.BMM_API_KEY).toBeUndefined();
    expect((await host.access({ name: "helper" })).model).toBe("helper");
    const form = await host.form({ name: "helper" });
    expect(form).toMatchObject({ keyMode: "", input: "1000", output: "200", toolParser: "auto", reasoningParser: "qwen3", deterministic: true });
    // The key stays when nothing is said about it.
    await load({ ...form, deterministic: false });
    expect(readFileSync(join(m.state.home, "deploy/helper/.env"), "utf8")).toBe("API_KEY=my-own-key-1\n");
    expect(readFileSync(join(m.state.home, "deploy/helper/compose.yaml"), "utf8")).not.toMatch(/deterministic/);
    await expect(host.prepare({ ...own, ownKey: "my-own-key-1" })).rejects.toThrow(/already a model named helper/);
    await load({ ...form, keyMode: "none" });
    expect(readFileSync(join(m.state.home, "deploy/helper/.env"), "utf8")).not.toMatch(/^API_KEY=/m);
  });

  it("downloads now and starts later, also while the GPU is full", async () => {
    await folders();
    m.state.used = [40000, 40000];
    expect((await check()).can).toBe("busy");
    await expect(host.prepare(FORM)).rejects.toThrow();
    const review = await host.prepare({ ...FORM, later: true });
    expect(review.later).toBe(true);
    const { name } = (await host.start({ downloadOnly: true }))!;
    expect(m.state.ran.map((line) => line.split(" ").slice(0, 3).join(" "))).toEqual([`hf download ${ONE}`]);
    expect(await host.list(undefined)).toMatchObject([{ name, state: "stopped" }]);
    m.state.used = [11, 11];
    await host.act({ name, action: "up" });
    expect(await host.list(undefined)).toMatchObject([{ name, state: "running" }]);
  });

  it("checks this machine", async () => {
    const checks = await host.machine(undefined);
    expect(checks.map((c) => c.name)).toContain("Docker");
    expect(checks.every((c) => c.ok || c.next || c.text)).toBe(true);
  });

  it("takes everything back when cancelled, but the download", async () => {
    const { stream } = m.system;
    m.system.stream = async (program, args, cwd, options) => {
      await stream(program, args, cwd, options);
      if (program === "hf") await host.cancel(undefined);
    };
    expect(await load(FORM)).toBeNull();
    expect(await host.list(undefined)).toEqual([]);
    expect(existsSync(join(m.state.home, "models", ONE, "config.json"))).toBe(true);
    expect(readdirSync(join(m.state.home, "deploy"))).toEqual([]);
    m.system.stream = stream;
    expect(await load(FORM)).toBeTruthy();
  });

  it("tells what the cards of the list show", async () => {
    await load(FORM);
    expect((await host.list(undefined))[0]).toMatchObject({ context: 16384, engine: expect.stringMatching(/^(vLLM|SGLang)$/) });
    expect((await host.gpus(undefined))[0]).toEqual({ index: 0, name: "NVIDIA L40S", usedGB: 0, totalGB: 48 });
    m.system.capture = async () => { throw new Error("no driver"); };
    expect(await host.gpus(undefined)).toEqual([]);
  });

  it("shows the files first, and starts them with the edits made by hand", async () => {
    const seen = await host.prepare(FORM);
    expect(seen.files.map((f) => f.name)).toEqual(["compose.yaml", ".env", "commands.txt", "start.sh", "stop.sh"]);
    expect(Object.fromEntries(seen.facts)).toMatchObject({ Model: ONE, "API key": "Yes, in .env", Port: expect.stringMatching(/^11502/) });
    expect(JSON.stringify(seen)).not.toMatch(/API_KEY=/);
    // Nothing is set up or started by looking.
    expect(await host.list(undefined)).toEqual([]);
    await host.openFile({ name: "", file: "compose.yaml" });
    await expect(host.openFile({ name: "", file: "../x" })).rejects.toThrow(/not there/);
    const file = opened[0]!;
    writeFileSync(file, readFileSync(file, "utf8").replace("11502:8000", "11777:8000"));
    await host.saved(file);
    expect(events.at(-1)).toMatchObject({ event: "review", review: { files: [{ name: "compose.yaml", edited: true }, {}, {}, {}, {}] } });
    const { name } = (await host.start(undefined))!;
    expect(readFileSync(join(m.state.home, "deploy", name, "compose.yaml"), "utf8")).toContain("11777:8000");
    expect(existsSync(file)).toBe(false);
    expect((await host.files({ name })).filter((f) => f.edited).map((f) => f.name)).toEqual(["compose.yaml"]);
    // A change made later says that it replaces them.
    expect((await host.prepare({ ...(await host.form({ name })), requests: "2" })).replaces).toEqual(["compose.yaml"]);
    await host.discard(undefined);
    expect(readdirSync(join(m.state.home, "deploy"))).toEqual([name]);
  });

  it("deletes the weights too when asked, but never those another model needs", async () => {
    const first = (await load(FORM))!;
    const second = (await load(FORM))!;
    expect(await host.weights({ name: first })).toMatchObject({ others: [second] });
    await expect(host.remove({ name: first, weights: true })).rejects.toThrow(/still used by/);
    expect((await host.list(undefined)).map((r) => r.name)).toEqual([second]);
    expect((await host.settings(undefined)).stored).toHaveLength(1);
    expect(await host.weights({ name: second })).toMatchObject({ others: [] });
    await host.remove({ name: second, weights: true });
    expect((await host.settings(undefined)).stored).toEqual([]);
    expect(await host.list(undefined)).toEqual([]);
  });

  it("stops, starts, tries and removes, and never shows a key", async () => {
    const name = (await load(FORM))!;
    const key = /API_KEY=(.+)/.exec(readFileSync(join(m.state.home, "deploy", name, ".env"), "utf8"))![1]!;
    await host.act({ name, action: "stop" });
    expect((await host.list(undefined))[0]!.state).toBe("stopped");
    await host.act({ name, action: "up" });
    expect(await host.try({ name, prompt: "Hello" })).toMatch(/first token after/);
    const snippet = JSON.stringify(await host.access({ name }));
    expect(snippet).toContain("os.environ");
    expect(asked).toEqual([]);
    await host.remove({ name, weights: false });
    // The weights stay unless asked for.
    expect((await host.settings(undefined)).stored).toMatchObject([{ id: ONE, usedBy: [] }]);
    expect(await host.list(undefined)).toEqual([]);
    expect(JSON.stringify(events) + snippet).not.toContain(key);
  });
});
