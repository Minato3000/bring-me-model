import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { closing } from "../src/opening.js";
import { join } from "node:path";
import { beforeEach, describe, expect, it } from "vitest";
import { parse } from "yaml";
import { editedIn, readServer } from "@bring-me-model/runner";
import { USAGE } from "../src/cli.js";
import { opening } from "../src/opening.js";
import { complete, completionScript } from "../src/completion.js";
import { ENTER, ESC, machine, ONE, TWO } from "./machine.js";

let m: ReturnType<typeof machine>;
beforeEach(() => { m = machine(); });

describe("run", () => {
  it("shows the plan, asks once, then downloads, starts and lists it", async () => {
    const result = await m.cli("run", ONE, "--name", "chat", "--port", "8000", "--requests", "4");
    expect(result.err).toBe("");
    expect(result.code).toBe(0);
    expect(m.state.asked).toHaveLength(1);
    expect(m.state.asked[0]).toMatch(/Model +Qwen\/Qwen2\.5-7B-Instruct[^]*GPU +\d \(L40S\)[^]*Port +8000[^]*Answer +Yes/);
    expect(m.state.ran[0]).toMatch(/^hf download/);
    expect(m.state.ran[1]).toBe("docker compose up -d");
    expect(statSync(join(m.folder("chat"), ".env")).mode & 0o777).toBe(0o600);
    const key = /^API_KEY=(.+)$/m.exec(m.env("chat"))![1]!;
    expect(result.out + m.state.asked[0]).not.toContain(key);
    expect(readFileSync(join(m.folder("chat"), "bring-me-model.json"), "utf8")).not.toContain(key);
    expect((await m.cli("list")).out).toMatch(/chat +ready +Qwen\/Qwen2\.5-7B-Instruct +SGLang +\d +8000/);
    expect(JSON.parse((await m.cli("status", "chat", "--json")).out)[0]).toMatchObject({ state: "ready", port: 8000, servedName: "chat" });
  });

  it("accepts --model alone, takes its name from the model, and a free port and GPU", async () => {
    m.state.used = [40000, 11];
    m.state.ports.add(11502);
    expect((await m.cli("--model", ONE)).code).toBe(0);
    const [entry] = JSON.parse((await m.cli("list", "--json")).out);
    expect(entry).toMatchObject({ name: "qwen2-5-7b-instruct", gpuIds: [1], port: 11503 });
    const second = await m.cli("run", TWO);
    expect(second.err).toMatch(/No GPU is free\.\n.*GPU 0 are in use; GPU 1 is used by your deployment/);
  });

  it("makes an 8-bit copy first when SGLang cannot load the full weights in the memory given", async () => {
    // 14.2 GiB at 16 bits, about 8 at 8.
    const args = ["run", ONE, "--name", "chat", "--engine", "sglang", "--weights", "8", "--memory", "14", "--context", "4096", "--requests", "2"];
    const result = await m.cli(...args);
    expect(result.err).toBe("");
    expect(m.state.asked[0]).toMatch(/8-bit +a copy of this model is made once, after the download: \d\.\d GiB to \S+-FP8-copy/);
    expect(m.state.ran.map((line) => line.split(" ").slice(0, 2).join(" "))).toEqual(["hf download", "docker run", "docker compose"]);
    expect(m.state.ran[1]).toContain(`/make-8bit.py /models/${ONE} /models/${ONE}-FP8-copy`);
    expect((await m.cli("models")).out).toMatch(/FP8-copy[^]*chat/);
    // Not started without its copy.
    await m.cli("down", "chat");
    rmSync(join(m.state.home, "bring-me-model/models", `${ONE}-FP8-copy`), { recursive: true });
    expect((await m.cli("up", "chat")).err).toMatch(/8-bit copy of the model is not made yet/);
    // The full weights fit again: no copy, and its script goes.
    expect((await m.cli("change", "chat", "--memory", "30")).code).toBe(0);
    expect(readFileSync(join(m.folder("chat"), "compose.yaml"), "utf8")).toMatch(/--quantization=fp8/);
    expect(existsSync(join(m.folder("chat"), "make-8bit.py"))).toBe(false);
  });

  it("sets the parser found for the model, one that is named, or none, and forgets a name with its engine", async () => {
    const command = () => readFileSync(join(m.folder("chat"), "compose.yaml"), "utf8");
    await m.cli("run", ONE, "--name", "chat", "--engine", "sglang");
    expect(command()).toMatch(/--tool-call-parser=qwen/);
    expect(command()).not.toMatch(/deterministic/);
    await m.cli("change", "chat", "--tool-parser", "hermes", "--deterministic");
    expect(command()).toMatch(/--tool-call-parser=hermes[^]*--enable-deterministic-inference/);
    const wrong = await m.cli("change", "chat", "--tool-parser", "nonsense");
    expect(wrong.err).toMatch(/no tool parser named "nonsense"[^]*Use auto, none, or one of: /);
    await m.cli("change", "chat", "--engine", "vllm", "--tool-parser", "default", "--deterministic", "--no-deterministic");
    expect(command()).toMatch(/--tool-call-parser=hermes[^]*--enable-auto-tool-choice/);
    expect((await m.cli("change", "chat", "--tool-parser", "none")).code).toBe(0);
    expect(command()).not.toMatch(/tool/);
  });

  it("changes nothing on a dry run or a no", async () => {
    const dry = await m.cli("run", ONE, "--dry-run");
    expect(dry.code).toBe(0);
    expect(dry.out).toMatch(/Nothing was written or started/);
    m.state.answer = false;
    expect((await m.cli("run", ONE)).code).toBe(1);
    expect(m.state.ran).toEqual([]);
    expect(existsSync(join(m.state.home, "bring-me-model"))).toBe(false);
  });

  it("tells a dry run what is in the way", async () => {
    m.state.used = [40000, 40000];
    const dry = await m.cli("run", ONE, "--dry-run");
    expect(dry.code).toBe(1);
    expect(dry.out).toMatch(/Answer +Yes/);
    expect(dry.err).toMatch(/cannot be started now[^]*39\.1 GiB of GPU 0 are in use/);
  });

  it("refuses a missing or busy GPU, a used port, and options for another machine", async () => {
    m.state.used = [40000, 11];
    m.state.ports.add(8000);
    expect((await m.cli("run", ONE, "--gpu-id", "5")).err).toMatch(/no GPU 5/);
    expect((await m.cli("run", ONE, "--gpu-id", "0")).err).toMatch(/not free/);
    expect((await m.cli("run", ONE, "--port", "8000")).err).toMatch(/Port 8000 is already in use/);
    expect((await m.cli("run", ONE, "--gpu", "L40S")).err).toMatch(/does not take --gpu/);
    expect((await m.cli("run", ONE, "--name", "../x")).err).toMatch(/cannot be used/);
    expect(m.state.ran).toEqual([]);
  });

  it("lets a person choose from a short name, and never guesses for a script", async () => {
    const script = await m.cli("run", "qwen");
    expect(script.code).toBe(1);
    expect(script.err).toMatch(/Did you mean one of these\? Qwen/);
    m.state.replies.push(TWO);
    expect((await m.cli("run", "qwen", "--name", "chat")).code).toBe(0);
    expect(JSON.parse((await m.cli("list", "--json")).out)[0].model).toBe(TWO);
  });

  it("uses a name once, but goes on with a run that never started", async () => {
    expect((await m.cli("run", ONE, "--name", "chat")).code).toBe(0);
    expect((await m.cli("run", ONE, "--name", "chat")).err).toMatch(/already a deployment named chat/);
    await m.cli("down", "chat");
    expect((await m.cli("run", TWO, "--name", "chat")).err).toMatch(/already a deployment named chat/);
    expect((await m.cli("run", ONE, "--name", "chat")).code).toBe(0);
  });

  it("passes engine options on, and refuses those it sets itself", async () => {
    const result = await m.cli("run", ONE, "--name", "chat", "--yes", "--", "--log-level", "info", "--note=$HOME");
    expect(result.out).toMatch(/Not part of the estimate[^\n]*--log-level info/);
    const { command } = parse(readFileSync(join(m.folder("chat"), "compose.yaml"), "utf8")).services.inference;
    expect(command.slice(-3)).toEqual(["--log-level", "info", "--note=$$HOME"]);
    expect(m.state.asked).toEqual([]);
    expect((await m.cli("run", TWO, "--", "--api-key=x")).err).toMatch(/--api-key is already set/);
    expect((await m.cli("list", "--", "--x")).err).toMatch(/are for run/);
  });
});

describe("change and switch", () => {
  beforeEach(async () => { await m.cli("run", ONE, "--name", "chat", "--port", "8000", "--engine", "vllm", "--requests", "4"); m.state.ran.length = m.state.asked.length = 0; });

  it("changes settings, shows the difference and keeps the key", async () => {
    const before = m.env("chat");
    expect((await m.cli("change", "chat", "--context", "16k")).code).toBe(0);
    expect(m.state.asked[0]).toMatch(/max-model-len: 32768 -> 16384/);
    expect(m.state.ran.map((r) => r.split(" ").slice(0, 3).join(" "))).toEqual(["hf download " + ONE, "docker compose down", "docker compose up"]);
    expect(m.env("chat")).toContain(/^API_KEY=.+$/m.exec(before)![0]);
    expect(readFileSync(join(m.folder("chat"), "previous/.env"), "utf8")).toBe(before);
    expect((await m.cli("change", "chat", "--context", "16k")).out).toMatch(/Nothing would change/);
    expect((await m.cli("change", "chat")).err).toMatch(/Say what to change/);
    expect((await m.cli("change", "chat", "--context", "default")).code).toBe(0);
    expect(readFileSync(join(m.folder("chat"), "compose.yaml"), "utf8")).toContain("--max-model-len=32768\n");
  });

  it("switches the model with the same port, name and key", async () => {
    const key = /^API_KEY=.+$/m.exec(m.env("chat"))![0];
    expect((await m.cli("switch", "chat", TWO)).code).toBe(0);
    expect(JSON.parse((await m.cli("list", "--json")).out)[0]).toMatchObject({ name: "chat", model: TWO, port: 8000, servedName: "chat", state: "ready" });
    expect(m.env("chat")).toContain(key);
    expect(m.projects.size).toBe(1);
  });

  it("brings the old model back when the new one cannot start", async () => {
    const before = m.env("chat");
    m.state.broken = "coder";
    const result = await m.cli("switch", "chat", TWO);
    expect(result.code).toBe(1);
    expect(result.err).toMatch(/could not start[^]*The one before runs again/);
    expect(result.err).not.toMatch(/stop it until/);
    expect(m.env("chat")).toBe(before);
    expect(JSON.parse((await m.cli("list", "--json")).out)[0]).toMatchObject({ model: ONE, state: "ready" });
    expect(readdirSync(join(m.folder("chat"), ".."))).toEqual(["chat"]);
  });

  it("warns before it replaces edits, and leaves a stopped one stopped", async () => {
    writeFileSync(join(m.folder("chat"), ".env"), `${m.env("chat")}# mine\n`);
    await m.cli("stop", "chat");
    const result = await m.cli("change", "chat", "--context", "8k");
    expect(m.state.asked.at(-1)).toMatch(/edited \.env by hand/);
    expect(result.out).toMatch(/Changed\. Start it with/);
    expect(m.projects.size).toBe(0);
  });

  it("touches nothing when the new settings cannot work", async () => {
    const before = m.env("chat");
    const result = await m.cli("change", "chat", "--requests", "5000");
    expect(result.code).toBe(2);
    expect(result.err).toMatch(/chat was not touched/);
    expect(m.env("chat")).toBe(before);
    expect(m.state.ran).toEqual([]);
  });
});

describe("looking after them", () => {
  it("tries, removes, and deletes only unused models", async () => {
    await m.cli("run", ONE, "--name", "chat");
    expect((await m.cli("try", "chat", "Hello")).out).toMatch(/^Hi there\n\nFirst words after/);
    expect((await m.cli("models")).out).toMatch(/Qwen2\.5-7B-Instruct +0\.0 GiB +chat/);
    expect((await m.cli("models", "remove", ONE)).err).toMatch(/still used by chat/);
    expect((await m.cli("models", "remove", "../..")).code).toBe(1);
    expect((await m.cli("remove", "chat")).code).toBe(0);
    expect(existsSync(m.folder("chat"))).toBe(false);
    expect((await m.cli("models", "remove", ONE)).code).toBe(0);
    expect((await m.cli("models")).out).toMatch(/No models/);
    expect((await m.cli("logs", "chat")).err).toMatch(/no deployment named "chat"/);
  });

  it("lists one it cannot read beside the others", async () => {
    await m.cli("run", ONE, "--name", "chat");
    mkdirSync(m.folder("other"));
    writeFileSync(join(m.folder("other"), "compose.yaml"), "services: {}\n");
    expect((await m.cli("list")).out).toMatch(/chat +ready[^]*other +unreadable[^]*other: This folder was not made/);
  });

  it("shows GPUs, checks the machine and keeps settings", async () => {
    m.state.used = [40000, 11];
    await m.cli("run", ONE, "--name", "chat");
    expect((await m.cli("gpus")).out).toMatch(/0 +L40S +39\.1 of 48\.0 GiB +3% +something else\n1 +L40S .* chat/);
    expect((await m.cli("doctor", "--json")).out).toMatch(/"name": "GPU in Docker",\s+"ok": true/);
    expect((await m.cli("config", "port", "9000")).code).toBe(0);
    expect((await m.cli("config", "engine", "llamacpp")).err).toMatch(/must be sglang, vllm or best/);
    expect((await m.cli("config", "folder", "relative")).err).toMatch(/full path/);
    expect(JSON.parse((await m.cli("config", "--json")).out).port).toBe(9000);
    await m.cli("config", "port", "default");
    expect(JSON.parse((await m.cli("config", "--json")).out).port).toBe(11502);
  });
});

describe("guided mode", () => {
  // The first question after the model is its quantization.
  const LOAD = ["load", "qwen2.5", ENTER];
  const question = (start: string) => m.state.questions.findLast((q) => q.message.startsWith(start))!;

  it("loads a model with Enter at every question, asks nothing twice, and shows the command", async () => {
    m.state.replies.push(...LOAD, ENTER, ENTER, ENTER, "load", "leave");
    const result = await m.cli();
    expect(result.err).toBe("");
    expect(result.code).toBe(0);
    expect(m.state.questions.map((q) => q.message)).toEqual([
      "What would you like to do?", "Model (type to search Hugging Face):", "Quantization (less memory, but answers can be worse):", "GPU:", "Longest prompt and reply together, in tokens:",
      "Requests at the same time:", 'Load it as "qwen2-5-7b-instruct"?', "What would you like to do?",
    ]);
    expect(m.state.asked).toEqual([]);
    expect(result.out).toMatch(/Answer +Yes[^]*The same as: bring-me-model run Qwen\/Qwen2\.5-7B-Instruct --context 32768\n/);
    expect(question("Longest").choices[0]!.hint).toMatch(/with shorter requests: 2048 tokens in, 1024 out/);
    expect(result.out).toMatch(/qwen2-5-7b-instruct +Qwen2\.5-7B-Instruct +ready +port 11502/);
    expect(m.state.ran.map((c) => c.split(" ").slice(0, 3).join(" "))).toEqual(["hf download Qwen/Qwen2.5-7B-Instruct", "docker compose up"]);
  });

  it("asks for the quantization first, and loads with it", async () => {
    m.state.replies.push("load", "qwen2.5", "8", ENTER, ENTER, ENTER, "load", "leave");
    const result = await m.cli();
    expect(result.err).not.toMatch(/Error/);
    expect(question("Quantization").choices.map((c) => c.value)).toEqual(["16", "8"]);
    expect(question("Quantization").choices[1]!.hint).toMatch(/made by the engine/);
    expect(result.out).toMatch(/The same as: bring-me-model run \S+ --weights 8/);
    expect(readFileSync(join(m.folder("qwen2-5-7b-instruct"), "compose.yaml"), "utf8")).toMatch(/--quantization=fp8/);
  });

  it("asks for the context only, and tells regular requests from those that fill it", async () => {
    m.state.replies.push(...LOAD, ENTER, ENTER, ENTER, "cancel", "leave");
    const { out } = await m.cli();
    expect(m.state.questions.map((q) => q.message).join()).not.toMatch(/Used for|Tokens in/);
    expect(out).toMatch(/At once +About \d+ regular requests at once \(about 4,500 tokens each\), or \d+ that each fill 32K\./);
  });

  it("changes the model only when another one is chosen by its name", async () => {
    const ready = `${ONE}-AWQ`;
    m.state.found = [{ id: ready, downloads: 9, tags: ["safetensors", "4-bit", "awq"] }];
    m.state.replies.push("load", "qwen2.5", ready, ENTER, ENTER, ENTER, "cancel", "leave");
    const { out, err } = await m.cli();
    expect(err).toBe("");
    expect(question("Quantization").choices[2]).toMatchObject({ name: `Another model: ${ready}`, hint: "AWQ, 4-bit, ready-made" });
    expect(out).toMatch(new RegExp(`The model is now ${ready}[^]*Model +${ready}`));
  });

  it("checks another machine without asking anything of it", async () => {
    m.state.replies.push("elsewhere", "qwen2.5", "gpu", "NVIDIA H200", "2", "16384", "leave");
    const { out, err } = await m.cli();
    expect(err).toBe("");
    expect(out).toMatch(/plan \S+ --gpu H200 --gpu-count 2 --context 16384 --engine best\n[^]*Yes\./);
    expect(m.state.ran).toEqual([]);
  });

  it("sets up several models that share the GPUs", async () => {
    m.state.replies.push("several", "qwen2.5", "2", "coder", "2", "no", "files", "leave");
    const result = await m.cli();
    expect(result.err).not.toMatch(/Error/);
    expect(result.out).toMatch(/These models can run together|Tight\. They fit/);
    const made = readFileSync(join(m.state.home, "bring-me-model/deployments/together/compose.yaml"), "utf8");
    expect(made).toMatch(/11502:8000[^]*11503:8000/);
    expect(m.state.ran).toEqual([]);
  });

  it("says once what it is, and how to begin when nothing is loaded", async () => {
    m.state.replies.push(...LOAD, ENTER, ENTER, ENTER, "load", "leave");
    const { out } = await m.cli();
    expect(out.match(/BRING ME MODEL  \d+\.\d+\.\d+\nKnow if a model will run/g)).toHaveLength(1);
    expect(out.match(/Nothing is loaded yet/g)).toHaveLength(1);
  });

  it("sets each step apart, and says again only what has changed", async () => {
    m.state.replies.push("gpus", "gpus", ...LOAD, ENTER, ENTER, ENTER, "load", "leave");
    const { out } = await m.cli();
    expect(out.match(/^── See the GPUs ─+$/gm)).toHaveLength(2);
    expect(out.match(/^GPU 0 {2}L40S/gm)).toHaveLength(2);
    expect(out.match(/^── Now ─+$/gm)).toHaveLength(1);
  });

  it("ends each step with whether it worked", async () => {
    const marks = (out: string) => out.match(/^(✔ Done|✖ Failed|– Cancelled) .*$/gm);
    m.state.replies.push("gpus", "load", ESC, ...LOAD, ENTER, ENTER, ENTER, "load", "handle", "stop", "leave");
    const { out } = await m.cli();
    expect(marks(out)).toEqual(["✔ Done  See the GPUs", "– Cancelled  Load a model", "✔ Done  Load a model", "✔ Done  Logs, start, stop or remove"]);
    // Each is followed by a line across.
    expect(out.match(/^(✔|✖|–) .*\n━+$/gm)).toHaveLength(4);
    m.state.answer = false;
    m.state.replies.push("handle", "remove", "leave");
    expect(marks((await m.cli()).out)).toEqual(["– Cancelled  Logs, start, stop or remove"]);
    m.state.answer = true;
    m.state.ports.add(11502);
    m.state.replies.push("handle", "up", "leave");
    expect(marks((await m.cli()).out)).toEqual(["✖ Failed  Logs, start, stop or remove"]);
  });

  it("colours the line only where the terminal can, and fits its width", () => {
    const line = (columns: number, depth: number) => opening({ columns, depth }).split("\n")[1]!;
    const bare = (text: string) => text.replace(/\x1b\[[\d;]*m/g, "");
    expect(line(80, 1)).toBe("━".repeat(61));
    expect(line(40, 24)).toMatch(/^\x1b\[38;2;60;100;235m━.*\x1b\[38;2;245;160;90m━\x1b\[39m$/);
    expect(bare(line(40, 24))).toBe("━".repeat(39));
    expect(line(40, 8)).toContain("\x1b[38;5;");
    expect(opening()).not.toMatch(/━|\x1b/);
  });

  it("starts the help with it, prints the version, and leaves other commands plain", async () => {
    expect((await m.cli("--help")).out).toMatch(/^BRING ME MODEL[^]*Load a model and manage it, on this machine:/);
    expect((await m.cli("--version")).out).toMatch(/^\d+\.\d+\.\d+$/);
    expect((await m.cli("list")).out).not.toMatch(/BRING ME MODEL/);
  });

  it("offers a busy GPU only with its reason, and what fits with what it can take", async () => {
    m.state.used = [40000, 11];
    m.state.replies.push(...LOAD, "1", "8192", "people", "50", "20", "cancel", "leave");
    const result = await m.cli();
    expect(result.err).toBe("");
    expect(question("GPU").choices[1]).toMatchObject({ name: "GPU 0", disabled: "39.1 GiB of GPU 0 are in use" });
    expect(question("Longest").choices.map((c) => c.name)).toEqual(["4K", "8K", "16K", "32K", "Another length"]);
    expect(question("Longest").choices[0]!.hint).toMatch(/shorter/);
    expect(question("Longest").choices[1]!.hint).toMatch(/^about \d+ at once$/);
    expect(question("Requests").choices[0]!.hint).toMatch(/^it can take about \d+ at once$/);
    expect(result.out).toMatch(/GPU +1 \(L40S\)[^]*10 active users/);
    expect(result.out).toContain("Cancelled. Nothing was done.");
    expect(m.projects.size + m.state.ran.length).toBe(0);
  });

  it("goes back with Esc, and changes one answer at the end without asking the rest", async () => {
    m.state.replies.push(...LOAD, ENTER, ENTER, ESC, "16384", "4", "change", "Port", "8000", "change", "Name", "chat", "change", "API key", "none", "load", ESC);
    const result = await m.cli();
    expect(result.err).toBe("");
    expect(result.out).toContain("run Qwen/Qwen2.5-7B-Instruct --context 16384 --requests 4 --port 8000 --name chat --api-key none");
    expect(JSON.parse((await m.cli("list", "--json")).out)[0]).toMatchObject({ name: "chat", port: 8000 });
    expect(m.env("chat")).not.toMatch(/^API_KEY=./m);
  });

  it("takes a context, a key and parsers of your own", async () => {
    m.state.replies.push(...LOAD, ENTER, "other", "20k", "4", "change", "API key", "env", "short", "env", "my-own-key-1",
      "change", "Tool calls and thinking", "reasoning", "qwen3", "change", "Tool calls and thinking", "same", "load", ESC);
    const result = await m.cli();
    expect(result.err).toBe("");
    expect(result.out).toMatch(/That key cannot be used/);
    expect(result.out).toMatch(/Replies +tool calls read as qwen, thoughts kept apart as qwen3, same answer every time/);
    const [name] = readdirSync(join(m.state.home, "bring-me-model/deployments"));
    expect(m.env(name!)).toBe("API_KEY=my-own-key-1\n");
    expect(result.out).not.toContain("my-own-key-1");
    expect(readFileSync(join(m.folder(name!), "compose.yaml"), "utf8")).toMatch(/--context-length=20480[^]*--tool-call-parser=qwen[^]*--reasoning-parser=qwen3[^]*--enable-deterministic-inference/);
  });

  it("still shows the plan and writes the files when no GPU is free", async () => {
    m.state.used = [40000, 40000];
    m.state.replies.push(...LOAD, ENTER, ENTER, "files", "leave");
    const result = await m.cli();
    expect(result.err).toBe("");
    expect(result.out).toMatch(/No GPU is free now: 39\.1 GiB of GPU 0/);
    expect(question("Load it as").choices[0]!.disabled).toMatch(/^not now: 39\.1 GiB/);
    expect(result.out).toMatch(/--no-start\n[^]*Nothing was started\. In the way now/);
    expect(m.state.ran).toEqual([]);
    expect(existsSync(join(m.folder("qwen2-5-7b-instruct"), "compose.yaml"))).toBe(true);
    m.state.used = [11, 11];
    await m.cli("download", "qwen2-5-7b-instruct");
    expect((await m.cli("up", "qwen2-5-7b-instruct")).code).toBe(0);
  });

  it("gives a second one of the same model another name", async () => {
    await m.cli("run", ONE);
    m.state.replies.push(...LOAD, ENTER, ENTER, ENTER, "load", "leave");
    expect((await m.cli()).err).toBe("");
    expect([...m.projects.values()].map((p) => p.folder.split("/").at(-1))).toEqual(["qwen2-5-7b-instruct", "qwen2-5-7b-instruct-2"]);
  });

  it("tries, changes, switches and stops what is loaded", async () => {
    await m.cli("run", ONE, "--name", "chat", "--requests", "4");
    const key = /^API_KEY=(.+)$/m.exec(m.env("chat"))![1];
    m.state.asked.length = 0;
    m.state.replies.push("try", "It's me", "", "change", "change", "Context length", "8192", "Requests at once", "none", "go", "change", "switch", "coder", "handle", "stop", "leave");
    const result = await m.cli();
    expect(result.err).toBe("");
    expect(result.out).toContain("try chat 'It'\\''s me'");
    expect(result.out).toMatch(/Hi there/);
    expect(result.out).toMatch(/change chat (--context 8192 --requests default|--requests default --context 8192)\n/);
    expect(result.out).toContain("switch chat Qwen/Qwen2.5-7B-");
    expect(m.state.asked).toHaveLength(3);
    expect(m.env("chat")).toContain(key);
    expect(JSON.parse((await m.cli("list", "--json")).out)[0]).toMatchObject({ name: "chat", state: "stopped" });
  });

  it("passes engine options on when they are asked for at the end", async () => {
    m.state.replies.push(...LOAD, ENTER, ENTER, ENTER, "change", "Engine options", "max-running", "16", "change", "Engine options", "extra", "--log-level debug", "load", "leave");
    const result = await m.cli();
    expect(result.err).toBe("");
    expect(result.out).toMatch(/--max-running 16 -- --log-level debug\n/);
    expect(parse(readFileSync(join(m.folder("qwen2-5-7b-instruct"), "compose.yaml"), "utf8")).services.inference.command.slice(-2)).toEqual(["--log-level", "debug"]);
  });

  it("shows an error and goes on, and Ctrl+C leaves", async () => {
    m.state.replies.push("doctor", "models");
    const result = await m.cli();
    expect(result.code).toBe(130);
    expect(result.out).toMatch(/No models in[^]*The same as|The same as[^]*No models in/);
    expect((await m.cli("run", ONE, "--no-start")).out).toMatch(/Nothing was started/);
  });
});

describe("a running model", () => {
  it("gives what an app needs, and the key only when asked for it", async () => {
    await m.cli("run", ONE, "--name", "chat");
    const key = /^API_KEY=(.+)$/m.exec(m.env("chat"))![1]!;
    const { out } = await m.cli("connect", "chat");
    expect(out).toMatch(/BASE_URL=http:\/\/\S+:11502\/v1\nPORT=11502\nMODEL=chat\nAPI_KEY=\(hidden[^]*base_url="http:\/\/\S+:11502\/v1"/);
    expect(out + (await m.cli("connect", "chat", "--json")).out).not.toContain(key);
    expect((await m.cli("connect", "chat", "--show-key")).out).toContain(`API_KEY=${key}`);
  });

  it("gets another key, and keeps every other setting and edit", async () => {
    await m.cli("run", ONE, "--name", "chat");
    const before = m.env("chat");
    const file = join(m.folder("chat"), "compose.yaml");
    writeFileSync(file, `${readFileSync(file, "utf8")}# mine\n`);
    m.state.sent.length = m.state.ran.length = m.state.asked.length = 0;
    expect((await m.cli("change", "chat", "--api-key", "generate")).code).toBe(0);
    expect(m.env("chat")).toMatch(/^API_KEY=.{8,}/m);
    expect(m.env("chat")).not.toBe(before);
    expect(readFileSync(file, "utf8")).toMatch(/# mine\n$/);
    expect(m.state.ran).toEqual(["docker compose up -d --force-recreate"]);
    expect(m.state.asked[0]).toMatch(/Applications that use the old key stop working/);
    // Only the edit made by hand counts as one.
    expect(editedIn(m.folder("chat"))).toEqual(["compose.yaml"]);
    m.state.replies.push("handle", "key", "own", "my-own-key-1", "leave");
    expect((await m.cli()).out).not.toContain("my-own-key-1");
    expect(m.env("chat")).toContain("API_KEY=my-own-key-1");
    m.state.answer = false;
    expect((await m.cli("change", "chat", "--api-key", "generate")).code).toBe(1);
    expect(m.env("chat")).toContain("my-own-key-1");
  });

  it("tells its live numbers without a prompt", async () => {
    await m.cli("run", ONE, "--name", "chat");
    m.state.sent.length = 0;
    expect((await m.cli("stats", "chat")).out).toMatch(/Running +3\n +Waiting +1\n +Speed +120 tokens\/s/);
    expect(m.state.sent.every((s) => /\/metrics /.test(s))).toBe(true);
    m.state.metrics = "nothing_known 1";
    expect((await m.cli("stats", "chat")).err).toMatch(/no live numbers/);
  });
});

describe("raising an issue", () => {
  it("keeps the last error, shows all that is sent, and holds nothing private", async () => {
    await m.cli("run", ONE, "--name", "chat", "--no-start");
    m.state.broken = "chat";
    await m.cli("download", "chat");
    const failed = await m.cli("up", "chat");
    expect(failed.err).toMatch(/bring-me-model issue/);
    m.state.replies.push("yes", `It stops. My folder is ${m.state.home}/x and 10.1.2.3`, "yes", "go");
    const { out, code } = await m.cli("issue");
    expect(code).toBe(0);
    expect(out).toMatch(/SERVER-MEMORY[^]*- Model: Qwen\/Qwen2\.5-7B-Instruct[^]*- GPU: NVIDIA L40S[^]*End of the log[^]*https:\/\/github\.com\/Minato3000\/bring-me-model\/issues\/new\?title=/);
    const key = /^API_KEY=(.+)$/m.exec(m.env("chat"))![1]!;
    for (const secret of [key, m.state.home, "10.1.2.3"]) expect(decodeURIComponent(out)).not.toContain(secret);
  });

  it("says nothing of it when something was mistyped", async () => {
    expect((await m.cli("run", ONE, "--context", "x")).err).not.toMatch(/issue/);
    const { out } = await m.cli("issue", "Please add dark mode", "--yes");
    expect(out).toMatch(/^\nPlease add dark mode\n/);
    expect(out).toMatch(/issues\/new\?title=Please%20add%20dark%20mode&body=/);
  });
});

describe("servers made without bring-me-model", () => {
  const other = (patch: Record<string, unknown> = {}, status = "running") => ({
    Id: "f00d", Name: "/their_s", Path: "/bin/bash", RestartCount: 0,
    Args: ["-c", 'exec python3 -m sglang.launch_server --model-path /models/big --served-model-name "big" --port 8000 --context-length 4096 --api-key ${THEIR_KEY}'],
    State: { Status: status, ExitCode: 0, Health: { Status: "healthy" } },
    Config: { Env: ["THEIR_KEY=sk-other-secret"], Labels: { "com.docker.compose.project.working_dir": "/srv/theirs" } },
    HostConfig: { NetworkMode: "bridge", DeviceRequests: [{ DeviceIDs: ["1"] }], PortBindings: { "8000/tcp": [{ HostIp: "", HostPort: "11651" }] } },
    NetworkSettings: { Ports: { "8000/tcp": [{ HostIp: "0.0.0.0", HostPort: "11651" }] } }, ...patch,
  });

  it("lists them beside its own and never shows their key", async () => {
    await m.cli("run", ONE, "--name", "chat", "--gpu-id", "0");
    m.state.others.push(other(), other({ Id: "beef", Name: "/borrowed", Path: "python3", Args: ["ocr.py"] }));
    const list = await m.cli("list");
    expect(list.out).toMatch(/chat +ready[^\n]*bring-me-model\ntheir_s +ready +\/models\/big +SGLang +1 +11651 +something else$/);
    const all = [list, await m.cli("list", "--json"), await m.cli("status", "their_s", "--json"), await m.cli("status", "their_s"), await m.cli("logs", "their_s")];
    expect(all.map((r) => r.code)).toEqual([0, 0, 0, 0, 0]);
    expect(all.map((r) => r.out + r.err).join()).not.toContain("sk-other-secret");
    expect((await m.cli("gpus")).out).toMatch(/1 +L40S .* their_s/);
    expect((await m.cli("connect", "their_s")).out).toMatch(/MODEL=big\nAPI_KEY=\(ask whoever/);
    expect((await m.cli("connect", "their_s", "--show-key")).err).toMatch(/is not shown/);
  });

  it("sends a prompt with the name that server gives, and its key", async () => {
    m.state.others.push(other());
    const result = await m.cli("try", "their_s", "Hello");
    expect(result.err).toBe("");
    expect(result.out).toContain("Hi there");
    expect(m.state.sent.at(-1)).toMatch(/127\.0\.0\.1:11651\/v1\/chat\/completions Bearer sk-other-secret .*"model":"their-model"/);
  });

  it("asks with a warning before it stops or starts one, and never deletes or changes it", async () => {
    m.state.others.push(other());
    expect((await m.cli("stop", "their_s")).code).toBe(0);
    expect(m.state.asked[0]).toMatch(/NOT made by Bring Me Model[^]*cut off\.\n +docker stop their_s/);
    expect(m.state.ran).toEqual(["docker stop their_s"]);
    m.state.answer = false;
    expect((await m.cli("restart", "their_s")).code).toBe(1);
    for (const command of [["remove"], ["down"], ["change"], ["benchmark"], ["download"]]) {
      const result = await m.cli(command[0]!, "their_s", ...(command[0] === "change" ? ["--context", "8k"] : []));
      expect(result.code).toBe(1);
      expect(result.err).toMatch(/not made by Bring Me Model/);
    }
    expect(m.state.ran).toHaveLength(1);
    m.state.others[0] = other({ NetworkSettings: { Ports: {} } }, "exited");
    m.state.answer = true;
    m.state.used = [11, 40000];
    expect((await m.cli("up", "their_s")).err).toMatch(/GPU 1 is already in use/);
    m.state.used = [11, 11];
    expect((await m.cli("up", "their_s")).out).toMatch(/their_s is ready after 0 seconds, on port 11651/);
  });

  it("reads vLLM and llama.cpp servers, and what does not say much", () => {
    const vllm = readServer(other({ Path: "vllm", Args: ["serve", "Qwen/Qwen3-8B", "--max-model-len=8192"] }) as never)!;
    expect(vllm).toMatchObject({ engine: "vllm", model: "Qwen/Qwen3-8B", servedName: "Qwen/Qwen3-8B", contextLength: 8192, port: 11651, apiKey: null });
    const llama = readServer(other({
      Path: "/app/llama-server", Args: ["-m", "/m/a.gguf", "-c", "8192", "-np", "4"], Config: { Env: ["NVIDIA_VISIBLE_DEVICES=all"], Labels: null },
      HostConfig: { NetworkMode: "host", DeviceRequests: null, PortBindings: null }, NetworkSettings: { Ports: null },
    }) as never)!;
    expect(llama).toMatchObject({ engine: "llamacpp", model: "/m/a.gguf", contextLength: 2048, port: 8080, gpuIds: [] });
    expect(readServer(other({ Path: "python3", Args: ["-m", "sglang.launch_server"] }) as never)).toMatchObject({ model: null, servedName: null, port: null });
  });

  it("offers them in the guided mode, except for changing", async () => {
    m.state.others.push(other());
    m.state.replies.push("handle", "stop", "leave");
    const result = await m.cli();
    expect(result.err).toBe("");
    expect(m.state.questions[0]!.choices.find((c) => c.value === "change")!.disabled).toMatch(/none was made/);
    expect(m.state.questions[1]!.choices.find((c) => c.value === "remove")!.disabled).toMatch(/not made by/);
    expect(m.state.ran).toEqual(["docker stop their_s"]);
  });
});

describe("a model that needs a Hugging Face key", () => {
  it("asks for the key, again when it is refused, and shows and stores it nowhere", async () => {
    m.state.locked = "hf_right";
    m.state.replies.push("hf_wrong", "hf_right");
    const result = await m.cli("run", ONE, "--name", "chat");
    expect(result.err).toBe("");
    expect(result.code).toBe(0);
    expect(result.out).toMatch(/is locked\.[^\n]*Accept them at huggingface\.co[^]*did not accept your key/);
    const kept = readdirSync(m.folder("chat"), { recursive: true, withFileTypes: true }).filter((f) => f.isFile()).map((f) => readFileSync(join(f.parentPath, f.name), "utf8")).join();
    expect(result.out + m.state.asked.join() + kept).not.toMatch(/hf_(right|wrong)/);
  });

  it("does not ask a script, and gives up when nothing is typed", async () => {
    m.state.locked = "hf_right";
    m.state.replies.push(ESC);
    expect((await m.cli("run", ONE, "--yes")).err).toMatch(/is locked/);
    expect(m.state.replies).toEqual([ESC]);
    expect((await m.cli("run", ONE)).err).toMatch(/is locked/);
  });
});

describe("Tab completion", () => {
  const tab = (...words: string[]) => complete(words, { HOME: m.state.home });

  it("offers commands, names, models, options and values", async () => {
    await m.cli("run", ONE, "--name", "chat");
    expect(tab("re")).toEqual(["restart", "remove"]);
    expect(tab("logs", "")).toEqual(["chat"]);
    expect(tab("switch", "chat", "qwen/qwen2.5-7b-i")).toContain(ONE);
    expect(tab("models", "remove", "")).toEqual([ONE]);
    expect(tab("run", ONE, "--context", "1")).toEqual(["16k", "128k"]);
    expect(tab("--model", ONE, "--po")).toEqual(["--port"]);
    expect(tab("run", "--port", "80", "--gpu-")).toEqual(["--gpu-id"]);
    expect(tab("run", "x", "--", "")).toEqual([]);
    expect(tab("plan", "x", "--specs", "")).toEqual([]);
    expect((await m.cli("__complete", "logs", "c")).out).toBe("chat");
  });

  it("knows every command that the help names", () => {
    const named = [...USAGE.matchAll(/^ +bring-me-model ([a-z][a-z|-]*)/gm)].flatMap((x) => x[1]!.split("|"));
    expect(new Set(named).size).toBeGreaterThan(20);
    expect(named.filter((name) => !tab("").includes(name))).toEqual([]);
    expect(() => completionScript("tcsh")).toThrow(/completion bash, completion zsh/);
    for (const shell of ["bash", "zsh", "fish"]) expect(completionScript(shell)).toContain("bring-me-model __complete");
  });
});

describe("an amount of GPU memory", () => {
  it("lets two models share a GPU, and refuses when too little is free", async () => {
    expect((await m.cli("run", ONE, "--name", "a", "--gpu-id", "0", "--memory", "24", "--context", "8k")).err).toBe("");
    expect(m.state.asked[0]).toMatch(/Memory +24\.0 GiB; the rest is left to others/);
    m.state.used[0] = 24000;
    // Without an amount a GPU has to be idle.
    expect((await m.cli("run", TWO, "--name", "b", "--gpu-id", "0")).err).toMatch(/not free/);
    expect((await m.cli("run", TWO, "--name", "b", "--gpu-id", "0", "--memory", "60%")).err).toMatch(/GPU 0 has 24\.0 GiB free, and 28\.8 GiB are asked for/);
    expect((await m.cli("run", TWO, "--name", "b", "--gpu-id", "0", "--memory", "45%", "--context", "8k")).err).toBe("");
    const all = JSON.parse((await m.cli("list", "--json")).out);
    expect(all.map((o: any) => [o.name, o.gpuIds, o.memoryMiB])).toEqual([["a", [0], 24576], ["b", [0], 22113]]);
    // Starting again looks at the memory too.
    await m.cli("stop", "b", "--yes");
    m.state.used[0] = 40000;
    expect((await m.cli("up", "b", "--yes")).err).toMatch(/too little free memory/);
  });

  it("counts what a neighbour that is still loading was promised", async () => {
    await m.cli("run", ONE, "--name", "a", "--gpu-id", "0", "--memory", "30", "--context", "8k");
    expect((await m.cli("run", TWO, "--name", "b", "--gpu-id", "0", "--memory", "24")).err).toMatch(/18\.0 GiB free/);
  });

  it("changes the amount in place, and explains one that is too small", async () => {
    await m.cli("run", ONE, "--name", "a", "--gpu-id", "0", "--memory", "24", "--context", "8k");
    m.state.used[0] = 24000;
    expect((await m.cli("change", "a", "--memory", "22")).err).toBe("");
    expect(readFileSync(join(m.folder("a"), "compose.yaml"), "utf8")).toMatch(/--mem-fraction-static=0\.8/);
    expect((await m.cli("run", TWO, "--name", "b", "--gpu-id", "0", "--memory", "10")).out).toMatch(/10 GiB are too little: the weights take about 14 GiB[^]*Give it at least 21 GiB/);
    expect((await m.cli("run", TWO, "--name", "b", "--memory", "much")).err).toMatch(/--memory 26 or --memory 55%/);
  });
});

describe("the two folders and the scripts", () => {
  it("keeps models and files apart when asked", async () => {
    const [models, files] = [join(m.state.home, "weights"), join(m.state.home, "deploy")];
    await m.cli("config", "models", models);
    await m.cli("config", "files", files);
    expect((await m.cli("run", ONE, "--name", "chat")).err).toBe("");
    expect(existsSync(join(models, ONE, "config.json"))).toBe(true);
    expect(readdirSync(join(files, "chat")).sort()).toEqual([".env", "bring-me-model.json", "commands.txt", "compose.yaml", "start.sh", "stop.sh"]);
    expect(statSync(join(files, "chat/start.sh")).mode & 0o111).not.toBe(0);
    expect(readFileSync(join(files, "chat/stop.sh"), "utf8")).toMatch(/docker compose stop/);
  });
});

describe("the line after a direct command", () => {
  const colour = (argv: string[], code = 0) => closing(argv, code, { columns: 40, depth: 24 })?.match(/^\x1b\[(\d+)m━{39}\x1b\[39m$/)?.[1];

  it("is green, red or yellow, by how the command ended", () => {
    expect([colour(["gpus"]), colour(["run", "a/b"], 1), colour(["plan", "a/b"], 2), colour(["doctor"], 1), colour(["run", "a/b"], 130)]).toEqual(["32", "31", "33", "33", "33"]);
  });

  it("stays out of the guided mode, files and output for programs", () => {
    expect([[], ["list", "--json"], ["--version"], ["completion", "bash"], ["probe"]].map((argv) => colour(argv))).toEqual(Array(5).fill(undefined));
    expect(closing(["gpus"], 0)).toBeUndefined();
    expect(colour(["run", "a/b", "--", "--json"])).toBe("32");
  });
});
