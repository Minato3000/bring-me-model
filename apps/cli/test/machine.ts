import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll } from "vitest";
import { parse } from "yaml";
import type { System } from "@bring-me-model/runner";
import { run } from "../src/cli.js";
import type { Choice, Prompts } from "../src/prompts.js";

const base = fileURLToPath(new URL("../../../workspace/", import.meta.url));
mkdirSync(base, { recursive: true });
export const dir = mkdtempSync(join(base, "manage-test-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const info = {
  sha: "a09a35458c702b33eeacc393d103063234e8bc28", gated: false,
  safetensors: { parameters: { BF16: 7615616512 }, totalFileSize: 15231299640 },
  siblings: [{ rfilename: "config.json" }, { rfilename: "tokenizer_config.json" }, { rfilename: "model-00001-of-00004.safetensors" }],
};
const config = {
  architectures: ["Qwen2ForCausalLM"], num_hidden_layers: 28, num_attention_heads: 28, num_key_value_heads: 4, hidden_size: 3584, vocab_size: 152064, max_position_embeddings: 32768,
};
export const ONE = "Qwen/Qwen2.5-7B-Instruct";
export const TWO = "Qwen/Qwen2.5-7B-Coder";
const hit = (id: string) => ({ id, downloads: 5, tags: ["license:apache-2.0"], pipeline_tag: "text-generation", siblings: info.siblings, config });

export const ENTER = "<enter>";
export const ESC = "<esc>";

/** Answers questions in order: a choice's value, ENTER for the one offered, or ESC. With none left it is Ctrl+C. */
function person(state: { replies: string[]; questions: { message: string; choices: Choice[] }[] }): Prompts {
  const reply = (message: string) => {
    if (!state.replies.length) throw Object.assign(new Error(message), { name: "ExitPromptError" });
    return state.replies.shift()!;
  };
  const choose = (message: string, choices: Choice[], text: string) => {
    const choice = choices.find((c) => c.value === text);
    if (!choice || choice.disabled) throw new Error(`"${text}" cannot be chosen at "${message}": ${choice?.disabled ?? choices.map((c) => c.value).join(", ")}`);
    return choice.value;
  };
  return {
    async pick(message, choices, start) {
      state.questions.push({ message, choices });
      const text = reply(message);
      if (text === ESC) return undefined;
      const offered = choices.find((c) => c.value === start && !c.disabled) ?? choices.find((c) => !c.disabled)!;
      return choose(message, choices, text === ENTER ? offered.value : text) as never;
    },
    async find(message, source) {
      const text = reply(message);
      if (text === ESC) return undefined;
      const choices = await source(text, new AbortController().signal);
      state.questions.push({ message, choices });
      return choose(message, choices, choices.find((c) => !c.disabled)!.value);
    },
    async secret(message) {
      const text = reply(message);
      return text === ESC ? undefined : text;
    },
    async type(message, { start, check } = {}) {
      state.questions.push({ message, choices: [] });
      const text = reply(message);
      if (text === ESC) return undefined;
      const value = text === ENTER ? start ?? "" : text;
      const fine = check?.(value) ?? true;
      if (fine !== true) throw new Error(`${message} ${fine}`);
      return value;
    },
  };
}

/** A machine with two L40S and a Docker that remembers what runs. */
export function machine() {
  const projects = new Map<string, { folder: string; running: boolean }>();
  const state = { used: [11, 11], /** Memory of a deployment's program, by its folder's name. */ holds: [] as { name: string; gpu: number; mib: number }[], ran: [] as string[], asked: [] as string[], answer: true, broken: "", ports: new Set<number>(), replies: [] as string[], questions: [] as { message: string; choices: Choice[] }[], others: [] as Record<string, any>[], locked: "", /** Quantized versions on Hugging Face. */ found: [] as object[], metrics: 'sglang:num_running_reqs{a="b"} 3.0\nsglang:num_queue_reqs{a="b"} 1.0\nsglang:gen_throughput{a="b"} 120.0\n', sent: [] as string[], home: mkdtempSync(join(dir, "home-")) };
  const compose = (cwd: string) => {
    const env = Object.fromEntries([...readFileSync(join(cwd, ".env"), "utf8").matchAll(/^(\w+)=(.*)$/gm)].map((m) => [m[1], m[2]]));
    return parse(readFileSync(join(cwd, "compose.yaml"), "utf8").replace(/\$\{(\w+)[^}]*\}/g, (_, name) => env[name] ?? ""));
  };
  const system: System = {
    capture: async (program, args, cwd) => {
      const text = args.join(" ");
      if (text.startsWith("ps -a --no-trunc")) return state.others.map((c) => `${c.Id}|"${[c.Path, ...c.Args].join(" ")}"`).join("\n");
      if (args[0] === "inspect" && args[1] !== "--format") return JSON.stringify(state.others.filter((c) => args.includes(c.Id)));
      if (args[0] === "inspect" && state.others.some((c) => c.Name === `/${args.at(-1)}`)) return text.includes("Status") ? "running|0" : "0";
      const id = (i: number) => String(i).padStart(64, "a");
      if (program === "sh") return state.holds.map((_, i) => `${100 + i} 0::/system.slice/docker-${id(i)}.scope`).join("\n");
      if (text.startsWith("ps --no-trunc")) return state.holds.map((h, i) => `${id(i)}|${h.name}|${[...projects.values()].find((p) => p.folder.endsWith(`/${h.name}`))?.folder ?? ""}|inference`).join("\n");
      if (args[0] === "logs") return "Loaded with sk-other-secret";
      if (program === "nvidia-smi") {
        if (text.includes("compute-apps")) return state.holds.map((h, i) => `GPU-${h.gpu}, ${100 + i}, ${h.mib}, python3`).join("\n");
        return state.used.map((used, i) => (text.includes("uuid") ? `${i}, NVIDIA L40S, ${used}, 49140, 3, GPU-${i}` : `${i}, ${used}`)).join("\n");
      }
      if (text.startsWith("compose config")) {
        const doc = compose(cwd!);
        const [port] = doc.services.inference.ports[0].split(":");
        return JSON.stringify({ ...doc, services: { inference: { ...doc.services.inference, ports: [{ published: port }], volumes: [{ target: "/models", source: doc.services.inference.volumes[0].split(":")[0] }] } } });
      }
      if (text.startsWith("compose ls")) return JSON.stringify([...projects].map(([Name, p]) => ({ Name, Status: p.running ? "running(1)" : "exited(1)", ConfigFiles: join(p.folder, "compose.yaml") })));
      if (text.startsWith("compose ps")) return projects.has(compose(cwd!).name) ? "abc" : "";
      if (args[0] === "inspect") {
        const name = compose(cwd!).name;
        return `inference|${state.broken && name.includes(state.broken) ? "restarting" : projects.get(name)!.running ? "running" : "exited"}|0\n`;
      }
      if (text.startsWith("compose logs")) return "torch.OutOfMemoryError: CUDA out of memory";
      if (text.includes("Runtimes")) return '{"nvidia":{}}';
      if (text.includes("DockerRootDir")) return dir;
      return "2.40.0";
    },
    stream: async (program, args, cwd) => {
      state.ran.push([program, ...args].join(" "));
      if (program === "hf") {
        const folder = args[args.indexOf("--local-dir") + 1]!;
        mkdirSync(folder, { recursive: true });
        writeFileSync(join(folder, "config.json"), "{}");
        return;
      }
      // The 8-bit copy: its folder is the second last argument, as the container sees it.
      if (args[0] === "run") {
        const folder = args.at(-2)!.replace("/models", args.find((a) => a.endsWith(":/models"))!.replace(/:\/models$/, ""));
        mkdirSync(folder, { recursive: true });
        writeFileSync(join(folder, "config.json"), "{}");
        return;
      }
      if (args[0] !== "compose") return;
      const { name } = compose(cwd!);
      if (args[1] === "up") projects.set(name, { folder: cwd!, running: true });
      if (args[1] === "stop") projects.get(name)!.running = false;
      if (args[1] === "down") projects.delete(name);
    },
    portFree: async (port) => !state.ports.has(port),
    healthy: async () => true,
    wait: async () => {},
  };
  const probe = () => JSON.stringify({
        schemaVersion: 1, os: "Linux", gpus: state.used.map((used, index) => ({ index, name: "NVIDIA L40S", memoryTotalMiB: 49140, memoryFreeMiB: 48643 - used, driverVersion: "550.1" })),
        diskFreeMiB: 400000, dockerVersion: "29", composeVersion: "5", nvidiaContainerToolkit: true,
      });
  const hub = (env: Record<string, string | undefined>) => (async (url: string, init?: RequestInit) => {
        state.sent.push(`${url} ${(init?.headers as Record<string, string>)?.Authorization ?? ""} ${init?.body ?? ""}`);
        if (state.locked && String(url).includes("/resolve/") && env.HF_TOKEN !== state.locked) return new Response("", { status: 403 });
        if (String(url).endsWith("/tokenizer_config.json")) return Response.json({ chat_template: 'return <tool_call>{"name": .., "arguments": ..}</tool_call>' });
        if (String(url).endsWith("/metrics")) return new Response(state.metrics);
        if (String(url).includes("base_model")) return Response.json(state.found);
        if (String(url).endsWith("/v1/models")) return Response.json({ data: [{ id: "their-model" }] });
        if (String(url).includes("/v1/")) return new Response('data: {"choices":[{"delta":{"content":"Hi "}}]}\ndata: {"choices":[{"delta":{"content":"there"}}]}\ndata: {"choices":[],"usage":{"completion_tokens":2}}\ndata: [DONE]\n');
        return Response.json(url.includes("/api/models?") ? [hit(ONE), hit(TWO)] : url.includes("/api/models/") ? info : config);
      }) as typeof fetch;
  const cli = async (...args: string[]) => {
    const out: string[] = [];
    const err: string[] = [];
    const env: Record<string, string> = { HOME: state.home };
    const code = await run(args, {
      out: (l) => out.push(l), err: (l) => err.push(l), env, system,
      confirm: async (message) => (state.asked.push(message), state.answer),
      prompts: state.replies.length ? person(state) : undefined,
      probe, fetch: hub(env),
    });
    return { code, out: out.join("\n"), err: err.join("\n") };
  };
  const folder = (name: string) => join(state.home, "bring-me-model/deployments", name);
  return { ...state, state, system, probe, hub, cli, folder, projects, env: (name: string) => readFileSync(join(folder(name), ".env"), "utf8") };
}
