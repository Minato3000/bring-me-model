import { existsSync, readFileSync, rmSync } from "node:fs";
import { homedir } from "node:os";
import { isAbsolute, join, resolve } from "node:path";
import {
  accessText, addressOf, capacityOf, contextChoices, copyName, countsText, DEFAULT_TARGETS, quantizations, weightBits, ENGINE_NAMES, issueLink, issueOf, kindOf, memoryNeeds, parserChoice, parserChoices, parserFor, parserText, newApiKey, parseSpecs, presetSpecs, sampleCode, worthTelling, memoryParts, ModelError, planCapacity, Problem, problemOf, rankSettings, requestsOf, searchModels,
  type FitOptions, type GpuTable, type MachineSpecs, type ModelInfo, type Parallel, type Quantization,
} from "@bring-me-model/core";
import {
  accessOf, actOnServer, allServers, changeKey, checkMachine, deploymentNames, editedIn, findFolder, findServer, folderOf, freeBytes, freePort, gpuStates, isUp, launch, loadDeployment, openStore, overviewOf, overviews, readLive, speedOf,
  portsInStore, readFiles, readRequest, removeDeployment, removeModel, replace, runAction, saveConfig, sizeOfFolder, storedModels, tryModel, tryOther, writeFiles,
  type Context, type Live, type Overview, type Server, type Store, type System,
} from "@bring-me-model/runner";
import { data, hub, memoryOf, needs, presets, readModel, type Io, type Values } from "../../cli/src/common.js";
import { freeName, merge, prepareChange, prepareRun, roomHere } from "../../cli/src/manage.js";
import { deploymentFacts, endOfLog, machineFacts, privateNames } from "../../cli/src/issue.js";
import type { Answer, Calls, Checked, Event, FileRow, Folders, Form, Found, GpuRow, Review, Row, Settings } from "./messages.js";

/** What each file is for. The others are the application's own notes. */
const ABOUT: Record<string, string> = {
  "compose.yaml": "What Docker runs: engine, GPU, port and settings",
  ".env": "The API key",
  "commands.txt": "The same steps as commands",
  "make-8bit.py": "Makes the 8-bit copy of the model, once",
  "start.sh": "Starts the server",
  "stop.sh": "Stops the server",
};

const EACH_TIME = "Made by the engine each time it starts. Answers can be worse than the original's.";

/** What only the editor can do. */
export interface Editor {
  system: System;
  env: Record<string, string | undefined>;
  /** The machine report. */
  probe: () => Promise<string>;
  send: (event: Event) => void;
  log: (line: string) => void;
  confirm: Context["confirm"];
  /** Where "./" begins. */
  here: string;
  askKey: () => Promise<string | undefined>;
  /** A machine report, chosen by the person. */
  pickFile: () => Promise<string | undefined>;
  browse: (folder: string) => Promise<string | undefined>;
  copy: (text: string) => Promise<void>;
  openFile: (path: string) => Promise<void>;
  /** Saves and closes what is open from a folder. */
  saveFiles: (folder: string) => Promise<void>;
  closeFiles: (folder: string) => Promise<void>;
  openLog: () => void;
  /** Tells about a model that is not running any more, also when the panel is closed. */
  alert: (text: string, name: string) => void;
  /** The version of the extension. */
  version: string;
  benchmark: (folder: string, context: Context) => Promise<void>;
  page: (title: string) => void;
  fetch?: typeof fetch;
}

const GB = (mib: number) => Math.round((mib / 1024) * 10) / 10;
const size = (tokens: number) => (tokens % 1024 === 0 ? `${tokens / 1024}K` : String(tokens));
const bytesText = (bytes: number) => `${(bytes / 2 ** 30).toFixed(bytes < 10 * 2 ** 30 ? 1 : 0)} GiB`;
const oneLine = (error: unknown) => { const { title, why, next } = problemOf(error); return [title, why, next].filter(Boolean).join(" "); };
const table = data("gpus.json") as GpuTable;
const yes = async () => true;
/** The lengths offered to click; they shrink to what the model takes. */
const COMMON = [8192, 16384, 32768];

type Handlers = { [K in keyof Calls]: (input: Calls[K]["in"]) => Promise<Calls[K]["out"]> };

export interface Host extends Handlers {
  dispose: () => void;
  saved: (path: string) => Promise<void>;
  /** Looks whether the models loaded here still run. */
  watch: () => Promise<void>;
  /** Keeps a problem for an issue. Returns whether it is worth one. */
  note: (error: unknown, during: string, input: unknown) => boolean;
}

export function makeHost(editor: Editor): Host {
  const { system, env, send } = editor;
  const store = (): Store => openStore(env);
  let report = { at: 0, text: "" };
  const models = new Map<string, Promise<ModelInfo>>();
  let loading: AbortController | null = null;
  let following: AbortController | null = null;

  /** The command line's own way in, told what this machine is. */
  const io = async (): Promise<Io> => {
    if (Date.now() - report.at > 3000) report = { at: Date.now(), text: await editor.probe() };
    const { text } = report;
    return { out: editor.log, err: editor.log, env, system, confirm: yes, probe: () => text, fetch: editor.fetch };
  };

  /** Read once for a while; one that failed is asked for again. */
  const modelOf = (id: string, version: string, weights: string, from: Io): Promise<ModelInfo> => {
    const key = `${id} ${version} ${weights} ${env.HF_TOKEN ? "key" : ""}`;
    let found = models.get(key);
    if (!found) {
      found = readModel(id, from, version ? { gguf: version } : weights ? { weights } : {});
      models.set(key, found);
      found.catch(() => models.delete(key));
    }
    return found;
  };

  const methods = new Map<string, Promise<Quantization[]>>();
  /** The methods for a model. When they cannot be read, it can still be loaded as published. */
  const methodsOf = (model: ModelInfo, from: Io): Promise<Quantization[]> => {
    let found = methods.get(model.id);
    if (!found) {
      found = quantizations(model, hub(from));
      methods.set(model.id, found);
      found.catch(() => methods.delete(model.id));
    }
    return found.catch(() => []);
  };

  const weightsOf = (name: string) => storedModels(store()).find((m) => m.usedBy.includes(name));
  const servers = () => allServers(store(), system);
  const isServer = (o: Overview | Server): o is Server => "container" in o;
  const rowOf = (o: Overview | Server): Row => ({
    name: o.name, model: o.model, title: o.model?.replace(/\/+$/, "").split("/").at(-1) ?? o.name,
    state: o.state === "ready" || o.state === "running" ? "running" : o.state === "loading" ? "starting" : o.cause || o.state === "failing" ? "failed" : "stopped",
    gpuIds: o.gpuIds, port: o.port, memoryGB: o.memoryMiB === null ? null : GB(o.memoryMiB), usedGB: isUp(o) && o.heldMiB ? GB(Math.max(...Object.values(o.heldMiB))) : null, ours: !isServer(o),
    context: o.contextLength, engine: o.engine && (ENGINE_NAMES[o.engine as keyof typeof ENGINE_NAMES] ?? o.engine),
    cause: o.cause ? `${o.cause.title} ${o.cause.next}` : "",
  });
  const one = async (name: string): Promise<{ server: Server | null; folder: string }> => {
    const server = await findServer(store(), name, system);
    return { server, folder: server ? server.folder : findFolder(store(), name) };
  };
  const list = async () => {
    const rows = (await servers()).map(rowOf);
    notice(rows);
    return rows;
  };

  /** How each model loaded here was doing when last looked at, and those that are being acted on from here. */
  const known = new Map<string, Row["state"]>();
  const acting = new Set<string>();
  const runs = (state?: Row["state"]) => state === "running" || state === "starting";
  /** Tells once when one stopped that nobody stopped here. */
  function notice(rows: Row[]): void {
    for (const { name, title, state, cause, ours } of rows) {
      if (!ours) continue;
      if (runs(known.get(name)) && !runs(state) && !acting.has(name)) {
        editor.alert(state === "failed" ? `${title} stopped by itself. ${cause || "Its log may say why."}` : `${title} is not running any more. It was stopped outside of this panel.`, name);
      }
      known.set(name, state);
    }
  }
  const whileActing = async <T>(name: string, act: () => Promise<T>): Promise<T> => {
    acting.add(name);
    try {
      return await act();
    } finally {
      await refresh().catch(() => {});
      acting.delete(name);
    }
  };

  let last: { problem: Problem; during: string; subject: string } | null = null;
  const note = (error: unknown, during: string, input: unknown): boolean => {
    const problem = problemOf(error);
    if (!worthTelling(problem)) return false;
    const { name, model } = (input ?? {}) as { name?: string; model?: string };
    last = { problem, during, subject: name || model || pending?.name || "" };
    return true;
  };
  const before = new Map<string, Live>();
  const gpus = () => gpuStates(system).then((all) => all.map((g) => ({ index: g.index, name: g.name, usedGB: GB(g.usedMiB), totalGB: Math.round(g.totalMiB / 1024) })), () => []);
  const refresh = async () => { const [rows, use] = await Promise.all([list(), gpus()]); send({ event: "list", rows, gpus: use }); };

  const fullPath = (text: string) => {
    const typed = text.trim().replace(/(.)\/+$/, "$1");
    return isAbsolute(typed) ? typed : typed === "~" || typed.startsWith("~/") ? join(homedir(), typed.slice(1)) : typed ? resolve(editor.here, typed) : typed;
  };
  const settings = async (): Promise<Settings> => {
    const s = store();
    const { config } = s;
    return {
      first: !config.folder && !config.models && !config.files && !deploymentNames(s).length,
      models: s.models, files: s.deployments, modelsFree: freeBytes(s.models), filesFree: freeBytes(s.deployments),
      port: config.port ?? 11502, engine: config.engine ?? "best",
      stored: storedModels(s).map(({ id, bytes, usedBy }) => ({ id, bytes, usedBy })),
    };
  };

  /** The form as options of the command line, over those the deployment already has. */
  const valuesOf = (form: Form, chosen: number[], engine: string, memory: string | null, before: Values, requests: number): Values =>
    merge(before as never, {
      requests: String(requests), context: String(form.context), engine, "gpu-id": chosen.join(","),
      parallel: chosen.length > 1 ? form.split : "default", tp: "default", dp: "default",
      // The panel answers from memory; how fast it is gets measured by the benchmark.
      "min-speed": "1", memory: memory ?? "default", gguf: form.version || "default", weights: form.weights || "default", ...(form.port ? { port: form.port } : {}),
      input: form.input.trim() || "default", output: form.output.trim() || "default", deterministic: form.deterministic && engine === "sglang",
      ...(engine === "sglang" || engine === "vllm" ? Object.fromEntries((["tool", "reasoning"] as const).map((kind) => {
        const choice = parserChoice(engine, kind, kind === "tool" ? form.toolParser : form.reasoningParser);
        return [`${kind}-parser`, choice === "auto" ? "default" : choice];
      })) : {}),
    } as never) as Values;

  async function examine(form: Form) {
    const from = await io();
    const s = store();
    const id = form.model.trim().replace(/^https:\/\/huggingface\.co\//, "").replace(/\/+$/, "");
    const self = form.editing ? (await overviewOf(form.editing, folderOf(s, form.editing), system))[0] : undefined;
    const before = form.editing ? readRequest(folderOf(s, form.editing)) : null;
    // Any amount: only what is free matters here.
    const [room, all, states] = await Promise.all([roomHere({ memory: "0.1" }, from, s, true, self), servers(), gpuStates(system)]);
    const { machine } = room;
    const gpus: GpuRow[] = machine.gpus.map((g) => {
      const names = all.filter((o) => isUp(o) && o.name !== form.editing && o.gpuIds.includes(g.index)).map((o) => rowOf(o).title);
      const others = states.find((x) => x.index === g.index)?.programs.length;
      return { index: g.index, name: g.name.replace(/^NVIDIA /, ""), freeGB: GB(g.memoryFreeMiB), totalGB: Math.round(g.memoryTotalMiB / 1024), who: names.join(", ") || (others && !self?.gpuIds.includes(g.index) ? "other programs" : "idle") };
    });
    const known = form.gpus.filter((i) => machine.gpus.some((g) => g.index === i));
    const auto = [...machine.gpus].sort((a, b) => b.memoryFreeMiB - a.memoryFreeMiB || a.index - b.index)[0];
    const chosen = known.length ? [...known].sort((a, b) => a - b) : auto ? [auto.index] : [];
    return { from, s, id, self, before, room, machine, gpus, chosen };
  }

  type Examined = Awaited<ReturnType<typeof examine>>;

  async function judge(form: Form, seen: Examined): Promise<{ answer: Answer; values: Values }> {
    const { from, s, id, self, before, machine, chosen } = seen;
    const named = await modelOf(id, form.version, "", from);
    const model = form.weights ? await modelOf(id, form.version, form.weights, from) : named;
    const ways = await methodsOf(named, from);
    const bits = named.gguf ? 16 : weightBits(named.config);
    const quantization: Answer["quantization"] = {
      now: model.quantizeTo ? "8" : "", choices: ways.filter((q) => !q.id).map((q) => ({ value: String(q.bits), label: `${q.method} · ${q.bits}-bit` })),
      ready: ways.flatMap((q) => (q.id ? [{ id: q.id, label: `${q.method} · ${q.bits}-bit · ${q.id}` }] : [])),
      note: model.quantizeTo ? EACH_TIME : "",
      already: bits === 16 ? "" : `Already quantized${bits ? `, ${bits}-bit` : ""}`,
    };
    const requests = /^[1-9]\d{0,4}$/.test(form.requests.trim()) ? Number(form.requests) : NaN;
    if (Number.isNaN(requests)) throw new Problem("INPUT", "Say how many requests at once.", { next: "Type a whole number above zero.", field: "Requests" });
    const specs = (gpus = chosen, empty = false): MachineSpecs => ({
      ...machine, gpus: machine.gpus.filter((g) => gpus.includes(g.index)).map((g) => (empty ? { ...g, memoryFreeMiB: g.memoryTotalMiB } : g)),
    });
    if (!chosen.length) throw new Problem("GPU-MISSING", "No NVIDIA GPU was found on this machine.");
    const contexts = contextChoices(model, presets).filter((c) => c.enabled).map((c) => c.tokens);
    const longest = Math.max(...contexts);
    if (!Number.isInteger(form.context) || form.context < 1) throw new Problem("INPUT", "Say how long a request may be.", { next: "Type tokens, such as 20000 or 20k.", field: "Context" });
    if (form.context > longest && !COMMON.includes(form.context)) throw new Problem("INPUT", `This model takes ${longest.toLocaleString("en")} tokens at most.`, { next: "Type a shorter context.", field: "Context" });
    const context = form.context <= longest ? form.context : contexts.filter((c) => c < form.context).at(-1)!;
    // Another model starts from its own typical request, not from the one before.
    const base = (before && before.model === id ? before.options : {}) as Values;
    const asked = { ...form, context };
    const planned = (engine: string, memory: string | null) => needs(valuesOf(asked, chosen, engine, memory, base, requests));

    const layout = { parallel: (chosen.length > 1 ? form.split : "auto") as Parallel };
    const engine = model.gguf ? "llamacpp" as const
      : form.engine !== "best" ? form.engine
      : rankSettings(model, specs(chosen, true), table, presets, { ...planned("best", null), ...layout })[0]!.plan.fit.engine;
    const whole = planCapacity(model, specs(chosen, true), table, presets, { ...planned(engine, null), engine });
    const writes = kindOf(model) === "text" || kindOf(model) === "image";
    const plain = form.input.trim() || form.output.trim() ? planCapacity(model, specs(chosen, true), table, presets, { ...planned(engine, null), inputTokens: undefined, outputTokens: undefined, engine }) : whole;
    // llama.cpp sets the whole context aside for each request.
    const tokens = model.gguf ? context : whole.workings.tokensPerRequest;

    const wish = form.port.trim();
    if (wish && !(/^\d+$/.test(wish) && Number(wish) >= 1 && Number(wish) <= 65535)) throw new Problem("INPUT", "The port must be from 1 to 65535.", { field: "Port" });
    const port = wish ? Number(wish) : self?.port ?? (await freePort(s, system, s.config.port ?? 11502));
    const portFree = port === self?.port || (!portsInStore(s, form.editing).includes(port) && (await system.portFree(port)));

    const bytes = model.gguf?.bytes ?? model.fileBytes ?? 0;
    const missing = Math.max(0, bytes - sizeOfFolder(join(s.models, model.id)));
    const free = freeBytes(s.models);
    const download = missing > bytes * 0.02 ? `Downloads ${bytesText(missing)}; ${bytesText(free)} are free.` : bytes ? "Already downloaded." : "";

    const facts = {
      longest, context, usual: writes ? { input: plain.workings.inputTokens, output: plain.workings.outputTokens } : null,
      parsers: writes && engine !== "llamacpp" ? {
        tool: { found: parserFor(model, engine, "tool") ?? "", names: parserChoices(engine, "tool") },
        reasoning: { found: parserFor(model, engine, "reasoning") ?? "", names: parserChoices(engine, "reasoning") }, same: engine === "sglang",
      } : null,
      quantization, engine: ENGINE_NAMES[engine], versions: model.gguf?.versions.map(({ name, bytes }) => ({ name, bytes })) ?? [], version: model.gguf?.version ?? "",
      speed: "", counts: "", port, portFree, download, other: null as number | null, memory: null as Answer["memory"],
    };
    const fromMemory = `Calculated from memory, at ${tokens.toLocaleString("en")} tokens a request.`;
    const count = (holds: number) => `${holds} request${holds === 1 ? "" : "s"} at once`;
    // Of an 8-bit copy that is still to be made.
    let copyBytes = 0;
    const finish = (can: Answer["can"], title: string, why: string, memory: string | null, run: number) => {
      if (missing + copyBytes > free && can !== "no" && can !== "small") [can, title, why] = ["no", "No. The disk is too full.", `The model needs ${bytesText(missing + copyBytes)}${copyBytes ? " with its 8-bit copy" : ""}, and ${bytesText(free)} are free in ${s.models}.`];
      if (!portFree && can !== "no" && can !== "small") [can, title, why] = ["no", `No. Port ${port} is in use.`, "Choose another port, or empty the box to get a free one."];
      return { answer: { ...facts, can, title, why }, values: valuesOf(asked, chosen, engine, memory, base, run) };
    };

    if (model.gguf && chosen.length > 1) return finish("no", "No. Choose one GPU.", "llama.cpp is set up for one GPU here.", null, requests);

    const options: FitOptions = { ...planned(engine, null), engine, ...layout };
    const { smallestGB, suggestedGB } = memoryNeeds(model, specs(), options, { requests, tokens });
    // On empty cards even all of it is not enough: the reason is not the amount.
    if (smallestGB === null) return finish("no", "No. It will not load.", whole.fit.errors.join(" ") || "One card has too little memory for it. Tick two GPUs and choose Tensor.", null, requests);
    const totalMiB = Math.min(...specs().gpus.map((g) => g.memoryTotalMiB));
    const freeMiB = Math.min(...specs().gpus.map((g) => g.memoryFreeMiB));
    const percent = (gb: number) => Math.min(100, Math.ceil((gb * 102400) / totalMiB - 1e-9));
    // When not all requests fit, as much as there is.
    const wanted = suggestedGB ?? Math.max(smallestGB, Math.floor(freeMiB / 1024));
    const suggested = form.unit === "%" ? percent(wanted) : wanted;
    const text = `${form.own.trim() || suggested}${form.unit}`;
    const amount = memoryOf(text)!;
    const fit = planCapacity(model, specs(chosen, true), table, presets, { ...planned(engine, text), engine }).fit;
    if (fit.quantized?.copyMiB) {
      const made = existsSync(join(s.models, copyName(model.id), "config.json"));
      if (!made) copyBytes = fit.quantized.copyMiB * 1024 ** 2;
      facts.quantization.note = "SGLang cannot load the full weights in this memory, so an 8-bit copy of this model is made first, once. Answers can be worse than the original's.";
      facts.download = `${download} ${made ? "Its 8-bit copy is here too." : `The 8-bit copy takes ${bytesText(fit.quantized.copyMiB * 1024 ** 2)} more.`}`;
    }
    const given = Math.min(totalMiB, amount.unit === "%" ? (amount.value / 100) * totalMiB : amount.value * 1024);
    const { weightsMiB, requestsMiB, engineMiB } = memoryParts(fit);
    facts.memory = {
      totalGB: Math.round(totalMiB / 1024), givenGB: GB(given), suggested, suggestedGB: form.unit === "%" ? GB((suggested / 100) * totalMiB) : suggested,
      parts: [GB(Math.min(given, weightsMiB)), GB(requestsMiB), GB(Math.max(0, Math.min(engineMiB, given - weightsMiB)))],
    };
    if (!fit.fits) return finish("small", "No. It will not load.", `Give it at least ${form.unit === "%" ? `${percent(smallestGB)}%` : `${smallestGB} GiB`} for one ${size(context)} request.`, text, requests);
    if (given > freeMiB) {
      facts.other = chosen.length > 1 ? null : machine.gpus.find((g) => !chosen.includes(g.index) && g.memoryFreeMiB >= given)?.index ?? null;
      return finish("busy", `No. Only ${form.unit === "%" ? `${Math.floor((freeMiB / totalMiB) * 100)}%` : `${GB(freeMiB)} GiB`} is free.`, chosen.length < machine.gpus.length ? "Lower the memory, or pick another GPU." : "Lower the memory, or stop something.", text, requests);
    }
    const holds = requestsOf(fit, tokens);
    if (kindOf(model) === "text" || kindOf(model) === "image") {
      const filled = requestsOf(fit, context);
      facts.counts = model.gguf ? `Each request has the whole ${size(context)} to itself.` : `Regular requests are about ${tokens.toLocaleString("en")} tokens each. If each fills ${size(context)}, it holds ${filled}.`;
    }
    // The same amount of memory, now asked how fast: an estimate, as if the GPU did nothing else.
    const { "min-speed": _, ...timed } = valuesOf(asked, chosen, engine, text, base, requests);
    const quick = planCapacity(model, specs(chosen, true), table, presets, { ...needs(timed), engine });
    const atOnce = capacityOf(quick).expectedRequests;
    const { minTokensPerSecond, maxFirstTokenSeconds } = DEFAULT_TARGETS;
    const pace = kindOf(model) === "embedding" || kindOf(model) === "speech" ? `an answer within ${maxFirstTokenSeconds} s` : `${minTokensPerSecond} tokens/s each`;
    const basis = quick.speedBasis === "measured" ? "Measured" : "Estimated";
    facts.speed = !atOnce ? `${basis} speed: below ${pace}.`
      : atOnce >= holds ? `${basis} speed: ${pace}, also with all ${holds} at once.`
      : `${basis} speed: about ${atOnce} at once with ${pace}${atOnce < requests ? "; more are slower" : ""}.`;
    return holds < requests ? finish("partly", `Doubtful. Holds ${holds} of ${requests} requests.`, fromMemory, text, holds) : finish("yes", `Likely. Holds ${count(holds)}.`, fromMemory, text, requests);
  }

  const shown = (text: string) => { const line = text.trim().split("\n").at(-1)!; if (line) editor.log(text.trimEnd()); return line; };

  /** Shows how far a load is, from what really runs. */
  function watched(signal: AbortSignal, folder: string, bytes: number): { context: Context; end: () => void } {
    let stage = "";
    const say = (text: string, part: number) => send({ event: "progress", text, part });
    say("Writing files…", 0.03);
    const timer = setInterval(() => {
      if (stage !== "download" || !bytes) return;
      const done = Math.min(1, sizeOfFolder(folder) / bytes);
      say(`Downloading… ${Math.floor(done * 100)}%`, 0.05 + done * 0.6);
    }, 2000);
    const watching: System = {
      ...system,
      stream: (program, args, cwd, options) => {
        if (program === "hf") { stage = "download"; say("Downloading…", 0.05); }
        else if (args[0] === "run") {
          stage = "copy";
          say("Making the 8-bit copy…", 0.62);
          const show = (text: string) => {
            shown(text);
            const part = /(\d+)%/.exec(text.trim().split("\n").at(-1)!)?.[1];
            if (part) say(`Making the 8-bit copy… ${part}%`, 0.62 + (Number(part) / 100) * 0.07);
          };
          return system.stream(program, args, cwd, { ...options, show });
        } else if (args[1] === "up") { stage = "start"; say("Starting, waiting until ready…", 0.7); }
        else if (args[1] === "down") { stage = "stop"; say("Stopping the one before…", 0.66); }
        return system.stream(program, args, cwd, options);
      },
    };
    return {
      context: { system: watching, confirm: yes, signal, log: (text) => { const line = shown(text); if (stage === "start" && line) say(line, 0.8); } },
      end: () => clearInterval(timer),
    };
  }

  const ownKey = ({ apiKey, ours }: { apiKey: string | null; ours: boolean }): string => {
    if (!apiKey) throw new Problem("STATE", "This server needs no key.");
    if (!ours) throw new Problem("STATE", "The key of this server is not shown.", { why: "It was not made by Bring Me Model, and the key may belong to someone else.", next: "Ask whoever set it up." });
    return apiKey;
  };
  const asked = (text: string) => { if (!text) throw new Problem("INPUT", "Name a model.", { field: "Model" }); };

  const filesIn = (folder: string): FileRow[] => {
    const edited = editedIn(folder);
    return Object.keys(readFiles(folder)).filter((name) => name in ABOUT).map((name) => ({ name, about: ABOUT[name]!, edited: edited.includes(name) }));
  };

  /** Files under review, in a folder of their own that no list shows. */
  let pending: { name: string; folder: string; staging: string; editing: boolean; model: string; bytes: number; replaces: string[]; download: string; later: boolean } | null = null;

  async function reviewOf({ name, staging, editing, model, replaces, download, later }: NonNullable<typeof pending>): Promise<Review> {
    const review: Review = { name, model, editing, later, replaces, files: filesIn(staging), facts: [], problem: "" };
    try {
      const { models: [m] } = await loadDeployment(staging, system);
      const { image, gpuIds, port, hostIp, contextLength, maxRunning, apiKey, manifest } = m!;
      const facts: [string, string | false][] = [
        ["Model", manifest.model], ["Engine", image], ["GPU", gpuIds.join(", ")],
        ["GPU memory", !review.files.some((f) => f.edited) && manifest.memoryMiB !== undefined && `${GB(manifest.memoryMiB)} GiB`],
        ["Port", `${port}, ${hostIp ? `on ${hostIp}` : "open to the network"}`], ["Context", `${contextLength.toLocaleString("en")} tokens`],
        ["Requests", maxRunning !== null && `${maxRunning} at once`],
        ["Replies", parserText(readFiles(staging)["compose.yaml"] ?? "", { fit: { engine: manifest.engine, kind: manifest.kind ?? "text" } })], ["API key", apiKey ? "Yes, in .env" : "None: anyone who reaches the port can use it"], ["Download", download],
      ];
      review.facts = facts.filter((fact): fact is [string, string] => Boolean(fact[1]));
    } catch (error) {
      review.problem = oneLine(error);
    }
    return review;
  }

  async function discard(): Promise<void> {
    const old = pending;
    pending = null;
    if (!old) return;
    await editor.closeFiles(old.staging);
    rmSync(old.staging, { recursive: true, force: true });
  }

  const handlers: Handlers = {
    settings,
    async save({ models, files, port, engine }) {
      const change = { models: fullPath(models), files: fullPath(files) };
      if (port !== undefined && !(/^\d+$/.test(port.trim()) && Number(port) >= 1 && Number(port) <= 65535)) throw new Problem("INPUT", "The port must be from 1 to 65535.", { field: "Port" });
      const s = store();
      const left = change.files === s.deployments ? [] : deploymentNames(s);
      if (left.length && !(await editor.confirm(`Models set up in the old files folder leave the list.\n${left.join(", ")} stay in ${s.deployments}. Choose that folder again to see them.`))) return settings();
      saveConfig(s, { ...change, ...(port === undefined ? {} : { port: Number(port) }), ...(engine ? { engine } : {}) });
      return settings();
    },
    browse: async ({ folder }) => (await editor.browse(fullPath(folder))) ?? null,
    async deleteModel({ id }) {
      await removeModel(store(), id, { system, confirm: editor.confirm, log: editor.log });
      return settings();
    },
    machine: () => checkMachine(store(), system),
    list,
    gpus,
    page: async ({ title }) => editor.page(title),
    async search({ text }) {
      const words = text.trim().toLowerCase().split(/\s+/).filter(Boolean);
      const here = storedModels(store()).map((m) => m.id).filter((id) => words.every((w) => id.toLowerCase().includes(w)));
      const own: Found[] = here.map((id) => ({ id, what: "", here: true }));
      if (text.trim().length < 2) return own;
      const found = await searchModels(text, { ...hub(await io()), limit: 12 }).then((all) => all.filter((h) => h.use === "yes").map(({ id, what }): Found => ({ id, what, here: false })), () => []);
      const what = (id: string) => found.find((f) => f.id === id)?.what ?? "";
      return [...own.map((m) => ({ ...m, what: what(m.id) })), ...found.filter((f) => !here.includes(f.id))];
    },
    async check(form): Promise<Checked> {
      const seen = await examine(form);
      const { gpus, chosen, id } = seen;
      const nothing = { gpus, chosen, answer: null, locked: false, problem: "", unsupported: false };
      if (!id) return nothing;
      // Not a whole name yet; the list helps to finish it.
      if (!/^[\w.-]+\/[\w.-]+$/.test(id)) return nothing;
      try {
        return { ...nothing, answer: (await judge(form, seen)).answer };
      } catch (error) {
        const locked = error instanceof ModelError && (error.reason === "gated" || (error.reason === "not-found" && !env.HF_TOKEN));
        note(error, "check", form);
        return { ...nothing, locked, problem: oneLine(error), unsupported: problemOf(error).code === "MODEL-UNSUPPORTED" };
      }
    },
    async form({ name }) {
      const s = store();
      const { model, options } = readRequest(folderOf(s, name));
      const [self] = await overviewOf(name, folderOf(s, name), system);
      const memory = memoryOf(options.memory as string | undefined);
      const context = Number(self?.contextLength ?? 16384);
      return {
        model, editing: name, gpus: self?.gpuIds ?? [], split: options.parallel === "tensor" ? "tensor" : "data", requests: String(options.requests ?? 12), context,
        engine: options.engine === "vllm" || options.engine === "sglang" ? options.engine : "best", port: String(self?.port ?? ""),
        unit: memory?.unit ?? "GB", own: memory ? String(memory.value) : "", version: String(options.gguf ?? ""), weights: options.weights === "8" || options.weights === "fp8" ? "8" : "",
        name, keyMode: "", input: String(options.input ?? ""), output: String(options.output ?? ""),
        toolParser: String(options["tool-parser"] ?? "auto"), reasoningParser: String(options["reasoning-parser"] ?? "auto"), deterministic: options.deterministic === true,
      };
    },
    async key() {
      const key = (await editor.askKey())?.trim();
      if (key) env.HF_TOKEN = key;
      return Boolean(key);
    },
    async prepare({ ownKey, later = false, ...form }) {
      if (loading) throw new Problem("STATE", "Another model is being loaded.", { next: "Wait for it, or cancel it." });
      await discard();
      const seen = await examine(form);
      asked(seen.id);
      const { answer, values } = await judge(form, seen);
      if (answer.can !== "yes" && answer.can !== "partly" && !(later && answer.can === "busy")) throw new Problem("STATE", answer.title, { why: answer.why });
      const { s, id, self, before } = seen;
      const from: Io = form.keyMode === "own" ? { ...seen.from, env: { ...env, BMM_API_KEY: ownKey?.trim() || undefined } } : seen.from;
      if (form.keyMode === "own" && !ownKey?.trim()) throw new Problem("INPUT", "Type your API key.", { next: "Or let a new one be made.", field: "API key" });
      const model = await modelOf(id, form.version, form.weights, from);
      // What was set before and is not any more has to be named, or it would stay.
      const gone = Object.keys(before?.options ?? {}).filter((key) => !(key in values)).map((key) => [key, "default"]);
      const given = { ...Object.fromEntries(gone), ...values, port: String(answer.port), ...(form.keyMode ? { "api-key": form.keyMode === "own" ? "env" : form.keyMode } : {}) } as Values;
      const wish = form.name.trim();
      if (!self && wish && deploymentNames(s).includes(wish)) throw new Problem("INPUT", `There is already a model named ${wish}.`, { next: "Choose another name.", field: "Name" });
      const name = self ? form.editing : wish || freeName(s, id);
      const folder = folderOf(s, name);
      let files: Record<string, string>;
      let replaces: string[] = [];
      if (self) {
        const done = await prepareChange(readRequest(folder).model === id ? "change" : "switch", name, id, given, from, false);
        if (!done) throw new Problem("STATE", "It cannot be changed like that.", { next: "The log says why." });
        [files, replaces] = [done.made.files, done.edited];
      } else {
        const ready = await prepareRun(id, { ...given, name }, from, later);
        if (!ready) throw new Problem("STATE", "It cannot be loaded like that.", { next: "The log says why." });
        // To start later, only the GPU may be in the way; the disk and the port were looked at above.
        if (ready.made.blocked.length && !later) throw new Problem("STATE", "This cannot be started now.", { why: ready.made.blocked.join("; ") });
        files = ready.made.files;
      }
      const staging = join(s.deployments, `.${name}-review`);
      rmSync(staging, { recursive: true, force: true });
      writeFiles(staging, files);
      pending = { name, folder, staging, editing: Boolean(self), model: model.id, bytes: model.gguf?.bytes ?? model.fileBytes ?? 0, replaces, download: answer.download, later: later && answer.can === "busy" };
      return reviewOf(pending);
    },
    discard,
    async start(how) {
      if (loading) throw new Problem("STATE", "Another model is being loaded.", { next: "Wait for it, or cancel it." });
      if (!pending) throw new Problem("STATE", "There is nothing to start.", { next: "Go back and choose a model." });
      const { name, folder, staging, editing, model, bytes } = pending;
      await editor.saveFiles(staging);
      // Mistakes made by hand show here, while the files can still be corrected.
      await loadDeployment(staging, system);
      const files = readFiles(staging);
      if (!editing && existsSync(folder)) throw new Problem("STATE", `${name} was set up in the meantime.`, { next: "Go back and try again." });
      const stop = (loading = new AbortController());
      const watching = watched(stop.signal, join(store().models, model), bytes);
      const { context } = watching;
      acting.add(name);
      try {
        await discard();
        if (editing) {
          const now = readFiles(folder);
          const same = Object.keys(files).length === Object.keys(now).length && Object.entries(files).every(([file, text]) => now[file] === text);
          const running = same ? (await overviewOf(name, folder, system)).some(isUp) : await replace(folder, files, context);
          if (!running) await runAction("up", folder, context);
        } else await launch(folder, files, context, !how?.downloadOnly);
        return { name, problem: "" };
      } catch (error) {
        // Cancelled by the person; what was begun has been taken back.
        if (stop.signal.aborted) return null;
        const { code, message, details } = problemOf(error);
        editor.log([`${code}: ${message}`, details].filter(Boolean).join("\n"));
        note(error, "start", { name });
        return { name, problem: oneLine(error) };
      } finally {
        watching.end();
        loading = null;
        await refresh().catch(() => {});
        acting.delete(name);
      }
    },
    async cancel() { loading?.abort(); },
    async act({ name, action }) {
      const { server, folder } = await one(name);
      const context: Context = { system, confirm: server ? editor.confirm : yes, log: (line) => void shown(line) };
      const again = setInterval(() => void refresh().catch(() => {}), 3000);
      try {
        return await whileActing(name, () => (server ? actOnServer(action, server, context) : runAction(action, folder, context)));
      } finally {
        clearInterval(again);
      }
    },
    async weights({ name }) {
      const found = weightsOf(name);
      return found ? { bytes: found.bytes, others: found.usedBy.filter((n) => n !== name) } : null;
    },
    async remove({ name, weights }) {
      const { server } = await one(name);
      if (server) throw new Problem("STATE", `${name} was not made by Bring Me Model, so it is not deleted.`);
      following?.abort();
      const id = weights ? weightsOf(name)?.id : undefined;
      acting.add(name);
      try {
        await removeDeployment(folderOf(store(), name), { system, confirm: yes, log: editor.log });
        // Refuses weights that another model still needs.
        if (id) {
          // Its 8-bit copy is of no use without it, unless another model runs from that.
          const copy = storedModels(store()).find((m) => m.id === copyName(id));
          for (const each of [...(copy && !copy.usedBy.length ? [copy.id] : []), id]) await removeModel(store(), each, { system, confirm: yes, log: editor.log });
        }
      } finally {
        await refresh();
        known.delete(name);
        acting.delete(name);
      }
    },
    async follow({ name }) {
      following?.abort();
      const stop = (following = new AbortController());
      const { server, folder } = await one(name);
      const show = (text: string) => { if (!stop.signal.aborted) send({ event: "log", text }); };
      const up = server ? isUp(server) : (await overviewOf(name, folder, system)).some(isUp);
      const quiet: System = { ...system, stream: (program, args, cwd, options) => system.stream(program, args, cwd, { ...options, show }) };
      // Following tells the state first, which the page already shows.
      const context: Context = { system: quiet, confirm: yes, log: up ? () => {} : show, signal: stop.signal, lines: 200 };
      const action = up ? "follow" : "logs";
      await (server ? actOnServer(action, server, context) : runAction(action, folder, context)).catch((error) => show(oneLine(error)));
    },
    async unfollow() { following?.abort(); },
    async try({ name, prompt }) {
      if (!prompt.trim()) throw new Problem("INPUT", "Type a prompt first.");
      const { server, folder } = await one(name);
      const options = { fetch: editor.fetch, onText: (text: string) => send({ event: "reply", text }) };
      const r = server ? await tryOther(server, prompt, options) : await tryModel(folder, prompt, { ...options, system });
      return r.dimensions !== undefined ? `A vector of ${r.dimensions} numbers, in ${r.firstSeconds.toFixed(2)} s.`
        : `${r.tokensPerSecond ? `${r.tokensPerSecond.toFixed(1)} tokens/s` : "Speed not measured"} · first token after ${r.firstSeconds.toFixed(2)} s`;
    },
    async access({ name }) {
      const access = await accessOf(store(), name, system);
      return { url: addressOf(access), port: access.port, model: access.model, needsKey: access.apiKey !== null, ours: access.ours, code: sampleCode(access) };
    },
    showKey: async ({ name }) => ownKey(await accessOf(store(), name, system)),
    async copyAccess({ name, what }) {
      const access = await accessOf(store(), name, system);
      await editor.copy(what === "url" ? addressOf(access) : what === "port" ? String(access.port) : what === "model" ? access.model : what === "code" ? sampleCode(access)
        : what === "key" ? ownKey(access) : accessText(access, access.ours || !access.apiKey ? access.apiKey : "(ask whoever set it up)"));
    },
    async changeKey({ name, key }) {
      const { server, folder } = await one(name);
      if (server) throw new Problem("STATE", `${name} was not made by Bring Me Model, so its key is not changed here.`);
      return whileActing(name, () => changeKey(folder, key.trim() || newApiKey(), { system, confirm: editor.confirm, log: (line) => void shown(line) }));
    },
    async live({ name }) {
      const access = await accessOf(store(), name, system);
      const now = await readLive({ ...access, host: access.host === "localhost" ? "127.0.0.1" : access.host }, editor.fetch);
      const speed = speedOf(now, before.get(name) ?? null);
      before.set(name, now);
      return { running: now.running, waiting: now.waiting, speed };
    },
    otherGpus: async () => table.gpus.map(({ name, memoryGB }) => ({ name, memoryGB })),
    openReport: async () => (await editor.pickFile()) ?? null,
    async elsewhere({ model: typed, gpu, count, report: file, context, requests }) {
      const id = typed.trim();
      asked(id);
      const specs = file ? parseSpecs(readFileSync(file, "utf8")) : presetSpecs(table, gpu, count);
      let model: ModelInfo;
      try {
        model = await modelOf(id, "", "", await io());
      } catch (error) {
        if (error instanceof ModelError && error.reason === "gated") return { locked: true, verdict: "no", title: oneLine(error), why: "", counts: "", setup: "", contexts: [] };
        throw error;
      }
      const contexts = contextChoices(model, presets).filter((c) => c.enabled).map((c) => c.tokens);
      const length = contexts.includes(context) ? context : contexts.filter((c) => c < context).at(-1) ?? contexts[0];
      const { plan, answer } = rankSettings(model, specs, table, presets, needs({ context: length === undefined ? undefined : String(length), requests: requests.trim() || undefined }))[0]!;
      const { fit } = plan;
      return {
        locked: false, verdict: answer.verdict, title: answer.headline, why: answer.because, counts: countsText(plan), contexts,
        setup: `${ENGINE_NAMES[fit.engine]}, ${fit.gpuIds.length || specs.gpus.length} GPU${fit.gpuIds.length > 1 ? "s" : ""}, ${size(fit.contextLength)} context. ${file ? "With the memory that was free when the report was made." : "Assumes empty GPUs."}`,
      };
    },
    async issue({ said, about, name, log }) {
      const s = store();
      const seen = about ? last : null;
      const subject = name || seen?.subject || "";
      const server = subject && !subject.includes("/") ? await one(subject).then(() => subject, () => "") : "";
      const machine = await io().then(({ probe }) => machineFacts(parseSpecs(probe!())), () => []);
      const { model, facts } = server ? deploymentFacts(s, server) : { model: undefined, facts: [] };
      const issue = issueOf(said, {
        app: `VS Code extension ${editor.version}`, problem: seen?.problem, during: seen?.during, model: model ?? (subject.includes("/") ? subject : undefined), facts: [...facts, ...machine],
        log: log && server ? await endOfLog(s, server, system) : undefined,
      }, privateNames(env));
      return { ...issue, ...issueLink(issue, privateNames(env)), problem: seen?.problem.title ?? "", wish: seen?.problem.code === "MODEL-UNSUPPORTED", log: server };
    },
    issueLink: async (issue) => issueLink(issue, privateNames(env)),
    copy: ({ text }) => editor.copy(text),
    async openLog() { editor.openLog(); },
    async files({ name }) {
      const { server, folder } = await one(name);
      return server ? [] : filesIn(folder);
    },
    async openFile({ name, file }) {
      const folder = name ? (await one(name)).folder : pending?.staging;
      if (!folder || !filesIn(folder).some((f) => f.name === file)) throw new Problem("FILE-MISSING", `${file} is not there any more.`);
      await editor.openFile(join(folder, file));
    },
    async benchmark({ name }) {
      const { server, folder } = await one(name);
      if (server) throw new Problem("STATE", "Only models loaded with Bring Me Model can be benchmarked here.");
      await editor.benchmark(folder, { system, confirm: editor.confirm, log: editor.log });
    },
  };
  return {
    ...handlers,
    note,
    watch: async () => notice((await overviews(store(), system)).map(rowOf)),
    dispose: () => { following?.abort(); if (!loading) void discard(); },
    /** A file was saved in the editor. */
    saved: async (path: string) => { if (pending && path.startsWith(join(pending.staging, "/"))) send({ event: "review", review: await reviewOf(pending) }); },
  };
}
