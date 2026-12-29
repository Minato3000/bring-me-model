import {
  canGenerate, capacityOf, contextChoices, ENGINE_NAMES, kindOf, parserChoices, parserFor, problemOf, quantizations, REQUEST_WORDS, searchModels, weightBits,
  type GpuTable, type ModelInfo, type Plan,
} from "@bring-me-model/core";
import {
  allServers, BUSY_MIB, deploymentNames, folderOf, freePort, gpuStates, isUp, nameFor, openStore, overviewOf, readRequest, storedModels,
  type Overview, type Request, type Store,
} from "@bring-me-model/runner";
import { data, fail, hub, makePlan, number, presets, readModel, type Io, type Values } from "./common.js";
import { aboutHit, contextOf, freeName, gb, gib, KEPT, prepareRun, roomHere, selfFirst, startRun, writeRun, type Room } from "./manage.js";
import { isLeaving, type Choice, type Prompts } from "./prompts.js";
import { ending, heading, opening, quiet, type Ending } from "./opening.js";

type Execute = (args: string[], io: Io) => Promise<number>;
/** "skip" when there is nothing to choose. */
type Outcome = "next" | "back" | "skip";

/** The answers so far. They are the options of the command that does the same. */
interface Draft {
  id: string;
  values: Values;
  model: ModelInfo;
  room: Room;
  /** Options for the engine itself, as typed; undefined leaves them as they are. */
  extra?: string[];
  /** The deployment being changed. */
  self?: Overview;
}

interface Session {
  io: Io;
  ask: Prompts;
  store: Store;
  execute: Execute;
  /** How the step stands: the last thing done in it decides. */
  ended: Ending;
}

/** A question: its title, the answer as it stands, and how to ask it. */
interface Question {
  title: string;
  now: (d: Draft) => string;
  ask: (d: Draft, s: Session) => Promise<Outcome>;
}

const quoted = (text: string) => (/^[\w./:@,=+-]+$/.test(text) ? text : `'${text.replaceAll("'", "'\\''")}'`);
export const commandLine = (args: string[]): string => ["bring-me-model", ...args].map(quoted).join(" ");
const flags = (values: Values): string[] =>
  Object.entries(values).flatMap(([name, value]) => (value === undefined || value === false ? [] : value === true ? [`--${name}`] : [`--${name}`, value as string]));
const afterDashes = (extra?: string[]) => (extra?.length ? ["--", ...extra] : []);
const tokens = (count: number) => (count % 1024 ? count.toLocaleString("en") : `${count / 1024}K`);

function set(d: Draft, change: Values): void {
  for (const [name, value] of Object.entries(change)) {
    if (value === undefined) delete d.values[name as keyof Values];
    else Object.assign(d.values, { [name]: value });
  }
}

/** The plan with these answers, or why there is none. Asks nothing of the network or the machine. */
async function planWith(d: Draft, { io, store }: Session, change: Values = {}): Promise<Plan | string> {
  const values = { ...d.values, ...change };
  if (values.engine === undefined && store.config.engine && !d.model.gguf) values.engine = store.config.engine;
  try {
    return (await makePlan(d.id, values, io, { model: d.model, specs: selfFirst(d.room.specs, d.self) })).plan;
  } catch (error) {
    return problemOf(error).title;
  }
}

/** A choice with what it leads to; one that does not work says why. */
async function judged(d: Draft, s: Session, choice: Choice, change: Values, size = 0): Promise<Choice> {
  const plan = await planWith(d, s, change);
  if (typeof plan === "string") return { ...choice, disabled: plan };
  if (!plan.fit.fits) return { ...choice, disabled: "does not fit" };
  if (!canGenerate(plan)) return { ...choice, disabled: plan.requirement?.met === false ? "too much for the GPUs that are free" : "the engine cannot load it" };
  const { inputTokens, outputTokens } = plan.workings;
  const shorter = inputTokens + outputTokens < size ? `, with shorter requests: ${inputTokens} tokens in, ${outputTokens} out` : "";
  return { ...choice, hint: (plan.requirement?.met === null ? "may be slow" : `about ${capacityOf(plan).expectedRequests} at once`) + shorter };
}

const usable = (choices: Choice[]) => choices.some((c) => !c.disabled);

const GPU: Question = {
  title: "GPU",
  now: (d) => d.values["gpu-id"] ?? "chosen for you",
  async ask(d, { ask, io, store }) {
    const { all } = d.room;
    if (all.length < 2) return "skip";
    const choices: Choice[] = all.map((g) => ({ value: String(g.index), name: `GPU ${g.index}`, hint: g.name.replace(/^NVIDIA /, ""), disabled: g.reason }));
    if (!usable(choices)) {
      io.out(`No GPU is free now: ${all.map((g) => g.reason).join("; ")}.\nYou can share one by giving this model an amount of memory at the end, or see the plan and write the files.`);
      return "skip";
    }
    const chosen = await ask.pick("GPU:", [{ value: "auto", name: "Choose for me", hint: "from the free ones" }, ...choices], d.values["gpu-id"] ?? "auto");
    if (!chosen) return "back";
    set(d, { "gpu-id": chosen === "auto" ? undefined : chosen });
    d.room = await roomHere(options(d.values), io, store, true, d.self);
    return "next";
  },
};

const whole = (text: string): true | string => {
  try {
    return number(text, "it") ? true : "Type a number.";
  } catch {
    return "Type a whole number above zero, such as 4000 or 16k.";
  }
};

const CONTEXT: Question = {
  title: "Context length",
  now: (d) => (d.values.context ? tokens(number(d.values.context, "context")!) : "the usual"),
  async ask(d, s) {
    if (kindOf(d.model) === "speech") return "skip";
    const plan = await planWith(d, s, { context: undefined });
    // A short context makes the planner assume shorter requests, and those numbers do not compare.
    const size = typeof plan === "string" ? 0 : plan.workings.inputTokens + plan.workings.outputTokens;
    const possible = contextChoices(d.model, presets).filter((c) => c.enabled);
    const choices = await Promise.all(possible.map((c) => judged(d, s, { value: String(c.tokens), name: tokens(c.tokens) }, { context: String(c.tokens) }, size)));
    // The answer then says what is wrong and what would help.
    if (!usable(choices)) return "skip";
    const usual = d.values.context ?? (typeof plan === "string" || !canGenerate(plan) ? choices.filter((c) => !c.disabled).at(-1)!.value : String(plan.fit.contextLength));
    const other = !choices.some((c) => c.value === usual);
    let chosen = await s.ask.pick("Longest prompt and reply together, in tokens:", [...choices, { value: "other", name: "Another length", hint: other ? tokens(Number(usual)) : undefined }], other ? "other" : usual);
    if (!chosen) return "back";
    if (chosen === "other") {
      const most = Math.max(...possible.map((c) => c.tokens));
      const text = await s.ask.type("How many tokens, as in 20000 or 20k?", { start: other ? usual : undefined, check: (typed) => {
        const right = whole(typed);
        return right === true && number(typed, "context")! > most ? `This model takes ${most.toLocaleString("en")} at most.` : right;
      } });
      if (!text) return this.ask(d, s);
      chosen = String(number(text, "context"));
    }
    set(d, { context: chosen });
    return "next";
  },
};

const LOAD: Question = {
  title: "Requests at once",
  now: ({ values }) => (values.users ? `${values.users} people, ${values["active-share"] ?? 100}% at the same time` : values.requests ?? "not given"),
  async ask(d, s) {
    const none: Values = { requests: undefined, users: undefined, "active-share": undefined };
    const things = REQUEST_WORDS[kindOf(d.model)];
    const plain = await Promise.all(presets.choices.requests.map((n) => judged(d, s, { value: String(n), name: String(n) }, { ...none, requests: String(n) })));
    // What it could hold is said once, by the first choice; each number only says when it may be slow.
    const numbers = plain.map((c) => (c.hint === "may be slow" ? c : { ...c, hint: undefined }));
    const free = await judged(d, s, { value: "none", name: "Not sure" }, none);
    const chosen = await s.ask.pick(`${things[0]!.toUpperCase()}${things.slice(1)} at the same time:`, [
      { ...free, disabled: undefined, hint: free.disabled ? undefined : `it can take ${free.hint}` },
      ...numbers,
      { value: "other", name: "Another number" },
      { value: "people", name: "I know the number of people instead" },
    ], d.values.users ? "people" : d.values.requests ?? "none");
    if (!chosen) return "back";
    if (chosen === "other" || chosen === "people") {
      const count = await s.ask.type(chosen === "other" ? "How many at the same time?" : "How many people?", { start: chosen === "other" ? d.values.requests : d.values.users, check: whole });
      if (!count) return this.ask(d, s);
      if (chosen === "other") set(d, { ...none, requests: count });
      else {
        const share = await s.ask.pick("How many of them are active at the busiest time?", presets.choices.activeShare.map((n) => ({ value: String(n), name: `${n}%` })), d.values["active-share"] ?? "20");
        if (!share) return this.ask(d, s);
        set(d, { ...none, users: count, "active-share": share });
      }
    } else set(d, { ...none, requests: chosen === "none" ? undefined : chosen });
    return "next";
  },
};

const NAME: Question = {
  title: "Name",
  now: (d) => d.values.name ?? nameFor(d.id),
  async ask(d, { ask, store }) {
    const taken = deploymentNames(store);
    const name = await ask.type("Name:", {
      start: d.values.name ?? nameFor(d.id),
      check: (text) => {
        if (taken.includes(text)) return "There is already one with this name.";
        try {
          folderOf(store, text);
          return true;
        } catch (error) {
          return problemOf(error).title;
        }
      },
    });
    if (!name) return "back";
    set(d, { name });
    return "next";
  },
};

const ENGINE: Question = {
  title: "Engine",
  now: (d) => (d.model.gguf ? ENGINE_NAMES.llamacpp : d.values.engine === "best" ? "the best one" : ENGINE_NAMES[(d.values.engine ?? "sglang") as keyof typeof ENGINE_NAMES]),
  async ask(d, s) {
    if (d.model.gguf) {
      s.io.out("GGUF models always use llama.cpp.");
      return "skip";
    }
    const choices = await Promise.all((["sglang", "vllm", "best"] as const).map((e) => judged(d, s, { value: e, name: e === "best" ? "The best one for this" : ENGINE_NAMES[e] }, { engine: e })));
    const chosen = await s.ask.pick("Engine:", choices, d.values.engine ?? s.store.config.engine ?? "sglang");
    if (!chosen) return "back";
    set(d, { engine: chosen });
    return "next";
  },
};

const MEMORY: Question = {
  title: "GPU memory",
  now: (d) => d.values.memory ?? "all that is free",
  async ask(d, s) {
    const text = await s.ask.type("Memory on each GPU, as in 26 GiB or 55%, or all. With an amount, others can use the rest:", {
      start: d.values.memory ?? "all",
      check: (typed) => typed === "all" || (/^\d+(\.\d+)?\s*(Gi?B|%)?$/i.test(typed) && parseFloat(typed) > 0 && !(typed.endsWith("%") && parseFloat(typed) > 100)) || "Type an amount such as 26 GiB or 55%, or all.",
    });
    if (!text) return "back";
    set(d, { memory: text === "all" ? undefined : text });
    d.room = await roomHere(options(d.values), s.io, s.store, true, d.self);
    return "next";
  },
};

const VERSION: Question = {
  title: "Quantization",
  now: (d) => (d.model.gguf ? d.model.gguf.version : d.model.quantizeTo ? `${d.model.quantizeTo}-bit, made by the engine` : "as published"),
  async ask(d, s) {
    let change: Values;
    if (d.model.gguf) {
      const chosen = await s.ask.pick("Version:", d.model.gguf.versions.map((v) => ({ value: v.name, name: v.name, hint: gb(v.bytes) })), d.model.gguf.version);
      if (!chosen) return "back";
      change = { gguf: chosen };
    } else {
      const full = d.values.weights ? await readModel(d.id, s.io) : d.model;
      if (weightBits(full.config) !== 16) {
        s.io.out("This model is already quantized, and is used as it is published.");
        return "skip";
      }
      // A deployment keeps its model here; `switch` puts another in its place.
      const ways = (await quantizations(full, hub(s.io))).filter((q) => !q.id || !d.self);
      if (!ways.length) return "skip";
      const chosen = await s.ask.pick("Quantization (less memory, but answers can be worse):", [
        { value: "16", name: "None, as published", hint: "best quality" },
        ...ways.map((q) => (q.id ? { value: q.id, name: `Another model: ${q.id}`, hint: `${q.method}, ${q.bits}-bit, ready-made` }
          : { value: "8", name: `${q.method}, ${q.bits}-bit`, hint: "about half the memory; made by the engine while loading" })),
      ], d.model.quantizeTo ? "8" : "16");
      if (!chosen) return "back";
      if (chosen.includes("/")) {
        d.model = await readModel(chosen, s.io);
        d.id = chosen;
        const name = freeName(s.store, chosen);
        set(d, { weights: undefined, name: name === nameFor(chosen) ? undefined : name });
        s.io.out(`The model is now ${chosen}.`);
        return "next";
      }
      change = { weights: chosen === "16" ? undefined : chosen };
    }
    d.model = await readModel(d.id, s.io, change);
    set(d, change);
    return "next";
  },
};

const PORT: Question = {
  title: "Port",
  now: (d) => d.values.port ?? "a free one",
  async ask(d, { ask }) {
    const port = await ask.type("Port, or auto for a free one:", {
      start: d.values.port ?? "auto",
      check: (text) => text === "auto" || (/^\d+$/.test(text) && Number(text) >= 1 && Number(text) <= 65535) || "Type a number from 1 to 65535, or auto.",
    });
    if (!port) return "back";
    set(d, { port: port === "auto" ? undefined : port });
    return "next";
  },
};

const KEY: Question = {
  title: "API key",
  now: (d) => ({ none: "none", env: "your own", generate: "a new one" })[d.values["api-key"] ?? ""] ?? (d.self ? "as it is" : "a new one"),
  async ask(d, s) {
    const { ask, io } = s;
    const chosen = await ask.pick("API key:", [
      { value: "generate", name: "Make a new one" },
      { value: "env", name: "My own", hint: io.env.BMM_API_KEY ? "from BMM_API_KEY" : "you type it next" },
      { value: "none", name: "None", hint: "anyone who can reach the port can use the model" },
    ], d.values["api-key"] ?? "generate");
    if (!chosen) return "back";
    if (chosen === "env" && !io.env.BMM_API_KEY) {
      const typed = (await ask.secret("Your API key (8 or more letters, digits, dots, dashes or underscores):"))?.trim();
      if (!typed) return this.ask(d, s);
      if (!/^[\w.-]{8,200}$/.test(typed)) {
        io.out("That key cannot be used. Use 8 to 200 letters, digits, dots, dashes or underscores.");
        return this.ask(d, s);
      }
      // For this program only, as if it had been there from the start.
      io.env.BMM_API_KEY = typed;
    }
    set(d, { "api-key": chosen === "generate" && !d.self ? undefined : chosen });
    return "next";
  },
};

const REPLIES: Question = {
  title: "Tool calls and thinking",
  now: (d) => (d.model.gguf ? "done by llama.cpp" : [
    `tool calls ${d.values["tool-parser"] ?? "auto"}`, `thinking ${d.values["reasoning-parser"] ?? "auto"}`, d.values.deterministic && "same answer every time",
  ].filter(Boolean).join(", ")),
  async ask(d, s) {
    const plan = await planWith(d, s);
    if (d.model.gguf || typeof plan === "string" || !["text", "image"].includes(plan.fit.kind)) {
      s.io.out(d.model.gguf ? "llama.cpp does this by itself." : "This is for models that write text.");
      return "skip";
    }
    const { engine } = plan.fit;
    const what = await s.ask.pick("Change:", [
      { value: "tool", name: "Tool calls", hint: "read them for agents and coding tools" },
      { value: "reasoning", name: "Thinking", hint: "keep thoughts apart from the answer" },
      { value: "same", name: "Same answer every time", hint: d.values.deterministic ? "on; slower" : "off", disabled: engine === "sglang" ? undefined : "SGLang only" },
    ]);
    if (!what) return "back";
    if (what === "same") {
      set(d, { deterministic: d.values.deterministic ? undefined : true });
      return "next";
    }
    const name = what === "tool" ? "tool-parser" : "reasoning-parser";
    const chosen = await s.ask.pick("Parser:", [
      { value: "auto", name: "The one for this model", hint: parserFor(d.model, engine, what) ?? "none is known, so it is left out" },
      { value: "none", name: "None" }, ...parserChoices(engine, what).map((value) => ({ value, name: value })),
    ], d.values[name] ?? "auto");
    if (!chosen) return this.ask(d, s);
    set(d, { [name]: chosen === "auto" ? undefined : chosen });
    return "next";
  },
};

const ADVANCED: Question = {
  title: "Engine options",
  now: (d) => [
    d.values["max-running"] && `${d.values["max-running"]} running at most`, d.values["max-queued"] && `${d.values["max-queued"]} waiting at most`,
    d.values["trust-remote-code"] && "runs the model's own code", d.values.image, d.extra?.join(" "),
  ].filter(Boolean).join(", ") || "none",
  async ask(d, s) {
    const { ask } = s;
    const what = await ask.pick("Engine options, for those who know the engine:", [
      { value: "max-running", name: "Most requests running at once, per copy", hint: d.values["max-running"] ?? "worked out" },
      { value: "max-queued", name: "Refuse requests when this many wait", hint: d.values["max-queued"] ?? "never", disabled: (d.values.engine ?? s.store.config.engine ?? "sglang") !== "sglang" || d.model.gguf ? "SGLang only" : undefined },
      { value: "trust-remote-code", name: "Run code that comes with the model", hint: d.values["trust-remote-code"] ? "yes" : "no; read that code first" },
      { value: "image", name: "Another engine image", hint: d.values.image ?? "the tested one" },
      { value: "extra", name: "Anything else the engine understands", hint: d.extra?.join(" ") ?? "none" },
    ]);
    if (!what) return "back";
    if (what === "trust-remote-code") {
      set(d, { "trust-remote-code": d.values["trust-remote-code"] ? undefined : true });
      return "next";
    }
    if (what === "extra") {
      const text = await ask.type("As on its command line, such as --log-level debug (empty for none):", { start: d.extra?.join(" ") });
      if (text === undefined) return "back";
      d.extra = (text.match(/(?:"[^"]*"|'[^']*'|[^\s"'])+/g) ?? []).map((word) => word.replace(/["']/g, ""));
      return "next";
    }
    const text = await ask.type(what === "image" ? "Image, or default for the tested one:" : "How many? Or default:", {
      start: d.values[what as "image"] ?? "default", check: (typed) => typed === "default" || (what === "image" ? /^\S+$/.test(typed) || "An image name has no spaces." : whole(typed)),
    });
    if (!text) return "back";
    set(d, { [what]: text === "default" ? undefined : text });
    return "next";
  },
};

/** What is asked for every new model. The rest has a default and is reached from the end. */
const STEPS = [VERSION, GPU, CONTEXT, LOAD];
const MORE = [ENGINE, MEMORY, PORT, KEY, REPLIES, ADVANCED];

const options = (values: Values): Request["options"] =>
  Object.fromEntries(KEPT.filter((name) => values[name] !== undefined).map((name) => [name, values[name]!]));

/** Runs one question; an error is shown and leaves the answers as they were. */
async function safely(question: Question, d: Draft, s: Session): Promise<Outcome> {
  const before = { id: d.id, values: { ...d.values }, model: d.model, room: d.room, extra: d.extra };
  try {
    return await question.ask(d, s);
  } catch (error) {
    if (isLeaving(error)) throw error;
    fail(error, s.io, false);
    Object.assign(d, before);
    return "skip";
  }
}

/** Which answer to change; undefined to go back. */
const pickAnswer = async (questions: Question[], d: Draft, { ask }: Session): Promise<Question | undefined> => {
  const title = await ask.pick("Change which answer?", questions.map((q) => ({ value: q.title, name: q.title, hint: q.now(d) })));
  return questions.find((q) => q.title === title);
};

async function askModel({ io, ask, store }: Session, message: string): Promise<string | undefined> {
  const here = storedModels(store);
  return ask.find(message, async (typed, signal) => {
    const text = typed.trim().replace(/^https:\/\/huggingface\.co\//, "").replace(/\/+$/, "");
    const words = text.toLowerCase().split(/\s+/);
    const local: Choice[] = here.filter((m) => words.every((w) => m.id.toLowerCase().includes(w))).map((m) => ({ value: m.id, name: m.id, hint: "already downloaded" }));
    if (text.length < 2) return local;
    // Only once the typing pauses.
    await new Promise((resolve) => setTimeout(resolve, 300));
    if (signal.aborted) return [];
    const access: typeof fetch = (url, init) => (io.fetch ?? fetch)(url, { ...init, signal });
    let found: Choice[] = [];
    let problem = "";
    try {
      found = (await searchModels(text, { token: io.env.HF_TOKEN || undefined, fetch: access, limit: 20 }))
        .map((h) => ({ value: h.id, name: h.id, hint: aboutHit(h), disabled: h.use === "no" ? `${h.what}: cannot run here` : undefined }));
    } catch (error) {
      problem = problemOf(error).title;
    }
    const all = [...local, ...found.filter((f) => !local.some((l) => l.value === f.value))];
    if (/^[\w.-]+\/[\w.-]+$/.test(text) && !all.some((c) => c.value.toLowerCase() === text.toLowerCase())) all.push({ value: text, name: text, hint: "exactly this name" });
    if (!all.length && problem) throw new Error(problem);
    return all;
  });
}

async function loadModel(s: Session): Promise<void> {
  const { io, ask, store } = s;
  for (;;) {
    const id = await askModel(s, "Model (type to search Hugging Face):");
    if (!id) {
      s.ended = "cancelled";
      return;
    }
    let d: Draft;
    try {
      io.out("Reading the model and this machine...");
      const [model, room] = await Promise.all([readModel(id, io), roomHere({}, io, store, true)]);
      const name = freeName(store, id);
      d = { id, model, room, values: name === nameFor(id) ? {} : { name } };
    } catch (error) {
      fail(error, io, false);
      continue;
    }
    if ((await answerAll(d, s)) !== "back") return;
  }
}

/** The questions in order, then the plan and what to do with it. "back" returns to the choice of a model. */
async function answerAll(d: Draft, s: Session): Promise<"done" | "back"> {
  let at = 0;
  let way = 1;
  for (;;) {
    for (; at < STEPS.length; at += way) {
      if (at < 0) return "back";
      const outcome = await safely(STEPS[at]!, d, s);
      if (outcome !== "skip") way = outcome === "back" ? -1 : 1;
    }
    const next = await review(d, s);
    if (next === "done") return "done";
    [at, way] = [STEPS.length - 1, -1];
  }
}

async function review(d: Draft, s: Session): Promise<"done" | "back"> {
  const { io, ask } = s;
  for (;;) {
    let prepared: Awaited<ReturnType<typeof prepareRun>> = null;
    io.out("");
    try {
      // Kept separate from the start, so that one that cannot start now is still shown.
      prepared = await prepareRun(d.id, d.values, { ...io, engineOptions: d.extra }, true);
      if (prepared) io.out(prepared.view);
    } catch (error) {
      fail(error, io, false);
    }
    const args = ["run", d.id, ...flags(d.values)];
    const blocked = prepared?.made.blocked.join("; ");
    io.out("");
    const choice = await ask.pick(prepared ? `Load it as "${prepared.name}"?` : "This does not work as it is.", [
      ...(prepared ? [
        { value: "load", name: "Load it", hint: "download what is missing and start", disabled: blocked ? `not now: ${blocked}` : undefined },
        { value: "files", name: "Only write the files", hint: "start nothing" },
      ] : []),
      { value: "change", name: "Change an answer" },
      { value: "cancel", name: "Cancel" },
    ]);
    if (!choice) return "back";
    if (choice === "cancel") {
      s.ended = "cancelled";
      io.out("Cancelled. Nothing was done.");
      return "done";
    }
    if (choice === "change") {
      const question = await pickAnswer([...STEPS, NAME, ...MORE], d, s);
      if (question) await safely(question, d, s);
      continue;
    }
    io.out(`The same as: ${commandLine([...args, ...(choice === "files" ? ["--no-start"] : []), ...afterDashes(d.extra)])}\n`);
    try {
      if (choice === "files") writeRun(prepared!, io);
      else await startRun(prepared!, io);
      s.ended = "done";
    } catch (error) {
      s.ended = "failed";
      fail(error, io, false);
    }
    return "done";
  }
}

async function run(args: string[], s: Session): Promise<void> {
  s.io.out(`${quiet(`The same as: ${commandLine(args)}`, s.io.screen)}\n`);
  let said = false;
  const code = await s.execute(args, { ...s.io, err: (line) => { said ||= line.startsWith("Error:"); s.io.err(line); } });
  // The check of the machine ends with 1 when something is missing, which its list shows.
  s.ended = code === 0 ? "done" : said ? "failed" : args[0] === "doctor" ? "attention" : "cancelled";
}

/** Several models that share the GPUs: which, what each must hold, and where the files go. */
async function several(s: Session): Promise<void> {
  const { io, ask, store } = s;
  const chosen: string[] = [];
  for (;;) {
    const id = await askModel(s, `Model ${chosen.length + 1} (type to search Hugging Face):`);
    if (!id) return;
    const requests = await ask.type(`Requests at once for ${id}:`, { start: "4", check: whole });
    if (!requests) return;
    chosen.push(`${id},requests=${number(requests, "requests")}`);
    if (chosen.length < 2) continue;
    const more = await ask.pick(`${chosen.length} models. Add another?`, [{ value: "no", name: "No, go on" }, { value: "yes", name: "Yes" }]);
    if (!more) return;
    if (more === "no") break;
  }
  await run(["together", ...chosen], s);
  if (s.ended !== "done") return;
  s.ended = "cancelled";
  const taken = deploymentNames(store);
  let name = "together";
  for (let i = 2; taken.includes(name); i++) name = `together-${i}`;
  const next = await ask.pick(`Set them up as "${name}"?`, [
    { value: "load", name: "Load them", hint: "download what is missing and start" },
    { value: "files", name: "Only write the files", hint: "start nothing" },
    { value: "", name: "Cancel" },
  ]);
  if (!next) return;
  const port = await freePort(store, contextOf(io).system, store.config.port ?? 11502, chosen.length);
  await run(["together", ...chosen, "--out", folderOf(store, name), "--model-path", store.models, "--environment", name, "--port", String(port)], s);
  if (next === "load") for (const step of ["download", "up"]) {
    // Each step sets it.
    if ((s.ended as Ending) !== "done") return;
    await run([step, name], s);
  }
}

/** Made here, and so with settings that can be changed. */
const own = (o: Overview) => !("container" in o);

async function pickDeployment(s: Session, message: string, all: Overview[], only: (o: Overview) => boolean = () => true): Promise<Overview | undefined> {
  const able = all.filter(only);
  if (all.length === 1 && able.length === 1) return able[0];
  const name = await s.ask.pick(message, all.map((o) => ({ value: o.name, name: o.name, hint: `${o.model ?? ""}  ${o.state}`, disabled: only(o) ? undefined : o.state })));
  return all.find((o) => o.name === name);
}

async function tryIt(s: Session, all: Overview[]): Promise<void> {
  const one = await pickDeployment(s, "Which one?", all, isUp);
  if (!one) return;
  for (;;) {
    const prompt = await s.ask.type(`Prompt for ${one.name} (Enter alone to stop):`);
    if (!prompt) return;
    await run(["try", one.name, prompt], s);
  }
}

async function changeIt(s: Session, all: Overview[]): Promise<void> {
  const { io, ask, store } = s;
  const one = await pickDeployment(s, "Which one?", all.filter(own));
  if (!one) return;
  const what = await ask.pick(`${one.name}:`, [
    { value: "change", name: "Change its settings", hint: "the same model" },
    { value: "switch", name: "Put another model in its place", hint: "the same name, port and key" },
  ]);
  if (!what) return;
  if (what === "switch") {
    const id = await askModel(s, "New model (type to search Hugging Face):");
    if (id) await run(["switch", one.name, id], s);
    return;
  }
  const folder = folderOf(store, one.name);
  const { model: id, options: before, engineOptions } = readRequest(folder);
  const [self] = await overviewOf(one.name, folder, contextOf(io).system);
  const [model, room] = await Promise.all([readModel(id, io, before as Values), roomHere(before, io, store, true, self)]);
  const d: Draft = { id, model, room, self, extra: engineOptions, values: { ...before } as Values };
  const questions = [...STEPS, ...MORE];
  for (;;) {
    const extra = d.extra?.join(" ") === engineOptions.join(" ") ? [] : ["--", ...(d.extra ?? [])];
    const changed = [...differing(before, d.values), ...extra];
    const title = await ask.pick(`Change what in ${one.name}?`, [
      ...questions.map((q) => ({ value: q.title, name: q.title, hint: q.now(d) })),
      { value: "go", name: "Show what would change, and go on", disabled: changed.length ? undefined : "nothing is changed yet" },
    ], changed.length ? "go" : undefined);
    if (!title) return;
    if (title === "go") return run(["change", one.name, ...changed], s);
    await safely(questions.find((q) => q.title === title)!, d, s);
  }
}

/** The options that turn the earlier answers into these. */
function differing(before: Request["options"], now: Values): string[] {
  const change: Values = {};
  for (const name of new Set([...Object.keys(before), ...Object.keys(now)]) as Set<keyof Values>) {
    const value = now[name];
    if (value !== (before as Values)[name]) Object.assign(change, { [name]: value ?? "default" });
  }
  return flags(change);
}

async function handle(s: Session, all: Overview[]): Promise<void> {
  const one = await pickDeployment(s, "Which one?", all);
  if (!one) return;
  const up = isUp(one);
  const command = await s.ask.pick(`${one.name} (${one.state}):`, [
    { value: "stats", name: "Live numbers", hint: "requests running and waiting, tokens per second", disabled: one.state === "ready" || one.state === "running" ? undefined : "it is not ready" },
    { value: "connect", name: "Use it in my app", hint: "address, port, model name, key and code", disabled: one.port === null ? "it has no port that can be reached" : undefined },
    { value: "logs", name: "Read its log" },
    { value: "status", name: "See its containers" },
    { value: "up", name: "Start", disabled: up ? "it is running" : undefined },
    { value: "stop", name: "Stop", disabled: up ? undefined : "it is not running" },
    { value: "restart", name: "Restart", disabled: up ? undefined : "it is not running" },
    { value: "key", name: "Change its API key", disabled: own(one) ? undefined : "not made by bring-me-model" },
    { value: "benchmark", name: "Measure its speed", hint: "takes some minutes", disabled: !own(one) ? "not made by bring-me-model" : one.state === "ready" ? undefined : "it is not ready" },
    { value: "remove", name: "Remove", hint: "the downloaded model stays", disabled: own(one) ? undefined : "not made by bring-me-model" },
  ]);
  if (command === "key") return changeKeyOf(s, one.name);
  if (command === "connect") {
    await run(["connect", one.name], s);
    if (own(one) && s.ended === "done" && (await s.ask.pick("Show the API key here?", [{ value: "no", name: "No" }, { value: "yes", name: "Yes", hint: "anyone who sees this screen sees it" }])) === "yes") await run(["connect", one.name, "--show-key"], s);
    return;
  }
  if (command) await run([command, one.name], s);
}

async function changeKeyOf(s: Session, name: string): Promise<void> {
  const how = await s.ask.pick("New API key:", [{ value: "generate", name: "Make one for me" }, { value: "own", name: "Type my own" }]);
  if (!how) return;
  if (how === "generate") return run(["change", name, "--api-key", "generate"], s);
  const key = await s.ask.secret("Your key (8 to 200 letters, digits, dots, dashes or underscores):");
  if (!key) return;
  const typed: Session = { ...s, io: { ...s.io, env: { ...s.io.env, BMM_API_KEY: key } } };
  await run(["change", name, "--api-key", "env"], typed);
  s.ended = typed.ended;
}

/** Whether a machine that is not this one could run a model. Nothing is asked of that machine. */
async function elsewhere(s: Session): Promise<void> {
  const { ask, io } = s;
  const id = await askModel(s, "Model (type to search Hugging Face):");
  if (!id) return;
  const how = await ask.pick("What does the other machine have?", [
    { value: "gpu", name: "I know its GPUs" },
    { value: "report", name: "I have its report", hint: "made there with: bring-me-model probe --out report.json" },
  ]);
  if (!how) return;
  let machine: string[];
  if (how === "report") {
    const file = await ask.type("The report's file:");
    if (!file) return;
    machine = ["--specs", file];
  } else {
    const { gpus } = data("gpus.json") as GpuTable;
    const gpu = await ask.pick("GPU:", gpus.map((g) => ({ value: g.name, name: g.name.replace(/^NVIDIA /, ""), hint: `${g.memoryGB} GB` })));
    const count = gpu && (await ask.pick("How many?", ["1", "2", "4", "8"].map((n) => ({ value: n, name: n }))));
    if (!count) return;
    machine = ["--gpu", gpu.replace(/^NVIDIA /, ""), "--gpu-count", count];
  }
  const model = await readModel(id, io);
  const context = kindOf(model) === "speech" ? "" : await ask.pick("Longest prompt and reply together, in tokens:", contextChoices(model, presets).filter((c) => c.enabled).map((c) => ({ value: String(c.tokens), name: tokens(c.tokens) })), "32768");
  if (context === undefined) return;
  await run(["plan", id, ...machine, ...(context ? ["--context", context] : []), "--engine", "best"], s);
}

async function models(s: Session): Promise<void> {
  await run(["models"], s);
  const all = storedModels(s.store);
  if (!all.length) return;
  const id = await s.ask.pick("Remove one?", [
    { value: "", name: "No, go back" },
    ...all.map((m) => ({ value: m.id, name: m.id, hint: gb(m.bytes), disabled: m.usedBy.length ? `used by ${m.usedBy.join(", ")}` : undefined })),
  ]);
  if (id) await run(["models", "remove", id], s);
}

/** This machine in a few lines. What cannot be read is said, and stops nothing. */
async function overview({ io, store }: Session): Promise<{ all: Overview[]; text: string; key: string }> {
  const { system } = contextOf(io);
  const [gpus, servers] = await Promise.allSettled([gpuStates(system), allServers(store, system)]);
  const lines: string[] = [];
  if (gpus.status === "rejected") lines.push("The GPUs could not be read. Choose Check this machine to see why.");
  else for (const g of gpus.value) lines.push(`GPU ${g.index}  ${g.name.replace(/^NVIDIA /, "")}  ${gib(g.usedMiB)} of ${gib(g.totalMiB)} GiB used${g.usedMiB <= BUSY_MIB ? ", free" : ""}`);
  lines.push("");
  const all = servers.status === "fulfilled" ? servers.value : [];
  if (servers.status === "rejected") lines.push("What is loaded could not be read. Choose Check this machine to see why.");
  else if (!all.length) lines.push("Nothing is loaded yet. Choose Load a model and name one from Hugging Face.");
  const title = (o: Overview) => o.model?.replace(/\/+$/, "").split("/").at(-1) ?? "";
  const wide = (of: (o: Overview) => string) => Math.max(0, ...all.map((o) => of(o).length));
  const names = wide((o) => o.name), titles = wide(title), states = wide((o) => o.state);
  for (const o of all) lines.push(`${o.name.padEnd(names)}  ${title(o).padEnd(titles)}  ${o.state.padEnd(states)}${o.port ? `  port ${o.port}` : ""}${own(o) ? "" : "  *"}`);
  if (!all.every(own)) lines.push(quiet("* made without bring-me-model", io.screen));
  // Memory moves a little all the time; that alone is no news.
  const used = gpus.status === "fulfilled" ? gpus.value.map((g) => Math.round(g.usedMiB / 2048)) : [];
  return { all, text: lines.join("\n"), key: JSON.stringify([used, all.map((o) => [o.name, o.model, o.state, o.port])]) };
}

/** For a person who typed no command: asks step by step until they leave. */
export async function guided(io: Io, execute: Execute): Promise<number> {
  io.out(`\n${opening(io.screen)}`);
  let shown = "";
  for (let last: string | undefined; ;) {
    const s: Session = { io, ask: io.prompts!, store: openStore(io.env), execute, ended: "cancelled" };
    const { all, text, key } = await overview(s);
    // Said again only when something is different.
    if (key !== shown) io.out(`\n${shown ? `${heading("Now", io.screen)}\n` : ""}${text}`);
    shown = key;
    io.out("");
    const none = all.length ? undefined : "nothing is loaded yet";
    const choices: Choice[] = [
      { value: "load", name: "Load a model" },
      { value: "several", name: "Load several models that share the GPUs" },
      { value: "try", name: "Try a model", disabled: none ?? (all.some(isUp) ? undefined : "none is running") },
      { value: "change", name: "Change or switch a model", disabled: none ?? (all.some(own) ? undefined : "none was made by bring-me-model") },
      { value: "handle", name: "Logs, start, stop or remove", disabled: none },
      { value: "models", name: "Downloaded models" },
      { value: "gpus", name: "See the GPUs" },
      { value: "doctor", name: "Check this machine" },
      { value: "elsewhere", name: "Will a model run on another machine?" },
      { value: "issue", name: "Raise an issue", hint: "on GitHub" },
      { value: "help", name: "Show all commands" },
      ...(io.clear ? [{ value: "clear", name: "Clear the screen" }] : []),
      { value: "leave", name: "Leave" },
    ];
    const choice = await s.ask.pick("What would you like to do?", choices, last, true);
    if (!choice || choice === "leave") return 0;
    if (choice === "clear") {
      io.clear!();
      io.out(opening(io.screen));
      shown = "";
      continue;
    }
    last = choice;
    const title = choices.find((c) => c.value === choice)!.name;
    io.out(heading(title, io.screen));
    try {
      if (choice === "load") await loadModel(s);
      else if (choice === "several") await several(s);
      else if (choice === "try") await tryIt(s, all);
      else if (choice === "change") await changeIt(s, all);
      else if (choice === "handle") await handle(s, all);
      else if (choice === "models") await models(s);
      else if (choice === "elsewhere") await elsewhere(s);
      else await run([choice === "help" ? "--help" : choice], s);
    } catch (error) {
      if (isLeaving(error)) throw error;
      s.ended = "failed";
      fail(error, io, false);
    }
    io.out(`\n${ending(s.ended, title, io.screen)}`);
  }
}
