import { existsSync } from "node:fs";
import { join } from "node:path";
import {
  accessText, addressOf, answer, canGenerate, copyName, countsText, defaultImage, sampleCode, deploymentFiles, ENGINE_NAMES, parserText, parseSpecs, Problem, searchModels,
  type FoundModel, type MachineSpecs, type ModelInfo, type Plan,
} from "@bring-me-model/core";
import {
  accessOf, allServers, BUSY_MIB, changeKey, checkMachine, deploymentNames, findFolder, findServer, folderOf, freeBytes, freePort, gpuStates, hasImage, isUp, keyOf, launch, nameFor, openStore,
  overviewOf, overviews, portsInStore, promisedMiB, readFiles, readLive, readRequest, realSystem, speedOf, removeDeployment, removeModel, replace, saveConfig, sizeOfFolder,
  storedModels, tryModel, tryOther, usersOf, withRequest, writeFiles, type Config, type Overview, type Request, type Store,
} from "@bring-me-model/runner";
import { answering, apiKeyOf, askOnTerminal, baselineOf, makePlan, memoryOf, number, probe, readModel, report, type Io, type Values } from "./common.js";

export const contextOf = (io: Io) => ({ system: io.system ?? realSystem, confirm: io.confirm ?? askOnTerminal, log: io.out });
export const gb = (bytes: number) => `${(bytes / 2 ** 30).toFixed(bytes < 10 * 2 ** 30 ? 1 : 0)} GiB`;
export const gib = (mib: number) => (mib / 1024).toFixed(1);

/** Options that describe a deployment and are kept with it. Those of the machine or of one command are not. */
const NEED = ["workload", "requests", "users", "active-share", "input", "output", "input-letters", "output-letters", "images", "audio-seconds", "min-speed", "rate", "first-token"] as const;
const PLACE = ["port", "served-name", "environment", "gpu-id"] as const;
const SETUP = ["engine", "image", "context", "parallel", "tp", "dp", "fp8-kv", "memory", "weights", "gguf", "max-running", "max-queued", "trust-remote-code", "tool-parser", "reasoning-parser", "deterministic"] as const;
export const KEPT = [...NEED, ...PLACE, ...SETUP] as const;
/** Giving one takes back the others of its group. */
const INSTEAD: (typeof KEPT[number])[][] = [
  ["requests", "users"], ["input", "input-letters"], ["output", "output-letters"], ["weights", "gguf"], ["parallel", "tp"], ["parallel", "dp"],
];
/** These belong to planning for another machine, which cannot be started here. */
const ELSEWHERE = ["gpu", "gpu-count", "gpu-memory", "gpu-bandwidth", "specs", "gpus", "out", "model-path"] as const;

type Options = Request["options"];
const pick = (values: Values, names: readonly (typeof KEPT[number])[]): Options =>
  Object.fromEntries(names.filter((name) => values[name] !== undefined).map((name) => [name, values[name]!]));

/** Earlier options with the new ones over them. "default" takes one back. */
export function merge(earlier: Options, given: Options): Options {
  const all = { ...earlier };
  for (const name of Object.keys(given) as (typeof KEPT[number])[]) {
    for (const group of INSTEAD) if (group.includes(name)) for (const other of group) if (other !== name && given[other] === undefined) delete all[other];
    if (given[name] === "default" || given[name] === false) delete all[name];
    else all[name] = given[name]!;
  }
  if (all.users === undefined) delete all["active-share"];
  return all;
}

function refuseElsewhere(command: string, values: Values): void {
  const wrong = ELSEWHERE.find((name) => values[name] !== undefined);
  if (wrong) throw new Problem("INPUT", `${command} does not take --${wrong}.`, { why: "It works on this machine and in your storage folder.", next: "Use plan or generate for another machine, --gpu-id to choose a GPU here, and config folder to change where files are kept." });
}

export const aboutHit = (h: FoundModel): string => `${h.what}, ${h.downloads.toLocaleString("en")} downloads${h.gated ? ", needs permission" : ""}`;

/** A full model name from what was typed. Only a person can choose from a search; a script is told the choices. */
async function chooseModel(text: string, values: Values, io: Io): Promise<string> {
  const id = text.replace(/^https:\/\/huggingface\.co\//, "").replace(/\/+$/, "");
  if (id.includes("/")) return id;
  const hits = (await searchModels(id, { token: io.env.HF_TOKEN || undefined, fetch: io.fetch, limit: 8 })).filter((hit) => hit.use === "yes");
  if (!hits.length) throw new Problem("MODEL-NOT-FOUND", `No model that can run here was found for "${id}".`, { next: `Try other words, or see all results with: bring-me-model search ${id}` });
  if (!io.prompts || values.yes) {
    throw new Problem("MODEL-NAME", `"${id}" is not a full model name.`, { why: `Did you mean one of these? ${hits.slice(0, 5).map((h) => h.id).join(", ")}`, next: "Give the name with its organisation, as in Qwen/Qwen3-8B." });
  }
  const chosen = await io.prompts.pick(`Models for "${id}", which nobody has reviewed:`, hits.map((h) => ({ value: h.id, name: h.id, hint: aboutHit(h) })));
  if (!chosen) throw new Problem("INPUT", "No model was chosen.", { next: "Nothing was done." });
  return chosen;
}

export interface Room {
  specs: MachineSpecs;
  /** Why it could not be started now; only a dry run goes on in spite of it. */
  blocked: string[];
  /** GPUs that were left out because they are not free. */
  leftOut: number;
  /** Every GPU here, and why it is not free. */
  all: { index: number; name: string; reason?: string }[];
  /** The same GPUs with the memory that a model with an amount of its own could have. */
  machine: MachineSpecs;
}

/** This machine with only the GPUs that may be used. Those of `self` count as empty, because it makes room first. */
export async function roomHere(options: Options, io: Io, store: Store, dry: boolean, self?: Overview): Promise<Room> {
  const { system } = contextOf(io);
  const specs = parseSpecs(io.probe?.() ?? probe());
  const [states, others] = await Promise.all([gpuStates(system), overviews(store, system)]);
  const own = self && isUp(self) ? self.gpuIds : [];
  const used = new Map(states.map((g) => [g.index, g.usedMiB]));
  const taken = new Map<number, string>();
  const amount = memoryOf(options.memory as string | undefined);
  // With an amount, a GPU is free when it has that much, also beside others.
  const left = new Map<number, number>();
  for (const { index, memoryTotalMiB: total, memoryFreeMiB } of specs.gpus) {
    const beside = others.filter((o) => isUp(o) && o.name !== self?.name && o.gpuIds.includes(index));
    const promised = beside.reduce((sum, o) => sum + (o.memoryMiB ?? 0), 0);
    const back = own.includes(index) ? self!.heldMiB?.[index] ?? self!.memoryMiB ?? Math.max(0, (used.get(index) ?? 0) - promised) : 0;
    // Running models may not have taken yet what they were given.
    const free = Math.max(0, Math.min(memoryFreeMiB + back - promisedMiB(beside, index), total - promised));
    left.set(index, free);
    if (!amount) continue;
    const need = Math.min(total, amount.unit === "%" ? (amount.value / 100) * total : amount.value * 1024);
    const loading = beside.find((o) => o.state !== "ready" && o.memoryMiB === null);
    if (loading) taken.set(index, `${loading.name} is starting on GPU ${index} and may take the rest of it`);
    else if (free < need) taken.set(index, `GPU ${index} has ${gib(free)} GiB free, and ${gib(need)} GiB are asked for`);
  }
  if (!amount) for (const g of states) if (g.usedMiB - (own.includes(g.index) ? self!.heldMiB?.[g.index] ?? self!.memoryMiB ?? g.usedMiB : 0) > BUSY_MIB) taken.set(g.index, `${gib(g.usedMiB)} GiB of GPU ${g.index} are in use`);
  if (!amount) for (const o of others) if (isUp(o) && o.name !== self?.name) for (const id of o.gpuIds) taken.set(id, `GPU ${id} is used by your deployment ${o.name}`);
  const given = options["gpu-id"] as string | undefined;
  const wanted = given?.split(",").map((text) => {
    if (!/^\d+$/.test(text.trim())) throw new Problem("INPUT", `--gpu-id cannot be "${given}".`, { next: "Use the numbers from: bring-me-model gpus, as in --gpu-id 0 or --gpu-id 0,1" });
    return Number(text);
  });
  const missing = wanted?.find((id) => !specs.gpus.some((g) => g.index === id));
  if (missing !== undefined) throw new Problem("GPU-MISSING", `This machine has no GPU ${missing}.`, { why: `It has ${specs.gpus.map((g) => g.index).join(", ") || "none"}.` });
  if (!specs.gpus.length) throw new Problem("GPU-MISSING", "No NVIDIA GPU was found on this machine.", { next: "Use plan with --gpu to plan for another one." });
  const considered = specs.gpus.filter((g) => !wanted || wanted.includes(g.index));
  const free = considered.filter((g) => !taken.has(g.index));
  const reasons = considered.filter((g) => taken.has(g.index)).map((g) => taken.get(g.index)!);
  const short = wanted ? reasons.length > 0 : !free.length;
  if (short && !dry) throw new Problem("GPU-BUSY", wanted ? "That GPU is not free." : "No GPU is free.", { why: `${reasons.join("; ")}. Nothing was started.`, next: "Wait until it is free, stop what uses it, or add --dry-run to only see the plan." });
  const gpus = amount ? (short ? considered : free).map((g) => ({ ...g, memoryFreeMiB: short ? g.memoryTotalMiB : left.get(g.index)! })) : (short ? considered : free).map((g) => (own.includes(g.index) || short ? { ...g, memoryFreeMiB: Math.min(g.memoryTotalMiB, g.memoryFreeMiB + (used.get(g.index) ?? 0)) } : g));
  return { machine: { ...specs, gpus: specs.gpus.map((g) => ({ ...g, memoryFreeMiB: left.get(g.index)! })) }, specs: { ...specs, gpus }, blocked: short ? reasons : [], leftOut: short ? 0 : reasons.length, all: specs.gpus.map((g) => ({ index: g.index, name: g.name, reason: taken.get(g.index) })) };
}

export interface Made {
  model: ModelInfo;
  plan: Plan;
  specs: MachineSpecs;
  /** Those it starts with, with the request in the record. */
  files: Record<string, string>;
  notes: string[];
  port: number;
  image: string;
  blocked: string[];
}

/** Plans on this machine and makes the files; null when the answer is No, which is then shown. */
async function make(name: string, request: Request, key: string | undefined, io: Io, store: Store, dry: boolean, self?: Overview): Promise<Made | null> {
  const { system } = contextOf(io);
  const options = { ...request.options };
  const model = await readModel(request.model, io, options as Values);
  // Your default is for models that let you choose.
  if (options.engine === undefined && store.config.engine && !model.gguf) options.engine = store.config.engine;
  const room = await roomHere(options, io, store, dry, self);
  let made = await makePlan(request.model, options as Values, io, { model, specs: selfFirst(room.specs, self) });
  if (!canGenerate(made.plan) && self) made = await makePlan(request.model, options as Values, io, { model, specs: room.specs });
  const { plan } = made;
  if (!canGenerate(plan)) {
    report(plan, model, made.specs, options as Values, io);
    if (room.leftOut) io.err("Only the GPUs that are free now were considered.");
    return null;
  }
  const wish = number(options.port as string | undefined, "port");
  const port = wish ?? (await freePort(store, system, store.config.port ?? 11502));
  if (wish !== undefined && wish !== self?.port) {
    const reserved = portsInStore(store, name).includes(wish);
    if (reserved || !(await system.portFree(wish))) {
      if (!dry) throw new Problem("PORT-USED", `Port ${wish} is already ${reserved ? "taken by another deployment" : "in use"}.`, { why: "Nothing was started.", next: "Choose another one with --port, or leave it out to get a free one." });
      room.blocked.push(`port ${wish} is taken`);
    }
  }
  const { fit } = plan;
  const { files, warnings, actions } = deploymentFiles(baselineOf(fit.engine), model, plan, made.specs, {
    port, environment: (options.environment as string | undefined) ?? name, servedModelName: (options["served-name"] as string | undefined) ?? name, modelPath: store.models,
    engineImage: options.image as string | undefined, maxRunningRequests: number(options["max-running"] as string | undefined, "max-running"),
    maxQueuedRequests: number(options["max-queued"] as string | undefined, "max-queued"), trustRemoteCode: options["trust-remote-code"] === true, apiKey: key,
    engineOptions: request.engineOptions, ...answering(options as Values),
  });
  // Kept as decided, so that a later change does not decide it anew.
  const kept: Options = { ...options, port: String(port), engine: fit.engine, ...(options.engine === "best" ? { tp: String(fit.tpSize), dp: String(fit.dpSize) } : {}) };
  if (options.engine === "best") delete kept.parallel;
  return {
    model, plan, specs: made.specs, port, image: (options.image as string | undefined) ?? defaultImage(fit.engine), blocked: room.blocked,
    files: withRequest(files, { ...request, options: kept }),
    notes: [...new Set([...actions.map((a) => `Before you start: ${a}`), ...warnings])],
  };
}

/** A changed deployment stays on its GPUs when it can. */
export const selfFirst = (specs: MachineSpecs, self?: Overview): MachineSpecs => {
  const own = specs.gpus.filter((g) => self?.gpuIds.includes(g.index));
  return own.length ? { ...specs, gpus: own } : specs;
};

/** What will happen, in one view. Refuses when the disk cannot hold the model. */
async function describe(made: Made, folder: string, key: string | undefined, io: Io, store: Store): Promise<string> {
  const { model, plan, port, image } = made;
  const { fit } = plan;
  const bytes = model.gguf?.bytes ?? model.fileBytes ?? 0;
  const path = join(store.models, model.id);
  const present = sizeOfFolder(path);
  const free = freeBytes(store.models);
  const copyMiB = fit.quantized?.copyMiB ?? 0;
  const copy = join(store.models, copyName(model.id));
  const copied = copyMiB > 0 && existsSync(join(copy, "config.json"));
  const missing = Math.max(0, bytes - present);
  const making = copied ? 0 : copyMiB * 1024 ** 2;
  if (making && missing + making > free) made.blocked.push(`the model and its 8-bit copy need ${gb(missing + making)} and ${gb(free)} are free in ${store.models}`);
  else if (missing > free) made.blocked.push(`the model needs ${gb(missing)} and ${gb(free)} are free in ${store.models}`);
  const { headline, because } = answer(plan);
  const users = usersOf(store, model.id).filter((u) => u.revision !== model.revision && join(store.deployments, u.name) !== folder);
  if (users.length) made.notes.push(`${users.map((u) => u.name).join(", ")} was made for an older version of this model, and gets the new files at its next start.`);
  const rows: [string, string][] = [
    ["Model", `${model.id}${model.gguf ? ` ${model.gguf.version}` : ""}`],
    ["Engine", `${ENGINE_NAMES[fit.engine]}${(await hasImage(contextOf(io).system, image)) ? "" : `. Its image is not here yet and is downloaded too, often 10 GB or more: ${image}`}`],
    ["GPU", fit.gpuIds.map((id) => `${id} (${made.specs.gpus.find((g) => g.index === id)!.name.replace(/^NVIDIA /, "")})`).join(", ")],
    ...(fit.memoryMiB === null ? [] : [["Memory", `${gib(fit.memoryMiB)} GiB${fit.gpuIds.length > 1 ? " on each GPU" : ""}; the rest is left to others`] as [string, string]]),
    ["Port", `${port}, on all network interfaces, ${key ? "with an API key" : "WITHOUT an API key: anyone who can reach it can use it"}`],
    ["Limits", `${fit.contextLength} tokens a request`],
    ...(parserText(made.files["compose.yaml"]!, plan) ? [["Replies", parserText(made.files["compose.yaml"]!, plan)] as [string, string]] : []),
    ["Answer", `${headline} ${because}`],
    ...(countsText(plan) ? [["At once", countsText(plan)] as [string, string]] : []),
    ["Files", folder],
    ["Download", missing > bytes * 0.02 || !bytes ? `${bytes ? gb(missing) : "size unknown"} to ${path}` : `nothing large; the model is already in ${path}`],
    ...(copyMiB ? [["8-bit", copied ? `the copy is already in ${copy}` : `a copy of this model is made once, after the download: ${gb(making)} to ${copy}. It takes some minutes and no GPU`] as [string, string]] : []),
  ];
  return [...rows.map(([title, text]) => `${title.padEnd(9)} ${text}`), ...made.notes.map((note) => `Note: ${note}`)].join("\n");
}

const cannotStart = ({ blocked }: Made) => new Problem("STATE", "This cannot be started now.", { why: `${blocked.join("; ")}.`.replace(/^./, (c) => c.toUpperCase()), next: "Nothing was changed. Free what is in the way, or choose another GPU, port or folder." });

/** A name for one more deployment of a model. */
export function freeName(store: Store, id: string): string {
  const taken = deploymentNames(store);
  let name = nameFor(id);
  for (let i = 2; taken.includes(name); i++) name = `${nameFor(id).slice(0, 60)}-${i}`;
  return name;
}

export interface Prepared {
  name: string;
  folder: string;
  made: Made;
  /** The whole plan as text. */
  view: string;
}

/** Everything about a new deployment, with nothing written yet; null when the answer is No, which is then shown. */
export async function prepareRun(id: string, values: Values, io: Io, dry: boolean): Promise<Prepared | null> {
  const store = openStore(io.env);
  const name = values.name ?? nameFor(id);
  const folder = folderOf(store, name);
  if (deploymentNames(store).includes(name)) await assertUnfinished(name, folder, id, io);
  const request: Request = { model: id, options: merge({}, pick(values, KEPT)), engineOptions: io.engineOptions ?? [] };
  const key = apiKeyOf(values, io);
  const made = await make(name, request, key, io, store, dry);
  return made && { name, folder, made, view: await describe(made, folder, key, io, store) };
}

export async function startRun({ name, folder, made }: Prepared, io: Io): Promise<void> {
  await launch(folder, made.files, contextOf(io));
  io.out(`Try it: bring-me-model try ${name} "Hello"\nThe files are in ${folder}. See them all with: bring-me-model list`);
}

export function writeRun({ name, folder, made }: Prepared, io: Io): void {
  writeFiles(folder, made.files);
  io.out(`Wrote the files in ${folder}. Nothing was started.${made.blocked.length ? ` In the way now: ${made.blocked.join("; ")}.` : ""}`);
  io.out(`When you want it: bring-me-model download ${name}, then bring-me-model up ${name}`);
}

export async function runCommand(text: string, values: Values, io: Io): Promise<number> {
  refuseElsewhere("run", values);
  const context = contextOf(io);
  const dry = values["dry-run"] === true;
  const filesOnly = values.start === false;
  const prepared = await prepareRun(await chooseModel(text, values, io), values, io, dry || filesOnly);
  if (!prepared) return 2;
  const { name, made, view } = prepared;
  if (dry) {
    io.out(view);
    io.out("\nNothing was written or started. Leave out --dry-run to do it.");
    if (!made.blocked.length) return 0;
    throw cannotStart(made);
  }
  if (made.blocked.length && !filesOnly) throw cannotStart(made);
  if (!(await context.confirm(`${view}\n\n${filesOnly ? `This writes the files for "${name}" and starts nothing.` : `This writes the files, downloads what is missing and starts the server as "${name}".`}`))) {
    io.out("Cancelled. Nothing was done.");
    return 1;
  }
  if (filesOnly) writeRun(prepared, io);
  else await startRun(prepared, io);
  return 0;
}

/** A name is used once; only the same model's run that never started may be done again. */
async function assertUnfinished(name: string, folder: string, id: string, io: Io): Promise<void> {
  const next = `See it with: bring-me-model status ${name}. To alter it use change or switch, or choose another name with --name.`;
  const [state] = await overviewOf(name, folder, contextOf(io).system);
  if (state?.state !== "not started") throw new Problem("FILE-EXISTS", `There is already a deployment named ${name}.`, { next });
  const { model, edited } = readRequest(folder);
  if (model !== id || edited.length) throw new Problem("FILE-EXISTS", `There is already a deployment named ${name}, not started yet.`, { next: `Start it with: bring-me-model up ${name}. ${next}` });
}

/** Settings that differ, without keys, comments and the application's own record. */
export function differences(before: Record<string, string>, after: Record<string, string>): string[] {
  const lines = (text = "") => text.split(/^x-bring-me-model:/m)[0]!.split("\n").map((l) => l.replace(/(^|\s)#.*$/, "").trim()).filter(Boolean);
  const [old, now] = [lines(before["compose.yaml"]), lines(after["compose.yaml"])];
  const gone = old.filter((l) => !now.includes(l));
  const come = now.filter((l) => !old.includes(l));
  // "- --flag=value" and "NAME: value" are told as one change.
  const split = (line: string) => /^(?:- --)?([\w-]+)(?:=|: )(.*)$/.exec(line)?.slice(1) as [string, string] | undefined;
  const changed = gone.flatMap((line) => {
    const [name, value] = split(line) ?? [];
    const match = name && come.find((l) => split(l)?.[0] === name);
    if (!match) return [`compose.yaml: - ${line}`];
    come.splice(come.indexOf(match), 1);
    return [`${name}: ${value} -> ${split(match)![1]}`];
  });
  return [...(before[".env"] === after[".env"] ? [] : ["API key: changed"]), ...changed, ...come.map((l) => `compose.yaml: + ${l}`)];
}

export interface Changed { folder: string; made: Made; self: Overview; key: string | undefined; edited: string[]; changes: string[] }

/** What change and switch would do, with nothing written yet; null when the answer is No, which is then shown. */
export async function prepareChange(command: "change" | "switch", name: string, text: string | undefined, values: Values, io: Io, dry: boolean): Promise<Changed | null> {
  refuseElsewhere(command, values);
  if (values.name !== undefined) throw new Problem("INPUT", "A deployment cannot be renamed.", { next: "Remove it and run it again with the new name." });
  const store = openStore(io.env);
  const context = contextOf(io);
  if (await findServer(store, name, context.system)) {
    throw new Problem("STATE", `${name} was not made by Bring Me Model, so its settings cannot be changed here.`, { next: "Load the model with run to have one that can be changed, or edit the files that server was made with." });
  }
  const folder = folderOf(store, name);
  if (!deploymentNames(store).includes(name)) findFolder(store, name);
  if (!deploymentNames(store).includes(name)) throw new Problem("FOLDER", `There is no deployment named "${name}".`, { next: "See them with: bring-me-model list" });
  const before = readRequest(folder);
  const [self] = await overviewOf(name, folder, context.system);
  const given = pick(values, KEPT);
  let request: Request;
  if (command === "change") {
    if (!Object.keys(given).length && !io.engineOptions && values["api-key"] === undefined) throw new Problem("INPUT", "Say what to change.", { next: `For example: bring-me-model change ${name} --context 16k` });
    const options = merge(before.options, given);
    const otherEngine = given.engine !== undefined && given.engine !== before.options.engine;
    // An image and extra options belong to one engine.
    if (otherEngine) for (const name of ["image", "tool-parser", "reasoning-parser"] as const) if (given[name] === undefined && options[name] !== "none") delete options[name];
    request = { model: before.model, options, engineOptions: io.engineOptions ?? (otherEngine ? [] : before.engineOptions) };
  } else {
    const kept = Object.fromEntries(Object.entries(before.options).filter(([key]) => ([...NEED, ...PLACE] as string[]).includes(key)));
    request = { model: await chooseModel(text!, values, io), options: merge(kept, given), engineOptions: io.engineOptions ?? [] };
  }
  const key = values["api-key"] === undefined ? keyOf(folder) : apiKeyOf(values, io);
  const made = await make(name, request, key, io, store, dry, self);
  return made && { folder, made, self: self!, key, edited: before.edited, changes: differences(readFiles(folder), made.files) };
}

/** change: the same model with other settings. switch: another model with the same name, port and key. */
export async function changeCommand(command: "change" | "switch", name: string, text: string | undefined, values: Values, io: Io): Promise<number> {
  const store = openStore(io.env);
  const context = contextOf(io);
  const dry = values["dry-run"] === true;
  // Only another key: every other setting stays as it is, also those edited by hand.
  if (command === "change" && !dry && ["generate", "env"].includes(values["api-key"] ?? "") && !Object.keys(pick(values, KEPT)).length && !io.engineOptions && deploymentNames(store).includes(name) && keyOf(folderOf(store, name))) {
    if (!(await changeKey(folderOf(store, name), apiKeyOf(values, io)!, context))) return 1;
    io.out(`See it with: bring-me-model connect ${name} --show-key`);
    return 0;
  }
  const prepared = await prepareChange(command, name, text, values, io, dry);
  if (!prepared) {
    io.err(`${name} was not touched.`);
    return 2;
  }
  const { folder, made, self, key, edited, changes } = prepared;
  if (!changes.length) {
    io.out("Nothing would change.");
    return 0;
  }
  const running = isUp(self);
  const view = [
    await describe(made, folder, key, io, store), "\nWhat changes:", ...changes.map((line) => `  ${line}`),
    ...(edited.length ? [`Note: You edited ${edited.join(" and ")} by hand, and that is replaced.`] : []),
  ].join("\n");
  if (dry) {
    io.out(view);
    io.out("\nNothing was changed. Leave out --dry-run to do it.");
    if (!made.blocked.length) return 0;
    throw cannotStart(made);
  }
  if (made.blocked.length) throw cannotStart(made);
  const after = running
    ? `${name} does not answer from the moment it stops until the new one is ready, often some minutes. If that one cannot start, this one is started again.`
    : `${name} is not running and stays so.`;
  if (!(await context.confirm(`${view}\n\n${after} The files before are kept in ${join(folder, "previous")}.`))) {
    io.out("Cancelled. Nothing was done.");
    return 1;
  }
  if (!(await replace(folder, made.files, context))) io.out(`Changed. Start it with: bring-me-model up ${name}`);
  return 0;
}

function table(head: string[], rows: string[][]): string {
  const width = head.map((title, i) => Math.max(title.length, ...rows.map((row) => row[i]!.length)));
  return [head, ...rows].map((row) => row.map((cell, i) => cell.padEnd(width[i]!)).join("  ").trimEnd()).join("\n");
}

const causeText = (o: Overview) => (o.cause ? [`${o.name}: ${o.cause.title} ${o.cause.next}`] : []);

/** What may be shown: a server's key is not part of it. */
const shareable = (o: Overview): Overview => ({ ...o, ...("apiKey" in o ? { apiKey: undefined } : {}) });

export async function listCommand(values: Values, io: Io): Promise<number> {
  const store = openStore(io.env);
  const all = await allServers(store, contextOf(io).system);
  const others = all.some((o) => "container" in o);
  if (values.json) io.out(JSON.stringify(all.map(shareable), null, 2));
  else if (!all.length) io.out(`Nothing is loaded yet. Start with: bring-me-model run <model>\nDeployments are kept in ${store.deployments}`);
  else {
    io.out(table(["NAME", "STATE", "MODEL", "ENGINE", "GPU", "PORT", ...(others ? ["MADE WITH"] : [])], all.map((o) => [
      o.name, o.state, o.model ?? "-", o.engine ? ENGINE_NAMES[o.engine as keyof typeof ENGINE_NAMES] : "-", o.gpuIds.join(",") || "-", String(o.port ?? "-"),
      ...(others ? ["container" in o ? "something else" : "bring-me-model"] : []),
    ])));
    const causes = all.flatMap(causeText);
    if (causes.length) io.out(`\n${causes.join("\n")}`);
  }
  return 0;
}

export async function statusJson(text: string, io: Io): Promise<number> {
  const store = openStore(io.env);
  const { system } = contextOf(io);
  const other = await findServer(store, text, system);
  io.out(JSON.stringify((other ? [other] : await overviewOf(text, findFolder(store, text), system)).map(shareable), null, 2));
  return 0;
}

export async function removeCommand(name: string, io: Io): Promise<number> {
  const store = openStore(io.env);
  if (await findServer(store, name, contextOf(io).system)) {
    throw new Problem("STATE", `${name} was not made by Bring Me Model, so it is not deleted.`, { why: "Its settings are not kept here and could be lost.", next: `Stop it with: bring-me-model stop ${name}` });
  }
  const folder = folderOf(store, name);
  // Only what the store holds: a folder of your own may contain other things.
  if (!deploymentNames(store).includes(name)) throw new Problem("FOLDER", `There is no deployment named "${name}".`, { next: "See them with: bring-me-model list" });
  return (await removeDeployment(folder, contextOf(io))) ? 0 : 1;
}

export async function tryCommand(text: string, prompt: string, values: Values, io: Io): Promise<number> {
  const store = openStore(io.env);
  const { system } = contextOf(io);
  const other = await findServer(store, text, system);
  let reply = "";
  const options = { model: values.model, fetch: io.fetch, onText: (part: string) => {
    // Whole lines as they come.
    const lines = (reply + part).split("\n");
    reply = lines.pop()!;
    for (const line of lines) io.out(line);
  } };
  const result = other ? await tryOther(other, prompt, options) : await tryModel(findFolder(store, text), prompt, { ...options, system });
  if (reply) io.out(reply);
  io.out(result.dimensions !== undefined
    ? `The model answered with a vector of ${result.dimensions} numbers, in ${result.firstSeconds.toFixed(2)} s.`
    : `\nFirst words after ${result.firstSeconds.toFixed(2)} s${result.tokensPerSecond ? `, then ${result.tokensPerSecond.toFixed(1)} tokens/s (${result.tokens} tokens)` : ""}. This is one request alone; benchmark shows it under load.`);
  return 0;
}

/** What an application needs to use a server. The key is only shown when asked for. */
export async function connectCommand(name: string, values: Values, io: Io): Promise<number> {
  const access = await accessOf(openStore(io.env), name, contextOf(io).system, values.model);
  if (values["show-key"] && access.apiKey && !access.ours) throw new Problem("STATE", `The key of ${name} is not shown.`, { why: "That server was not made by Bring Me Model, and its key may belong to someone else.", next: "Ask whoever set it up." });
  const key = access.apiKey === null ? null : !access.ours ? "(ask whoever set it up)" : values["show-key"] ? access.apiKey : "(hidden; add --show-key)";
  if (values.json) {
    io.out(JSON.stringify({ url: addressOf(access), port: access.port, model: access.model, apiKey: access.apiKey === null || values["show-key"] ? access.apiKey : undefined, needsKey: access.apiKey !== null }, null, 2));
    return 0;
  }
  io.out(`${accessText(access, key)}\n\n${sampleCode(access)}`);
  return 0;
}

/** What a server does now. Reads its counters and sends no prompt. */
export async function statsCommand(name: string, values: Values, io: Io): Promise<number> {
  const { system } = contextOf(io);
  if (values.watch && values.json) throw new Error("Give --watch or --json, not both.");
  const access = await accessOf(openStore(io.env), name, system, values.model);
  // Asked for from this machine itself.
  const from = { ...access, host: access.host === "localhost" ? "127.0.0.1" : access.host };
  let before = await readLive(from, io.fetch);
  for (;;) {
    await system.wait(2000);
    const now = await readLive(from, io.fetch);
    const speed = speedOf(now, before);
    before = now;
    if (values.json) {
      io.out(JSON.stringify({ running: now.running, waiting: now.waiting, tokensPerSecond: speed }, null, 2));
      return 0;
    }
    const view = `${name}\n  Running  ${now.running}\n  Waiting  ${now.waiting}\n  Speed    ${speed === null ? "not known" : `${speed.toFixed(speed < 10 ? 1 : 0)} tokens/s in all`}`;
    if (!values.watch) {
      io.out(view);
      return 0;
    }
    io.out(`\x1b[2J\x1b[H${view}\n\nEvery 2 seconds. Ctrl+C ends it.`);
  }
}

export async function modelsCommand([action, id, ...more]: string[], values: Values, io: Io): Promise<number> {
  const store = openStore(io.env);
  if (action === "remove" && id && !more.length) return (await removeModel(store, id, contextOf(io))) ? 0 : 1;
  if (action !== undefined) throw new Error("Use: models, or models remove <organisation/model>.");
  const all = storedModels(store);
  if (values.json) io.out(JSON.stringify(all, null, 2));
  else if (!all.length) io.out(`No models in ${store.models} yet.`);
  else {
    io.out(table(["MODEL", "SIZE", "USED BY"], all.map((m) => [m.id, gb(m.bytes), m.usedBy.join(", ") || "-"])));
    io.out(`\n${gb(all.reduce((sum, m) => sum + m.bytes, 0))} in ${store.models}; ${gb(freeBytes(store.models))} free.`);
  }
  return 0;
}

export async function gpusCommand(values: Values, io: Io): Promise<number> {
  const store = openStore(io.env);
  const { system } = contextOf(io);
  if (values.watch && values.json) throw new Error("Give --watch or --json, not both.");
  const look = async (): Promise<string> => {
    const [states, all] = await Promise.all([gpuStates(system), allServers(store, system)]);
    const by = (id: number) => all.filter((o) => isUp(o) && o.gpuIds.includes(id)).map((o) => o.name);
    if (values.json) return JSON.stringify(states.map((g) => ({ ...g, free: g.usedMiB <= BUSY_MIB && !by(g.index).length, deployments: by(g.index) })), null, 2);
    return table(["GPU", "NAME", "MEMORY USED", "WORKING", "USED BY"], states.map((g) => {
      const names = by(g.index);
      const programs = g.programs.map((p) => `${p.name.split("/").at(-1)} (process ${p.pid}${p.usedMiB === null ? "" : `, ${gib(p.usedMiB)} GiB`})`);
      return [
        String(g.index), g.name.replace(/^NVIDIA /, ""), `${gib(g.usedMiB)} of ${gib(g.totalMiB)} GiB`, g.busyPercent === null ? "-" : `${g.busyPercent}%`,
        names.length ? names.join(", ") : g.usedMiB <= BUSY_MIB ? "free" : programs.join(", ") || "something else",
      ];
    }));
  };
  io.out(await look());
  while (values.watch) {
    await system.wait(2000);
    const view = await look();
    io.out(`\x1b[2J\x1b[H${view}\n\nEvery 2 seconds. Ctrl+C ends it.`);
  }
  return 0;
}

export async function doctorCommand(values: Values, io: Io): Promise<number> {
  const checks = await checkMachine(openStore(io.env), contextOf(io).system);
  const bad = checks.filter((c) => !c.ok);
  if (values.json) io.out(JSON.stringify(checks, null, 2));
  else {
    for (const { name, ok, text, next } of checks) io.out(`${ok ? "ok     " : "PROBLEM"}  ${name.padEnd(16)} ${text}${next ? `\n${" ".repeat(26)}${next}` : ""}`);
    io.out(bad.length ? `\n${bad.length} of ${checks.length} need attention.` : "\nThis machine is ready to run models.");
  }
  return bad.length ? 1 : 0;
}

export function configCommand([key, value, ...more]: string[], values: Values, io: Io): number {
  const store = openStore(io.env);
  if (key === undefined) {
    const now = { folder: store.folder, models: store.models, files: store.deployments, port: store.config.port ?? 11502, engine: store.config.engine ?? "sglang" };
    if (values.json) io.out(JSON.stringify(now, null, 2));
    else {
      for (const [name, text] of Object.entries(now)) io.out(`${name.padEnd(7)} ${String(text)}${store.config[name as keyof Config] === undefined ? "  (default)" : ""}`);
      io.out(`\nChange one with: bring-me-model config folder|models|files|port|engine VALUE. VALUE "default" takes it back.\nKept in ${store.configFile}`);
    }
    return 0;
  }
  if (!["folder", "models", "files", "port", "engine"].includes(key) || value === undefined || more.length) throw new Error("Use: config, or config folder|models|files|port|engine VALUE.");
  let change: Config;
  if (value === "default") change = { [key]: undefined };
  else if (["folder", "models", "files"].includes(key)) change = { [key]: value.replace(/(.)\/+$/, "$1") };
  else if (key === "port") {
    const port = number(value, "port")!;
    if (port > 65535) throw new Error("The port must be from 1 to 65535.");
    change = { port };
  } else {
    if (!["sglang", "vllm", "best"].includes(value)) throw new Error("The engine must be sglang, vllm or best. GGUF models always use llama.cpp.");
    change = { engine: value as Config["engine"] };
  }
  saveConfig(store, change);
  io.out(`Saved: ${key} ${value}.`);
  const left = deploymentNames(store);
  if (openStore(io.env).deployments !== store.deployments && left.length) io.out(`Note: ${left.join(", ")} stay in ${store.deployments} and are no longer listed. Set that folder again to manage them.`);
  return 0;
}
