import { existsSync, statfsSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { loadDeployment, projectState, type ServedModel } from "./deployment.js";
import { COPY_FILE, copyArguments, copyName, Problem } from "@bring-me-model/core";
import { gpuStates } from "./gpus.js";
import { overviews, promisedMiB } from "./overview.js";
import { logOf, statusOf, waitReady } from "./ready.js";
import type { System } from "./system.js";

export interface Context {
  system: System;
  /** Shows what is about to happen and returns true only on an explicit yes. */
  confirm: (message: string) => Promise<boolean>;
  log: (line: string) => void;
  /** Ends following a log, or gives up a task that takes long. */
  signal?: AbortSignal;
  /** Lines from before to begin with, when following a log. */
  lines?: number;
  /** Part of a longer task, which says itself what comes next. */
  quiet?: boolean;
}

/** A GPU with more than this in use is treated as taken by someone else. */
export const BUSY_MIB = 500;

export type Action = "download" | "up" | "stop" | "restart" | "down" | "ps" | "logs" | "follow";

export const cancelled = () => new Problem("STATE", "Cancelled.");

/** Each GPU must be idle, or have `needMiB` free when it is known how much will be taken. */
export async function assertGpusFree(ids: number[], system: System, needMiB?: number, folder?: string): Promise<void> {
  if (needMiB !== undefined) {
    // Deployments are kept side by side.
    const [states, beside] = await Promise.all([gpuStates(system), folder ? overviews({ deployments: dirname(folder) }, system) : []]);
    const others = beside.filter((o) => o.name !== basename(folder!));
    for (const id of new Set(ids)) {
      const gpu = states.find((g) => g.index === id);
      if (!gpu) throw new Problem("GPU-MISSING", `This machine has no GPU ${id}.`, { why: `It has ${states.map((g) => g.index).join(", ")}.`, next: "Choose another GPU." });
      const promised = promisedMiB(others, id);
      const free = Math.max(0, gpu.freeMiB - promised);
      if (free < needMiB) throw new Problem("GPU-BUSY", `GPU ${id} has too little free memory.`, { why: `${(free / 1024).toFixed(1)} GiB are free${promised ? `, without the ${(promised / 1024).toFixed(1)} GiB kept for models that run there` : ""}, and this takes ${(needMiB / 1024).toFixed(1)} GiB. Nothing was started.`, next: "Stop something on it, give the model less memory, or choose another GPU." });
    }
    return;
  }
  const csv = await system.capture("nvidia-smi", ["--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]);
  const used = new Map(csv.trim().split("\n").map((line) => line.split(",").map(Number) as [number, number]));
  for (const id of new Set(ids)) {
    const mib = used.get(id);
    if (mib === undefined) throw new Problem("GPU-MISSING", `This machine has no GPU ${id}.`, { why: `It has ${[...used.keys()].join(", ")}.`, next: "Correct device_ids in compose.yaml, or make the files for this machine." });
    if (mib > BUSY_MIB) throw new Problem("GPU-BUSY", `GPU ${id} is already in use.`, { why: `${(mib / 1024).toFixed(1)} GiB of its memory are taken. Nothing was started.`, next: "Wait until it is free, or make the files for another GPU." });
  }
}

function downloadCommand({ manifest, modelsFolder }: ServedModel): string[] {
  const { model, revision, exclude, files = [] } = manifest;
  return [
    "download", model, ...files, "--revision", revision, "--local-dir", join(modelsFolder, model),
    ...exclude.flatMap((pattern) => ["--exclude", pattern]),
  ];
}

/** Makes the 8-bit copy, as the person, so that they own its files. It ends at once when the copy is there. */
const copyCommand = ({ manifest: { model, revision }, modelsFolder, image }: ServedModel, folder: string): string[] =>
  copyArguments({ image, models: modelsFolder, script: join(folder, COPY_FILE), user: `${process.getuid?.() ?? 0}:${process.getgid?.() ?? 0}`, model, revision });

const shown = (program: string, args: string[]) => [program, ...args.map((a) => (/[\s*]/.test(a) ? `"${a}"` : a))].join(" ");

/** Runs one action on a deployment the app created. Returns false when the user declines. */
export async function runAction(action: Action, folder: string, context: Context): Promise<boolean> {
  const { system, confirm, log } = context;
  const deployment = await loadDeployment(folder, system);
  const { models } = deployment;
  const { modelsFolder } = models[0]!;
  const gpuIds = models.flatMap((m) => m.gpuIds);
  const roomFor = () => assertGpusFree(gpuIds, system, models.length === 1 ? models[0]!.manifest.memoryMiB : undefined, deployment.folder);
  // Fetching files touches no container.
  const state = action === "download" ? "absent" : await projectState(deployment, system);
  const compose = (...args: string[]) => ({ program: "docker", args: ["compose", ...args] });

  const hide = models.map((m) => m.apiKey);
  const shows = (args: string[], signal?: AbortSignal) => system.stream("docker", ["compose", ...args], deployment.folder, { hide, signal });
  if (action === "ps") {
    await shows(["ps", "-a"]);
    for (const line of await statusOf(deployment, system)) log(line);
    return true;
  }
  if (action === "logs" || action === "follow") {
    if (state === "absent") throw new Problem("STATE", "There is no log yet.", { why: "Nothing from this folder has been started.", next: "Start it first." });
    const status = await statusOf(deployment, system);
    if (action === "logs") log((await logOf(deployment, system)).trimEnd() || "The log is empty.");
    // Last, where it is seen first.
    log(["", ...status].join("\n"));
    if (action === "follow") await shows(["logs", "--no-color", "--follow", "--tail", String(context.lines ?? 20), ...models.map((m) => m.service)], context.signal);
    return true;
  }

  let commands: { program: string; args: string[] }[];
  const notes: string[] = [];
  if (action === "download") {
    commands = models.flatMap((m) => [{ program: "hf", args: downloadCommand(m) }, ...(m.manifest.copy ? [{ program: "docker", args: copyCommand(m, deployment.folder) }] : [])]);
    if (models.some((m) => m.manifest.copy)) notes.push("The second command makes an 8-bit copy of the model, once. It uses the processor, not the GPU, and takes some minutes.");
    if (models.some((m) => m.manifest.gated)) notes.push("Gated model: needs HF_TOKEN or `hf auth login`.");
    const parent = existsSync(modelsFolder) ? modelsFolder : deployment.folder;
    const disk = statfsSync(parent);
    notes.push(`Free disk there: ${Math.floor((disk.bavail * disk.bsize) / 1024 ** 3)} GiB.`);
  } else if (action === "up") {
    if (state === "running") throw new Problem("STATE", "It is already running.", { next: "Restart it to apply a change, or stop it first." });
    for (const { manifest } of models) {
      const folder = join(modelsFolder, manifest.copy ? copyName(manifest.model) : manifest.model);
      if (manifest.copy && !existsSync(join(folder, "config.json"))) throw new Problem("MODEL-FILES", "The 8-bit copy of the model is not made yet.", { why: `${folder} is not there.`, next: "Download it again: that makes the copy too, and skips what is already there." });
      // params.json: Mistral's own format.
      if (manifest.files ? !manifest.files.every((name) => existsSync(join(folder, name))) : !["config.json", "params.json"].some((name) => existsSync(join(folder, name)))) {
        throw new Problem("MODEL-FILES", "The model is not downloaded yet.", { why: `${folder} holds no ${manifest.files ? "complete GGUF model" : "config.json"}.`, next: "Download it first." });
      }
    }
    await roomFor();
    for (const { port } of models) if (!(await system.portFree(port))) throw new Problem("PORT-USED", `Port ${port} is already in use.`, { why: "Nothing was started.", next: "Change the first number under ports in compose.yaml, or stop what uses it." });
    for (const image of new Set(models.map((m) => m.image))) {
      const present = await system.capture("docker", ["image", "inspect", image]).then(() => true, () => false);
      if (!present) notes.push(`Image ${image} is not on this machine; it will be pulled and may be many GB.`);
    }
    for (const m of models) {
      notes.push(`${models.length > 1 ? `${m.service}: u` : "U"}ses GPU ${m.gpuIds.join(", ")} and publishes port ${m.port} on ${m.hostIp || "all interfaces"}.`);
    }
    commands = [compose("up", "-d")];
  } else {
    if (state === "absent") throw new Problem("STATE", "There is nothing to act on.", { why: "Nothing from this folder has been started.", next: "Start it first." });
    // A stopped deployment restarting must not take a GPU someone else now uses.
    if (action === "restart" && state === "stopped") await roomFor();
    // Docker's own restart would not read compose.yaml and .env again.
    commands = [action === "restart" ? compose("up", "-d", "--force-recreate") : compose(action)];
  }

  const message = [`In ${deployment.folder}:`, ...commands.map((c) => `  ${shown(c.program, c.args)}`), ...notes].join("\n");
  if (!(await confirm(message))) {
    log("Cancelled. Nothing was done.");
    return false;
  }
  for (const { program, args } of commands) {
    await system.stream(program, args, deployment.folder, { hide, signal: context.signal });
    if (context.signal?.aborted) throw cancelled();
  }
  if (action === "up" || action === "restart") await waitReady(deployment, system, log, context.signal);
  else if (!context.quiet) log({ download: "Downloaded. Next: start it.", stop: "Stopped. The model files and settings stay.", down: "Removed. The model files and settings stay." }[action]);
  return true;
}
