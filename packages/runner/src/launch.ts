import { existsSync, lstatSync, readdirSync, realpathSync, rmSync, statfsSync } from "node:fs";
import { basename, dirname, join, sep } from "node:path";
import { assertModelId, Problem, problemOf } from "@bring-me-model/core";
import { cancelled, runAction, type Context } from "./actions.js";
import { loadDeployment, projectState } from "./deployment.js";
import { KEEPS_TRYING } from "./ready.js";
import { exchangeFiles, portsInStore, putFiles, usersOf, writeFiles, type Store } from "./store.js";
import type { System } from "./system.js";

/** The person has agreed to the whole; each step still shows its command. */
const agreed = (context: Context): Context => ({ ...context, quiet: true, confirm: async (message) => { context.log(message); return true; } });

/** The first port from `from` that nothing uses and no deployment has. */
export async function freePort(store: Store, system: System, from: number, inRow = 1): Promise<number> {
  const taken = new Set(portsInStore(store));
  for (let port = from, free = 0; port <= 65535; port++) {
    free = !taken.has(port) && (await system.portFree(port)) ? free + 1 : 0;
    if (free === inRow) return port - inRow + 1;
  }
  throw new Problem("PORT-USED", `No port from ${from} up is free.`, { next: "Choose one with --port." });
}

export const hasImage = (system: System, image: string): Promise<boolean> =>
  system.capture("docker", ["image", "inspect", image]).then(() => true, () => false);

/** Bytes in a folder, without following links out of it. */
export function sizeOfFolder(folder: string): number {
  let bytes = 0;
  for (const entry of existsSync(folder) ? readdirSync(folder, { withFileTypes: true }) : []) {
    const path = join(folder, entry.name);
    if (entry.isDirectory()) bytes += sizeOfFolder(path);
    else if (entry.isFile()) bytes += lstatSync(path).size;
  }
  return bytes;
}

/** Free bytes where a folder is, or will be. */
export function freeBytes(folder: string): number {
  let at = folder;
  while (!existsSync(at)) at = dirname(at);
  const disk = statfsSync(at);
  return disk.bavail * disk.bsize;
}

/** Writes a new deployment, downloads its model, starts it and waits until it is ready, unless it is to be started later. Cancelling takes it all back but the download. */
export async function launch(folder: string, files: Record<string, string>, context: Context, start = true): Promise<void> {
  const isNew = !existsSync(folder);
  writeFiles(folder, files);
  try {
    await runAction("download", folder, agreed(context));
    if (start) await runAction("up", folder, agreed(context));
  } catch (error) {
    if (!context.signal?.aborted) throw error;
    // Given up: as if it had never been asked for, but for what is downloaded.
    const { signal: _, ...rest } = agreed(context);
    if ((await projectState(await loadDeployment(folder, rest.system), rest.system)) !== "absent") await runAction("down", folder, rest);
    if (isNew) rmSync(folder, { recursive: true, force: true });
    throw cancelled();
  }
}

/**
 * Puts new files in the place of a deployment's. The model is downloaded while the old one still runs; if the new
 * one then cannot start, the old one is brought back. One that was not running stays so. Returns whether it runs.
 */
export async function replace(folder: string, files: Record<string, string>, context: Context): Promise<boolean> {
  const { system, log } = context;
  const yes = agreed(context);
  const before = await projectState(await loadDeployment(folder, system), system);
  const staging = join(dirname(folder), `.${basename(folder)}-new`);
  try {
    writeFiles(staging, files);
    await runAction("download", staging, yes);
  } finally {
    rmSync(staging, { recursive: true, force: true });
  }
  if (before !== "absent") await runAction("down", folder, yes);
  const old = exchangeFiles(folder, files);
  if (before !== "running") return false;
  try {
    await runAction("up", folder, yes);
    return true;
  } catch (error) {
    const { code, title, why, next, details } = problemOf(error);
    log(context.signal?.aborted ? "Cancelled. Going back to the one before." : `It could not start: ${title} Going back to the one before.`);
    const { signal: _, ...still } = yes;
    let back = "The one before runs again.";
    try {
      if ((await projectState(await loadDeployment(folder, system), system)) !== "absent") await runAction("down", folder, still);
      putFiles(folder, old);
      await runAction("up", folder, still);
    } catch (second) {
      putFiles(folder, old);
      back = `The one before could not be started again either: ${problemOf(second).title} Its files are back in place.`;
    }
    throw new Problem(code, title, {
      why: `${why.replace(KEEPS_TRYING, "").trim()} ${back}`.trim(), details,
      // The usual advice is about editing files, which hold the old settings again.
      next: code === "SERVER-SETTING" ? "Correct the options you gave, then try again." : next,
    });
  }
}

/** Removes a deployment's containers and its folder. The model stays. Returns false when declined. */
export async function removeDeployment(folder: string, context: Context): Promise<boolean> {
  const { system, confirm, log } = context;
  const started = (await projectState(await loadDeployment(folder, system), system)) !== "absent";
  if (!(await confirm(`This ${started ? "stops the server and " : ""}deletes ${folder}, with its settings, API key and benchmark results. The model files stay.`))) {
    log("Cancelled. Nothing was done.");
    return false;
  }
  if (started) await runAction("down", folder, agreed(context));
  rmSync(folder, { recursive: true });
  log(`Removed ${basename(folder)}.`);
  return true;
}

export interface StoredModel { id: string; folder: string; bytes: number; usedBy: string[] }

/** Models in the store's folder. */
export function storedModels(store: Store): StoredModel[] {
  const folders = (path: string) => (existsSync(path) ? readdirSync(path, { withFileTypes: true }).filter((e) => e.isDirectory() && !e.name.startsWith(".")).map((e) => e.name).sort() : []);
  return folders(store.models).flatMap((author) => folders(join(store.models, author)).map((name) => {
    const [id, folder] = [`${author}/${name}`, join(store.models, author, name)];
    return { id, folder, bytes: sizeOfFolder(folder), usedBy: usersOf(store, id).map((u) => u.name) };
  }));
}

/** Deletes a downloaded model that no deployment uses. Returns false when declined. */
export async function removeModel(store: Store, id: string, { confirm, log }: Context): Promise<boolean> {
  assertModelId(id);
  const model = storedModels(store).find((m) => m.id === id);
  if (!model) throw new Problem("FILE-MISSING", `${id} is not among the downloaded models.`, { next: "See them with: bring-me-model models" });
  if (model.usedBy.length) throw new Problem("STATE", `${id} is still used by ${model.usedBy.join(", ")}.`, { next: "Remove or switch that deployment first." });
  // A link could lead to files of someone else.
  if (!realpathSync(model.folder).startsWith(realpathSync(store.models) + sep)) throw new Problem("FOLDER", `${model.folder} leads outside the models folder, so it is not deleted.`);
  if (!(await confirm(`This deletes ${model.folder} (${(model.bytes / 2 ** 30).toFixed(1)} GiB). It can be downloaded again.`))) {
    log("Cancelled. Nothing was done.");
    return false;
  }
  rmSync(model.folder, { recursive: true });
  log(`Deleted ${id}.`);
  return true;
}

