import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { COPY_FILE, copyName, Problem, RECORD_FILE } from "@bring-me-model/core";
import { readManifests } from "./deployment.js";

/** What the person set once for this machine. */
export interface Config {
  /** Holds the models and the deployments, unless they have folders of their own. */
  folder?: string;
  /** Where models are downloaded to. */
  models?: string;
  /** Where each deployment gets a folder with its files. */
  files?: string;
  port?: number;
  engine?: "sglang" | "vllm" | "best";
}

/** Where this application keeps its settings. */
export const settingsFolder = (env: NodeJS.ProcessEnv): string => join(env.XDG_CONFIG_HOME || join(env.HOME || homedir(), ".config"), "bring-me-model");

/** The place every application keeps its deployments, so that all of them show the same list. */
export interface Store {
  folder: string;
  models: string;
  deployments: string;
  configFile: string;
  config: Config;
}

type Env = Record<string, string | undefined>;

export function openStore(env: Env): Store {
  const configFile = join(settingsFolder(env), "config.json");
  let config: Config = {};
  if (existsSync(configFile)) {
    try {
      config = JSON.parse(readFileSync(configFile, "utf8"));
    } catch (error) {
      throw new Problem("INPUT", "Your saved settings cannot be read.", { why: configFile, next: "Correct the file, or delete it to go back to the defaults.", details: String(error) });
    }
  }
  const folder = config.folder ?? join(env.HOME || homedir(), "bring-me-model");
  return { folder, models: config.models ?? join(folder, "models"), deployments: config.files ?? join(folder, "deployments"), configFile, config };
}

/** Saves one setting; undefined goes back to the default. */
export function saveConfig(store: Store, change: Config): void {
  for (const folder of [change.folder, change.models, change.files]) if (folder !== undefined && (!isAbsolute(folder) || !/^[\w./-]+$/.test(folder))) {
    throw new Problem("INPUT", "That folder cannot be used.", { why: `${folder || "It is empty."} It needs a full path of letters, digits, dots, dashes and slashes, without spaces.` });
  }
  const config = { ...store.config, ...change };
  mkdirSync(dirname(store.configFile), { recursive: true });
  writeFileSync(store.configFile, `${JSON.stringify(config, null, 2)}\n`);
}

export function folderOf(store: Store, name: string): string {
  if (!/^[a-z0-9][a-z0-9-]{0,62}$/.test(name)) throw new Problem("INPUT", `The name "${name}" cannot be used.`, { next: "Use small letters, digits and dashes, for example: --name chat" });
  return join(store.deployments, name);
}

/** A name made from a model's, for one that was given none. */
export const nameFor = (model: string): string => model.split("/").at(-1)!.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 63).replace(/^-+|-+$/g, "");

export function deploymentNames(store: Pick<Store, "deployments">): string[] {
  if (!existsSync(store.deployments)) return [];
  return readdirSync(store.deployments).filter((name) => !name.startsWith(".") && existsSync(join(store.deployments, name, "compose.yaml"))).sort();
}

/** The folder of a deployment, given its name or a path. */
export function findFolder(store: Store, text: string): string {
  const named = deploymentNames(store).includes(text) ? join(store.deployments, text) : null;
  const here = existsSync(join(text, "compose.yaml")) ? resolve(text) : null;
  if (named && here && here !== named) throw new Problem("INPUT", `"${text}" is a deployment and also a folder here.`, { next: `Use ./${text} for the folder, or its full path, or run this somewhere else.` });
  if (named ?? here) return (named ?? here)!;
  // A path gets its own message, which says what is missing.
  if (/[/.]/.test(text) || existsSync(text)) return resolve(text);
  const names = deploymentNames(store);
  throw new Problem("FOLDER", `There is no deployment named "${text}".`, { next: names.length ? `These exist: ${names.join(", ")}.` : "Load one with: bring-me-model run <model>" });
}

/** How a deployment was asked for, kept beside its files so that it can be changed later. Never holds a key. */
export interface Request {
  model: string;
  options: Record<string, string | boolean>;
  engineOptions: string[];
}

/** Where the request was kept before it moved into the record. */
const OLD_REQUEST = "request.json";
const WATCHED = ["compose.yaml", ".env"];
const PREVIOUS = "previous";
const hash = (text: string) => createHash("sha256").update(text).digest("hex");

/** The same as the commands here, for someone who only has the folder. */
const SCRIPTS = {
  "start.sh": '#!/bin/sh\n# Starts this model server. Download the model first; see commands.txt.\ncd "$(dirname "$0")" && exec docker compose up -d\n',
  "stop.sh": '#!/bin/sh\n# Stops this model server. Nothing is deleted.\ncd "$(dirname "$0")" && exec docker compose stop\n',
};

/** Adds the request and the scripts to the files of a deployment, with marks that show later edits. */
export function withRequest(files: Record<string, string>, request: Request): Record<string, string> {
  const made = Object.fromEntries(WATCHED.map((name) => [name, hash(files[name]!)]));
  const record = { ...JSON.parse(files[RECORD_FILE]!), request: { ...request, made } };
  return { ...files, ...SCRIPTS, [RECORD_FILE]: `${JSON.stringify(record, null, 2)}\n` };
}

function savedRequest(folder: string): (Request & { made: Record<string, string> }) | undefined {
  const [record, old] = [RECORD_FILE, OLD_REQUEST].map((name) => join(folder, name)) as [string, string];
  if (existsSync(record)) return JSON.parse(readFileSync(record, "utf8")).request;
  return existsSync(old) ? JSON.parse(readFileSync(old, "utf8")) : undefined;
}

/** Files that were edited by hand since they were made. */
export const editedIn = (folder: string): string[] => (savedRequest(folder) ? readRequest(folder).edited : []);

export function readRequest(folder: string): Request & { edited: string[] } {
  const saved = savedRequest(folder);
  if (!saved) throw new Problem("FOLDER", "This deployment cannot be changed here.", { why: "It was not made by run, so how it was asked for is not known.", next: "Edit its compose.yaml and .env, then restart it." });
  const { made, ...request } = saved;
  const edited = WATCHED.filter((name) => !existsSync(join(folder, name)) || hash(readFileSync(join(folder, name), "utf8")) !== made[name]);
  return { ...request, edited };
}

export const keyOf = (folder: string): string | undefined => {
  const file = join(folder, ".env");
  return existsSync(file) ? /^API_KEY=(.+)$/m.exec(readFileSync(file, "utf8"))?.[1] : undefined;
};

/** Writes files that may hold a key: only their owner can read .env. */
export function writeFiles(folder: string, files: Record<string, string>): void {
  mkdirSync(folder, { recursive: true });
  for (const [name, content] of Object.entries(files)) {
    const file = join(folder, name);
    // Complete or not at all, so that a full disk leaves the old file.
    const part = `${file}.part`;
    writeFileSync(part, content, { mode: name === ".env" ? 0o600 : name.endsWith(".sh") ? 0o777 : 0o666 });
    if (name === ".env") chmodSync(part, 0o600);
    renameSync(part, file);
  }
}

const OURS = [...WATCHED, "commands.txt", COPY_FILE, RECORD_FILE, OLD_REQUEST, ...Object.keys(SCRIPTS)];
export const readFiles = (folder: string): Record<string, string> =>
  Object.fromEntries(OURS.filter((name) => existsSync(join(folder, name))).map((name) => [name, readFileSync(join(folder, name), "utf8")]));

/** Writes a deployment's files in the place of others, and leaves none of those behind. */
export function putFiles(folder: string, files: Record<string, string>): void {
  writeFiles(folder, files);
  for (const name of OURS) if (!(name in files)) rmSync(join(folder, name), { force: true });
}

/** Puts new files in place and keeps the ones before them in previous/. */
export function exchangeFiles(folder: string, files: Record<string, string>): Record<string, string> {
  const before = readFiles(folder);
  putFiles(join(folder, PREVIOUS), before);
  putFiles(folder, files);
  return before;
}

/** Ports of the deployments in the store, whether running or not. */
export function portsInStore(store: Store, except?: string): number[] {
  return deploymentNames(store).filter((name) => name !== except)
    .flatMap((name) => [...readFileSync(join(store.deployments, name, "compose.yaml"), "utf8").matchAll(/"(?:[\d.]+:)?(\d+):8000"/g)].map((m) => Number(m[1])));
}

/** Deployments that use a model, with the version of it they were made for. */
export function usersOf(store: Store, model: string): { name: string; revision: string }[] {
  return deploymentNames(store).flatMap((name) => {
    try {
      return readManifests(join(store.deployments, name)).filter((m) => m.model === model || (m.copy && copyName(m.model) === model)).map((m) => ({ name, revision: m.revision }));
    } catch {
      return [];
    }
  });
}
