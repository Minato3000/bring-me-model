import { existsSync, readFileSync, realpathSync } from "node:fs";
import { join, resolve } from "node:path";
import { Problem, problemOf, RECORD_FILE, readRecords, type DeploymentRecord } from "@bring-me-model/core";
import type { System } from "./system.js";

export interface Deployment {
  folder: string;
  composeFile: string;
  project: string;
  /** One for each model the folder serves. */
  models: ServedModel[];
}

export interface ServedModel {
  manifest: DeploymentRecord;
  /** Its service in compose.yaml. */
  service: string;
  /** As Compose resolves compose.yaml and .env, including the user's edits. */
  image: string;
  port: number;
  /** The address the port is published on; empty means all interfaces. */
  hostIp: string;
  gpuIds: number[];
  modelsFolder: string;
  contextLength: number;
  /** The engine's running-request limit, per copy. */
  maxRunning: number | null;
  /** GPUs one copy is split across, and copies, as compose.yaml has them. */
  tpSize: number;
  dpSize: number;
  /** The key clients must send, if the server has one. */
  apiKey: string | null;
}

/** What the folder was made for. */
export function readManifests(folder: string): DeploymentRecord[] {
  const file = join(folder, "compose.yaml");
  const refuse = (why: string) => new Problem("FOLDER", "This folder was not made by Bring Me Model, so nothing in it is touched.", { why, next: "Choose the folder that holds the generated files." });
  if (!existsSync(folder)) throw new Problem("FILE-MISSING", `${folder} does not exist.`, { next: "Check the path." });
  if (!existsSync(file)) throw refuse(`${folder} has no compose.yaml.`);
  // Folders made before kept it in compose.yaml.
  const record = existsSync(join(folder, RECORD_FILE)) ? join(folder, RECORD_FILE) : file;
  try {
    return readRecords(readFileSync(record, "utf8"));
  } catch (error) {
    throw refuse(`${record}: ${problemOf(error).message}`);
  }
}

export async function loadDeployment(folder: string, system: System): Promise<Deployment> {
  const root = resolve(folder);
  const manifests = readManifests(root);
  const { project } = manifests[0]!;
  const composeFile = join(root, "compose.yaml");
  const config = JSON.parse(await system.capture("docker", ["compose", "config", "--format", "json"], root));
  const models = manifests.map((manifest) => servedModel(manifest, config.services?.[manifest.service ?? "inference"]));
  if (config.name !== project || models.includes(null)) {
    throw new Problem("FOLDER", "compose.yaml no longer matches its record, so nothing is touched.", { why: `The project or service name in ${root} was changed.`, next: "Change it back, or make the files again." });
  }
  return { folder: root, composeFile, project, models: models as ServedModel[] };
}

/** The model a command is about: the only one, or the one named by its service or served name. */
export function modelOf({ folder, models }: Deployment, name?: string): ServedModel {
  if (name === undefined && models.length === 1) return models[0]!;
  const found = models.find((m) => m.service === name || m.manifest.servedName === name);
  const names = models.map((m) => m.service).join(", ");
  if (!found) throw new Error(name === undefined ? `${folder} serves several models. Name one of: ${names}.` : `${folder} has no model "${name}". It has: ${names}.`);
  return found;
}

function servedModel(manifest: DeploymentRecord, service: any): ServedModel | null {
  if (!service) return null;
  const text = (...flags: string[]): string | null => {
    const found = (service.command ?? []).find((a: string) => flags.some((flag) => a.startsWith(`${flag}=`)));
    return found ? found.slice(found.indexOf("=") + 1) : null;
  };
  const argument = (...flags: string[]) => { const found = text(...flags); return found === null ? null : Number(found); };
  // llama.cpp takes its settings as variables, and one context for all requests together.
  const setting = (name: string) => (service.environment?.[name] === undefined ? null : Number(service.environment[name]));
  const [slots, shared] = [setting("LLAMA_ARG_N_PARALLEL"), setting("LLAMA_ARG_CTX_SIZE")];
  return {
    contextLength: slots && shared ? Math.floor(shared / slots) : argument("--context-length", "--max-model-len") ?? manifest.contextLength,
    maxRunning: slots ?? argument("--max-running-requests", "--max-num-seqs"),
    tpSize: argument("--tp-size", "--tensor-parallel-size") ?? 1,
    dpSize: argument("--dp-size", "--data-parallel-size") ?? 1,
    apiKey: text("--api-key") ?? service.environment?.VLLM_API_KEY ?? service.environment?.LLAMA_API_KEY ?? service.environment?.OPENAI_API_KEY ?? null,
    manifest,
    service: manifest.service ?? "inference",
    image: service.image,
    port: Number(service.ports?.[0]?.published),
    hostIp: service.ports?.[0]?.host_ip ?? "",
    gpuIds: (service.deploy?.resources?.reservations?.devices?.[0]?.device_ids ?? []).map(Number),
    modelsFolder: service.volumes?.find((v: { target: string }) => v.target === "/models")?.source,
  };
}

/** Whether Compose already has this project, refusing one that belongs to another folder. */
export async function projectState(deployment: Deployment, system: System): Promise<"absent" | "stopped" | "running"> {
  const projects = JSON.parse(await system.capture("docker", ["compose", "ls", "-a", "--format", "json"])) as {
    Name: string;
    Status: string;
    ConfigFiles: string;
  }[];
  const found = projects.find((p) => p.Name === deployment.project);
  if (!found) return "absent";
  const real = (path: string) => (existsSync(path) ? realpathSync(path) : path);
  if (!found.ConfigFiles.split(",").map(real).includes(real(deployment.composeFile))) {
    throw new Problem("FOLDER", `Another folder already runs a project named ${deployment.project}.`, { why: `It is ${found.ConfigFiles}, and is not touched.`, next: "Choose that folder, or make these files with another environment name." });
  }
  return found.Status.startsWith("running") ? "running" : "stopped";
}
