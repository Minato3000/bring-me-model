import { join } from "node:path";
import { problemOf, type Problem } from "@bring-me-model/core";
import { loadDeployment } from "./deployment.js";
import { heldByContainers, serviceKey, type Held } from "./gpus.js";
import { statesOf, type State } from "./ready.js";
import { deploymentNames, type Store } from "./store.js";
import type { System } from "./system.js";

/** One served model, as a list shows it. */
export interface Overview {
  name: string;
  folder: string;
  /** "running" when it runs, and cannot be asked whether it is ready. */
  state: State | "running" | "unreadable";
  model: string | null;
  engine: string | null;
  gpuIds: number[];
  port: number | null;
  servedName: string | null;
  contextLength: number | null;
  /** What it was given on each GPU; null when it may take all, or that is not known. */
  memoryMiB: number | null;
  /** What it holds now on each GPU; null when that is not known. */
  heldMiB: Held | null;
  /** Why it is failing or cannot be read. */
  cause: Pick<Problem, "code" | "title" | "next"> | null;
}

const short = ({ code, title, next }: Problem) => ({ code, title, next });

export async function overviewOf(name: string, folder: string, system: System, known?: Map<string, Held>): Promise<Overview[]> {
  const deployment = await loadDeployment(folder, system);
  const [states, held] = await Promise.all([statesOf(deployment, system), known ?? heldByContainers(system)]);
  return deployment.models.map((m, i) => ({
    name, folder, state: states[i]!.state, model: m.manifest.model, engine: m.manifest.engine, gpuIds: m.gpuIds, port: m.port,
    servedName: m.manifest.servedName, contextLength: m.contextLength, memoryMiB: m.manifest.memoryMiB ?? null,
    heldMiB: held.get(serviceKey(folder, m.service)) ?? null, cause: states[i]!.cause && short(states[i]!.cause!),
  }));
}

/** Every deployment in the store. One that cannot be read is listed with the reason instead of hiding the others. */
export async function overviews(store: Pick<Store, "deployments">, system: System, known?: Map<string, Held>): Promise<Overview[]> {
  const held = known ?? await heldByContainers(system);
  const each = await Promise.all(deploymentNames(store).map(async (name): Promise<Overview[]> => {
    const folder = join(store.deployments, name);
    try {
      return await overviewOf(name, folder, system, held);
    } catch (error) {
      return [{ name, folder, state: "unreadable", model: null, engine: null, gpuIds: [], port: null, servedName: null, contextLength: null, memoryMiB: null, heldMiB: null, cause: short(problemOf(error)) }];
    }
  }));
  return each.flat();
}

/** Whether it holds a GPU, or is about to. */
export const isUp = ({ state }: Overview): boolean => state === "ready" || state === "running" || state === "loading" || state === "failing";

/** Memory on a GPU that running models were given and do not hold yet. It looks free, and is not. */
export const promisedMiB = (all: Overview[], gpu: number): number =>
  all.filter((o) => isUp(o) && o.gpuIds.includes(gpu) && o.memoryMiB !== null).reduce((sum, o) => {
    // One that is still starting holds little or nothing; of another nothing is known, so nothing is assumed.
    const held = o.heldMiB?.[gpu] ?? (o.state === "ready" || o.state === "running" ? o.memoryMiB! : 0);
    return sum + Math.max(0, o.memoryMiB! - held);
  }, 0);
