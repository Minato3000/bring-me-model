import { hideSecrets, Problem } from "@bring-me-model/core";
import type { Deployment, ServedModel } from "./deployment.js";
import { diagnose } from "./diagnose.js";
import type { System } from "./system.js";

const EVERY_MS = 3000;
/** Large models take many minutes to load from a slow disk. */
const PATIENCE_MS = 45 * 60_000;
const keysOf = (deployment: Deployment) => deployment.models.map((m) => m.apiKey);
const answers = (system: System, { hostIp, port }: ServedModel) => system.healthy(!hostIp || hostIp === "0.0.0.0" ? "127.0.0.1" : hostIp, port);

/** The end of the servers' log, without keys. */
export async function logOf(deployment: Deployment, system: System, lines = 200, service?: string): Promise<string> {
  const services = service ? [service] : deployment.models.map((m) => m.service);
  const text = await system.capture("docker", ["compose", "logs", "--no-color", ...(services.length === 1 ? ["--no-log-prefix"] : []), "--tail", String(lines), ...services], deployment.folder, true);
  return hideSecrets(text, ...keysOf(deployment));
}

interface Container { service: string; status: string; restarts: number }

async function containers(deployment: Deployment, system: System): Promise<Container[]> {
  const ids = (await system.capture("docker", ["compose", "ps", "-a", "-q"], deployment.folder)).trim().split(/\s+/).filter(Boolean);
  if (!ids.length) return [];
  const format = '{{index .Config.Labels "com.docker.compose.service"}}|{{.State.Status}}|{{.RestartCount}}';
  return (await system.capture("docker", ["inspect", "--format", format, ...ids], deployment.folder)).trim().split("\n").map((line) => {
    const [service, status, restarts] = line.split("|") as [string, string, string];
    return { service, status, restarts: Number(restarts) };
  });
}

export type State = "ready" | "loading" | "failing" | "stopped" | "not started";

/** How each model is doing, in the order of `deployment.models`, with the likely cause of a failure. */
export async function statesOf(deployment: Deployment, system: System): Promise<{ state: State; cause: Problem | null }[]> {
  const all = await containers(deployment, system);
  return Promise.all(deployment.models.map(async (m) => {
    const own = all.find((c) => c.service === m.service);
    if (!own) return { state: "not started" as const, cause: null };
    if (own.status === "running" && (await answers(system, m))) return { state: "ready" as const, cause: null };
    const state = own.status === "running" ? "loading" as const : own.status === "restarting" ? "failing" as const : "stopped" as const;
    const cause = own.status === "exited" && !own.restarts ? null : diagnose(await logOf(deployment, system, 200, m.service));
    return { state, cause };
  }));
}

const IN_WORDS: Record<State, string> = { ready: "ready", loading: "started, but not ready yet", failing: "stops again and again", stopped: "stopped", "not started": "not started" };

/** One line for each model: whether it answers, and otherwise what is known. */
export async function statusOf(deployment: Deployment, system: System): Promise<string[]> {
  return (await statesOf(deployment, system)).map(({ state, cause }, i) => {
    const { manifest, port } = deployment.models[i]!;
    return `${manifest.servedName}: ${IN_WORDS[state]}${state === "ready" ? ` on port ${port}` : ""}.${cause ? ` Likely cause: ${cause.title} ${cause.next}` : ""}`;
  });
}

/** Waits until every model answers, telling how far it is. Fails with the reason when a server stops instead. */
export async function waitReady(deployment: Deployment, system: System, log: (line: string) => void, signal?: AbortSignal): Promise<void> {
  log("Started. Waiting until it is ready. Leaving now would stop the waiting, not the server.");
  const waiting = new Set(deployment.models);
  const before = new Map<string, number>();
  let said = "";
  for (let passed = 0; passed < PATIENCE_MS; passed += EVERY_MS) {
    if (signal?.aborted) throw new Problem("STATE", "Cancelled.");
    const all = await containers(deployment, system);
    for (const m of [...waiting]) {
      const own = all.find((c) => c.service === m.service);
      if (own && !before.has(own.service)) before.set(own.service, own.restarts);
      if (!own || ["restarting", "exited", "dead"].includes(own.status) || own.restarts > before.get(own.service)!) {
        throw await stopped(deployment, system, m);
      }
      if (own.status === "running" && (await answers(system, m))) {
        waiting.delete(m);
        log(`${m.manifest.servedName} is ready after ${time(passed)}. Applications use http://localhost:${m.port}/v1 and the model name ${m.manifest.servedName}${m.apiKey ? ", with the API key from .env" : ""}.`);
      }
    }
    if (!waiting.size) return;
    if (passed && passed % 15_000 === 0) {
      const [m] = waiting;
      const last = (await logOf(deployment, system, 5, m!.service)).trim().split("\n").at(-1)!.trim().slice(0, 160);
      // The same line again would say nothing new.
      log(`Still loading after ${time(passed)}${last && last !== said ? `: ${last}` : "."}`);
      said = last;
    }
    await system.wait(EVERY_MS);
  }
  throw new Problem("SERVER-SLOW", "The server is still not ready.", { why: `It has been loading for ${time(PATIENCE_MS)}.`, next: "It goes on by itself. Look at its log to see what it is doing." });
}

export const KEEPS_TRYING = "Docker keeps trying to start it, so stop it until this is corrected.";

async function stopped(deployment: Deployment, system: System, m: ServedModel): Promise<Problem> {
  const text = await logOf(deployment, system, 400, m.service);
  const cause = diagnose(text);
  const end = text.trim().split("\n").slice(-15).join("\n");
  return cause
    ? new Problem(cause.code, "The server could not start.", { why: `${cause.title} ${KEEPS_TRYING}`, next: cause.next, details: `${cause.details}\n…\n${end}` })
    : new Problem("SERVER-STOPPED", "The server stopped while it was starting.", { why: `Its log gives no reason that is known here. ${KEEPS_TRYING}`, next: "Read the end of its log.", details: end });
}

const time = (ms: number) => (ms < 120_000 ? `${Math.round(ms / 1000)} seconds` : `${Math.round(ms / 60_000)} minutes`);
