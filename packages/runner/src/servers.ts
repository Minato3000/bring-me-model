import { existsSync, realpathSync } from "node:fs";
import { sep } from "node:path";
import { hideSecrets, Problem, type Engine } from "@bring-me-model/core";
import { assertGpusFree, type Action, type Context } from "./actions.js";
import { diagnose } from "./diagnose.js";
import { heldByContainers, type Held } from "./gpus.js";
import { isUp, overviews, type Overview } from "./overview.js";
import { deploymentNames, type Store } from "./store.js";
import type { System } from "./system.js";
import { tryServer, type Tried } from "./try.js";

/** A model server in Docker that was not made here, as far as its container tells. */
export interface Server extends Overview {
  /** Its container's name. */
  container: string;
  hostIp: string;
  apiKey: string | null;
  embedding: boolean;
}

const STARTS: [Engine, RegExp][] = [
  ["sglang", /sglang\.launch_server|sglang serve/], ["vllm", /vllm serve|vllm\.entrypoints/], ["llamacpp", /llama-server/],
];
/** Ports the engines listen on unless told. */
const USUAL: Record<Engine, string> = { sglang: "30000", vllm: "8000", llamacpp: "8080" };

const engineOf = (command: string) => STARTS.find(([, pattern]) => pattern.test(command))?.[0];

interface Inspected {
  Name: string;
  Path: string;
  Args: string[];
  RestartCount: number;
  State: { Status: string; ExitCode: number; Health?: { Status: string } };
  Config: { Env: string[] | null; Labels: Record<string, string> | null };
  HostConfig: { NetworkMode: string; DeviceRequests: { DeviceIDs: string[] | null }[] | null; PortBindings: Bindings | null };
  NetworkSettings: { Ports: Bindings | null };
}
type Bindings = Record<string, { HostIp: string; HostPort: string }[] | null>;

/** What a container's command and variables say. A command given to a shell is one long argument. */
export function readServer(c: Inspected): Omit<Server, "state" | "cause" | "folder"> | null {
  const text = [c.Path, ...c.Args].join(" ");
  const engine = engineOf(text);
  if (!engine) return null;
  const env = new Map((c.Config.Env ?? []).map((line) => [line.slice(0, line.indexOf("=")), line.slice(line.indexOf("=") + 1)]));
  const filled = (value: string) => value.replace(/\$\{?(\w+)(?::?-([^}]*))?\}?/g, (_, name, other) => env.get(name) || (other ?? ""));
  const words = (text.match(/(?:"[^"]*"|'[^']*'|[^\s"'])+/g) ?? []).map((word) => word.replace(/^(["'])(.*)\1$/s, "$2"));
  const option = (...names: string[]): string | null => {
    for (let i = 0; i < words.length; i++) {
      const [name, ...rest] = words[i]!.split("=") as [string, ...string[]];
      if (!names.includes(name)) continue;
      const value = rest.length ? rest.join("=") : words[i + 1];
      if (value && (rest.length || !value.startsWith("--"))) return filled(value.replace(/^(["'])(.*)\1$/s, "$2")) || null;
    }
    return null;
  };
  const count = (text: string | null | undefined) => (text && /^\d+$/.test(text) ? Number(text) : null);
  const served = words.indexOf("serve");
  const named = engine === "vllm" && served >= 0 && words[served + 1] && !words[served + 1]!.startsWith("-") ? filled(words[served + 1]!) : null;
  const model = option("--model-path", "--model", ...(engine === "llamacpp" ? ["-m", "--hf-repo", "-hf"] : [])) ?? named ?? env.get("LLAMA_ARG_MODEL") ?? env.get("LLAMA_ARG_HF_REPO") ?? null;
  const inside = option("--port") ?? env.get("LLAMA_ARG_PORT") ?? USUAL[engine];
  const bound = [c.NetworkSettings.Ports, c.HostConfig.PortBindings].map((all) => all?.[`${inside}/tcp`]?.[0]).find((b) => b?.HostPort);
  const devices = (c.HostConfig.DeviceRequests ?? []).flatMap((d) => d.DeviceIDs ?? []);
  const gpus = devices.length ? devices : (env.get("NVIDIA_VISIBLE_DEVICES") ?? "").split(",");
  const [slots, shared] = [count(env.get("LLAMA_ARG_N_PARALLEL") ?? option("-np", "--parallel")), count(env.get("LLAMA_ARG_CTX_SIZE") ?? option("-c", "--ctx-size"))];
  return {
    memoryMiB: null, heldMiB: null,
    name: c.Name.replace(/^\//, ""), container: c.Name.replace(/^\//, ""), engine, model,
    gpuIds: gpus.map((id) => id.trim()).filter((id) => /^\d+$/.test(id)).map(Number),
    port: c.HostConfig.NetworkMode === "host" ? count(inside) : count(bound?.HostPort), hostIp: bound?.HostIp ?? "",
    servedName: option("--served-model-name", ...(engine === "llamacpp" ? ["--alias", "-a"] : [])) ?? env.get("LLAMA_ARG_ALIAS") ?? model,
    contextLength: engine === "llamacpp" ? shared && Math.floor(shared / (slots || 1)) : count(option("--context-length", "--max-model-len")),
    apiKey: option("--api-key") ?? env.get({ sglang: "SGLANG_API_KEY", vllm: "VLLM_API_KEY", llamacpp: "LLAMA_API_KEY" }[engine]) ?? null,
    embedding: words.includes("--is-embedding") || /--(task|runner)[= ](embed|pooling)/.test(text) || words.includes("--embeddings") || words.includes("--embedding"),
  };
}

const real = (path: string) => (existsSync(path) ? realpathSync(path) : path);

/** The model servers in Docker that are not deployments of the store. Only containers of the three engines are looked into. */
export async function otherServers(store: Store, system: System, held?: Map<string, Held>): Promise<Server[]> {
  const rows = (await system.capture("docker", ["ps", "-a", "--no-trunc", "--format", "{{.ID}}|{{.Command}}"])).trim().split("\n");
  const ids = rows.filter((row) => engineOf(row)).map((row) => row.split("|")[0]!);
  if (!ids.length) return [];
  const all = JSON.parse(await system.capture("docker", ["inspect", ...ids])) as Inspected[];
  const own = real(store.deployments) + sep;
  const taken = deploymentNames(store);
  const found = await Promise.all(all.map(async (c): Promise<Server | null> => {
    const folder = c.Config.Labels?.["com.docker.compose.project.working_dir"] ?? "";
    const server = (real(folder) + sep).startsWith(own) ? null : readServer(c);
    if (!server) return null;
    const { Status: status, Health: health, ExitCode: code } = c.State;
    const state = status === "restarting" ? "failing" as const : status !== "running" ? "stopped" as const
      : health?.Status === "healthy" || (server.port !== null && (await system.healthy(addressOf(server), server.port))) ? "ready" as const
      // Nothing outside can ask it.
      : server.port === null && !health ? "running" as const : "loading" as const;
    const failed = state === "failing" || (state === "stopped" && code !== 0 && code !== 137 && code !== 143);
    const cause = failed ? diagnose(await logOfServer(server, system)) : null;
    return { ...server, heldMiB: held?.get(server.container) ?? null, name: taken.includes(server.name) ? `docker:${server.name}` : server.name, folder, state, cause: cause && { code: cause.code, title: cause.title, next: cause.next } };
  }));
  return found.filter((s) => s !== null).sort((a, b) => a.name.localeCompare(b.name));
}

/** Everything that serves a model on this machine: the store's deployments first, then the others. */
export async function allServers(store: Store, system: System): Promise<(Overview | Server)[]> {
  const held = await heldByContainers(system);
  return (await Promise.all([overviews(store, system, held), otherServers(store, system, held)])).flat();
}

/** The server of that name when it was not made here, and null when it is one of the store's or unknown. */
export async function findServer(store: Store, text: string, system: System): Promise<Server | null> {
  if (deploymentNames(store).includes(text) || /[/]/.test(text) || existsSync(text)) return null;
  return (await otherServers(store, system)).find((s) => s.name === text) ?? null;
}

const addressOf = ({ hostIp }: Pick<Server, "hostIp">) => (!hostIp || hostIp === "0.0.0.0" || hostIp === "::" ? "127.0.0.1" : hostIp);
const logOfServer = async ({ container, apiKey }: Pick<Server, "container" | "apiKey">, system: System, lines = 200) =>
  hideSecrets(await system.capture("docker", ["logs", "--tail", String(lines), container], undefined, true), apiKey);

const lineOf = (s: Server) => `${s.name}: ${s.state}${s.port === null ? ", with no port that can be reached from here" : ` on port ${s.port}`}.${s.cause ? ` Likely cause: ${s.cause.title} ${s.cause.next}` : ""}`;

/** Acts on a server that was not made here. Its settings are not known here, so it is never deleted. */
export async function actOnServer(action: Action, server: Server, { system, confirm, log, signal, lines = 20 }: Context): Promise<boolean> {
  const { container, name } = server;
  if (action === "ps") {
    log(`${lineOf(server)}\nModel ${server.model ?? "unknown"}. It was not made by Bring Me Model${server.folder ? `; its files are in ${server.folder}` : ""}.`);
    return true;
  }
  if (action === "logs" || action === "follow") {
    if (action === "logs") log((await logOfServer(server, system)).trimEnd() || "The log is empty.");
    log(`\n${lineOf(server)}`);
    if (action === "follow") await system.stream("docker", ["logs", "--follow", "--tail", String(lines), container], undefined, { hide: [server.apiKey], signal });
    return true;
  }
  if (action === "download" || action === "down") {
    throw new Problem("STATE", `${name} was not made by Bring Me Model.`, {
      why: action === "down" ? "Deleting it could lose settings that are not kept here." : "Where it keeps its model is not known here.",
      next: action === "down" ? `Stop it with: bring-me-model stop ${name}. To delete it, use the files it was made with${server.folder ? `, in ${server.folder}` : ""}.` : "Download the model the way that server was set up.",
    });
  }
  const up = isUp(server);
  if (action === "up" && up) throw new Problem("STATE", "It is already running.", { next: "Restart it, or stop it first." });
  if (action === "stop" && !up) throw new Problem("STATE", "It is not running.", { next: `Start it with: bring-me-model up ${name}` });
  if (!up) {
    await assertGpusFree(server.gpuIds, system);
    if (server.port !== null && !(await system.portFree(server.port))) throw new Problem("PORT-USED", `Port ${server.port} is already in use.`, { why: "Nothing was started.", next: "Stop what uses it." });
  }
  const command = ["docker", action === "up" ? "start" : action, container];
  const effect = up ? ` Whoever uses it is cut off${action === "restart" ? " until it is ready again" : ""}.` : ` Uses GPU ${server.gpuIds.join(", ") || "(not stated)"}.`;
  if (!(await confirm(`${name} was NOT made by Bring Me Model, and may belong to someone else.${effect}\n  ${command.join(" ")}`))) {
    log("Cancelled. Nothing was done.");
    return false;
  }
  await system.stream(command[0]!, command.slice(1));
  if (action === "stop") log("Stopped. Nothing was deleted.");
  else await waitFor(server, system, log);
  return true;
}

async function waitFor(server: Server, system: System, log: (line: string) => void): Promise<void> {
  if (server.port === null) return log("Started. It has no port that can be reached from here, so whether it is ready is not known.");
  log("Started. Waiting until it is ready. Leaving now would stop the waiting, not the server.");
  const started = Number((await system.capture("docker", ["inspect", "--format", "{{.RestartCount}}", server.container])).trim());
  for (let passed = 0; passed < 45 * 60; passed += 3) {
    const [status, restarts] = (await system.capture("docker", ["inspect", "--format", "{{.State.Status}}|{{.RestartCount}}", server.container])).trim().split("|");
    if (status !== "running" || Number(restarts) > started) {
      const end = await logOfServer(server, system, 400);
      const cause = diagnose(end);
      throw new Problem(cause?.code ?? "SERVER-STOPPED", "The server stopped while it was starting.", { why: cause?.title ?? "Its log gives no reason that is known here.", next: cause?.next ?? "Read the end of its log.", details: end.trim().split("\n").slice(-15).join("\n") });
    }
    if (await system.healthy(addressOf(server), server.port)) return log(`${server.name} is ready after ${passed} seconds, on port ${server.port}.`);
    await system.wait(3000);
  }
  throw new Problem("SERVER-SLOW", "The server is still not ready.", { why: "It has been loading for 45 minutes.", next: "It goes on by itself. Look at its log to see what it is doing." });
}

export async function tryOther(server: Server, prompt: string, options: { onText: (text: string) => void; model?: string; fetch?: typeof fetch }): Promise<Tried> {
  if (!isUp(server)) throw new Problem("STATE", "The server is not running.", { next: "Start it first." });
  if (server.port === null) throw new Problem("STATE", "It has no port that can be reached from here.", { next: "Publish one where it was set up." });
  const host = addressOf(server);
  const send = options.fetch ?? fetch;
  // What the server calls its model is certain; the command may leave it out.
  const names: string[] = await send(`http://${host}:${server.port}/v1/models`, { headers: server.apiKey ? { Authorization: `Bearer ${server.apiKey}` } : {}, signal: AbortSignal.timeout(5000) })
    .then(async (r) => (r.ok ? ((await r.json()) as { data: { id: string }[] }).data.map((m) => m.id) : []), (): string[] => []);
  const name = options.model ?? (names.includes(server.servedName!) ? server.servedName! : names[0] ?? server.servedName);
  if (!name) throw new Problem("SERVER-REPLY", "The server does not say what its model is called.", { next: "Give the name with --model." });
  return tryServer({ host, port: server.port, apiKey: server.apiKey, servedName: name, embedding: server.embedding, contextLength: server.contextLength }, prompt, options);
}
