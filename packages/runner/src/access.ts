import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { networkInterfaces } from "node:os";
import { join } from "node:path";
import { Problem, RECORD_FILE, type Access } from "@bring-me-model/core";
import { runAction, type Context } from "./actions.js";
import { loadDeployment, modelOf, projectState } from "./deployment.js";
import { findServer } from "./servers.js";
import { findFolder, keyOf, readRequest, writeFiles, type Store } from "./store.js";
import type { System } from "./system.js";

/** The address by which other machines reach this one; "localhost" when it has none. Docker's own networks do not count. */
export function ownAddress(all = networkInterfaces()): string {
  const found = Object.entries(all).filter(([name]) => !/^(docker|br-|veth|virbr|cni|flannel|lo)/.test(name))
    .flatMap(([, addresses]) => addresses ?? []).find((a) => a.family === "IPv4" && !a.internal && !a.address.startsWith("169.254."));
  return found?.address ?? "localhost";
}

const LOCAL = ["127.0.0.1", "localhost", "::1"];
const EVERY = ["", "0.0.0.0", "::"];
/** Where a server bound to an address is asked for by other programs. */
const outside = (hostIp: string) => (EVERY.includes(hostIp) ? ownAddress() : LOCAL.includes(hostIp) ? "localhost" : hostIp);

/** How an application reaches a server, whoever made it. */
export async function accessOf(store: Store, name: string, system: System, model?: string): Promise<Access & { ours: boolean }> {
  const server = await findServer(store, name, system);
  if (server) {
    if (server.port === null) throw new Problem("STATE", `${name} has no port that can be reached from here.`, { next: "Publish one where it was set up." });
    return { host: outside(server.hostIp), port: server.port, model: server.servedName ?? "default", kind: server.embedding ? "embedding" : "text", apiKey: server.apiKey, ours: false };
  }
  const { port, hostIp, apiKey, manifest } = modelOf(await loadDeployment(findFolder(store, name), system), model);
  return { host: outside(hostIp), port, model: manifest.servedName, kind: manifest.kind ?? "text", apiKey, ours: true };
}

/** What a server does at this moment. */
export interface Live {
  running: number;
  waiting: number;
  /** Tokens written since it started; null when it does not count them as they are written. */
  written: number | null;
  /** Tokens a second as the engine itself reports them. */
  tokensPerSecond: number | null;
  /** Milliseconds, to compare two readings. */
  at: number;
}

/** Reads a server's counters. Sends no prompt. */
export async function readLive({ host, port, apiKey }: Pick<Access, "host" | "port" | "apiKey">, send: typeof fetch = fetch): Promise<Live> {
  const failed = (why: string, next: string, details = "") => new Problem("SERVER-REPLY", "The server gives no live numbers.", { why, next, details });
  let text: string;
  try {
    const response = await send(`http://${host}:${port}/metrics`, { headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {}, signal: AbortSignal.timeout(5000) });
    if (!response.ok) throw failed(`Its /metrics page answered ${response.status}.`, "SGLang needs --enable-metrics, and llama.cpp needs --metrics, in its compose.yaml.");
    text = await response.text();
  } catch (error) {
    if (error instanceof Problem) throw error;
    throw failed("It did not answer.", "Check that it is running and ready.", String(error));
  }
  // One line for each copy of the model; together they are the server.
  const sum = (name: string): number | null => {
    const found = [...text.matchAll(new RegExp(`^${name}(?:\\{[^}]*\\})? (\\S+)`, "gm"))].map((m) => Number(m[1])).filter(Number.isFinite);
    return found.length ? found.reduce((a, b) => a + b, 0) : null;
  };
  const running = sum("sglang:num_running_reqs") ?? sum("vllm:num_requests_running") ?? sum("llamacpp:requests_processing");
  if (running === null) throw failed("Its /metrics page has no numbers that are known here.", "Update Bring Me Model, or raise an issue.");
  const own = sum("sglang:gen_throughput") ?? sum("llamacpp:predicted_tokens_seconds");
  return {
    running, waiting: sum("sglang:num_queue_reqs") ?? sum("vllm:num_requests_waiting") ?? sum("llamacpp:requests_deferred") ?? 0,
    written: sum("vllm:generation_tokens_total"), tokensPerSecond: running ? own : 0, at: Date.now(),
  };
}

/** Tokens a second between two readings; null while that is not known. */
export function speedOf(now: Live, before: Live | null): number | null {
  if (now.tokensPerSecond !== null) return now.tokensPerSecond;
  if (now.written === null || !before || before.written === null || now.at <= before.at || now.written < before.written) return null;
  return ((now.written - before.written) * 1000) / (now.at - before.at);
}

/**
 * Gives a deployment another API key and touches no other setting. One that runs is started anew with it.
 * Returns false when declined.
 */
export async function changeKey(folder: string, key: string, context: Context): Promise<boolean> {
  if (!/^[\w.-]{8,200}$/.test(key)) throw new Problem("INPUT", "That API key cannot be used.", { next: "Use 8 to 200 letters, digits, dots, dashes or underscores.", field: "API key" });
  if (!keyOf(folder)) throw new Problem("STATE", "This server has no API key of its own to change.", { why: "It was set up without one, or serves several models.", next: "Make its files again with a key: bring-me-model change NAME --api-key generate" });
  const { system, confirm, log } = context;
  const state = await projectState(await loadDeployment(folder, system), system);
  const running = state === "running";
  if (!(await confirm(`Change the API key?\n${running ? "The model restarts, often for some minutes. " : ""}Applications that use the old key stop working until they get the new one.`))) {
    log("Cancelled. Nothing was done.");
    return false;
  }
  const { edited } = readRequest(folder);
  const env = readFileSync(join(folder, ".env"), "utf8").replace(/^API_KEY=.*$/m, () => `API_KEY=${key}`);
  const record = JSON.parse(readFileSync(join(folder, RECORD_FILE), "utf8"));
  // The change was asked for here, so it does not count as an edit by hand.
  if (!edited.includes(".env")) record.request.made[".env"] = createHash("sha256").update(env).digest("hex");
  writeFiles(folder, { ".env": env, [RECORD_FILE]: `${JSON.stringify(record, null, 2)}\n` });
  if (running) await runAction("restart", folder, { ...context, quiet: true, confirm: async () => true });
  log("The API key is changed.");
  return true;
}
