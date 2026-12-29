import { Problem } from "@bring-me-model/core";
import { projectState, loadDeployment, modelOf } from "./deployment.js";
import type { System } from "./system.js";

export interface Tried {
  /** Seconds until the first part of the reply, or until the whole of a vector. */
  firstSeconds: number;
  tokens: number | null;
  tokensPerSecond: number | null;
  /** Numbers in the vector, for an embedding model. */
  dimensions?: number;
}

const TOKENS = 512;

/** Sends one prompt to a running deployment and passes the reply on as it comes. */
export async function tryModel(folder: string, prompt: string, { system, onText, model, fetch: send = fetch }: { system: System; onText: (text: string) => void; model?: string; fetch?: typeof fetch }): Promise<Tried> {
  const deployment = await loadDeployment(folder, system);
  const served = modelOf(deployment, model);
  const { manifest, port, hostIp, apiKey, contextLength } = served;
  if (manifest.kind === "speech") throw new Problem("INPUT", "A speech model needs a recording, not a text.", { next: "See the step Use it in its commands.txt." });
  if ((await projectState(deployment, system)) !== "running") throw new Problem("STATE", "The server is not running.", { next: "Start it first." });
  return tryServer({ host: !hostIp || hostIp === "0.0.0.0" ? "127.0.0.1" : hostIp, port, apiKey, servedName: manifest.servedName, embedding: manifest.kind === "embedding", contextLength }, prompt, { onText, fetch: send });
}

export interface Answering { host: string; port: number; apiKey: string | null; servedName: string; embedding: boolean; contextLength: number | null }

export async function tryServer({ host, port, apiKey, servedName, embedding, contextLength }: Answering, prompt: string, { onText, fetch: send = fetch }: { onText: (text: string) => void; fetch?: typeof fetch }): Promise<Tried> {
  const body = embedding
    ? { model: servedName, input: prompt }
    : { model: servedName, messages: [{ role: "user", content: prompt }], max_tokens: Math.min(TOKENS, Math.floor((contextLength ?? 2 * TOKENS) / 2)), stream: true, stream_options: { include_usage: true } };
  const started = performance.now();
  const noAnswer = (details: string) => new Problem("SERVER-REPLY", "The server did not answer.", { why: "It may still be loading.", next: "Look at its status and its log.", details });
  let response: Response;
  try {
    response = await send(`http://${host}:${port}/v1/${embedding ? "embeddings" : "chat/completions"}`, {
      method: "POST", headers: { "Content-Type": "application/json", ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) }, body: JSON.stringify(body),
    });
  } catch (error) {
    throw noAnswer(String((error as Error).cause ?? error));
  }
  if (!response.ok || !response.body) {
    const details = (await response.text()).slice(0, 2000);
    throw response.status >= 500 ? noAnswer(details) : new Problem("SERVER-REPLY", `The server refused the prompt (${response.status}).`, { next: "Add --verbose to see its answer.", details });
  }
  const since = () => (performance.now() - started) / 1000;
  if (embedding) {
    const { data } = (await response.json()) as { data: { embedding: number[] }[] };
    return { firstSeconds: since(), tokens: null, tokensPerSecond: null, dimensions: data[0]!.embedding.length };
  }
  let [first, last, rest] = [0, 0, ""];
  let tokens: number | null = null;
  const decoder = new TextDecoder();
  for await (const chunk of response.body as unknown as AsyncIterable<Uint8Array>) {
    const lines = (rest + decoder.decode(chunk, { stream: true })).split("\n");
    rest = lines.pop()!;
    for (const line of lines) {
      if (!line.startsWith("data: {")) continue;
      const data = JSON.parse(line.slice(6));
      if (data.error) throw noAnswer(JSON.stringify(data.error));
      const { content, reasoning_content: thought, reasoning } = data.choices?.[0]?.delta ?? {};
      const text = thought ?? reasoning ?? content;
      if (text) {
        last = since();
        first ||= last;
        onText(text);
      }
      if (data.usage) tokens = data.usage.completion_tokens;
    }
  }
  if (!first) throw new Problem("SERVER-REPLY", "The reply was empty.", { next: "Look at the log of the server." });
  return { firstSeconds: first, tokens, tokensPerSecond: tokens && tokens > 1 && last > first ? (tokens - 1) / (last - first) : null };
}
