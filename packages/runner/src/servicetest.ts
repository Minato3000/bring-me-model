import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { Problem } from "@bring-me-model/core";
import { cancelled, type Context } from "./actions.js";
import { targetOf } from "./loadtest.js";

/** A load test of a model that answers all at once: texts to vectors, or recordings to text. */
export interface ServiceResult {
  schemaVersion: 1;
  kind: "embedding" | "speech";
  model: string;
  revision: string;
  engine: string;
  image: string;
  contextLength: number;
  gpuNames: string[];
  dpSize: number;
  /** Tokens of each text; null for a recording. */
  inputTokens: number | null;
  /** The recording's file name; null for texts. */
  recording: string | null;
  steps: ServiceStep[];
}

export interface ServiceStep {
  /** Requests kept in flight. */
  concurrency: number;
  completed: number;
  failed: number;
  perSecond: number;
  waitMedianSeconds: number;
  waitP95Seconds: number;
}

export interface ServiceOptions {
  /** Tokens of each text, for an embedding model. */
  inputTokens?: number;
  /** A file to transcribe, for a speech model. */
  recording?: string;
  model?: string;
  maxConcurrency?: number;
  /** How long each load level lasts. */
  seconds?: number;
  fetch?: typeof fetch;
}

const doubling = (max: number): number[] => {
  const levels: number[] = [];
  for (let n = 1; n < max; n *= 2) levels.push(n);
  return [...levels, max];
};

/** Tests a running embedding or speech model, after confirmation. Returns null when declined. */
export async function runServiceBenchmark(folder: string, options: ServiceOptions, context: Context): Promise<ServiceResult | null> {
  const { deployment, base, send, limit } = await targetOf(folder, options, context);
  const { manifest, contextLength, dpSize, image } = deployment;
  const { kind, servedName } = manifest;
  if (kind !== "embedding" && kind !== "speech") throw new Error("This test is for embedding and speech models.");
  const { inputTokens = null, recording = null, seconds = 5 } = options;
  let ask: () => Promise<Response>;
  if (kind === "embedding") {
    if (!inputTokens) throw new Problem("INPUT", "Say how long a text is, in tokens.");
    if (inputTokens > contextLength) throw new Problem("INPUT", `A text is longer than the ${contextLength} tokens this server allows.`, { next: "Choose a smaller size." });
    // Random token IDs, so no text is answered from a cache; these exist in small vocabularies too.
    ask = () => send(`${base}/v1/embeddings`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: servedName, input: Array.from({ length: inputTokens }, () => 2000 + Math.floor(Math.random() * 27000)) }),
    });
  } else {
    if (!recording) throw new Problem("INPUT", "A speech model is tested with a recording of yours.", { next: "Choose a file such as speech.wav, with a typical length." });
    let sound: Blob;
    try {
      sound = new Blob([readFileSync(recording)]);
    } catch {
      throw new Problem("FILE-MISSING", `${recording} cannot be read.`, { next: "Check the path." });
    }
    ask = () => {
      const form = new FormData();
      form.set("model", servedName);
      form.set("file", sound, basename(recording));
      return send(`${base}/v1/audio/transcriptions`, { method: "POST", body: form });
    };
  }

  const levels = doubling(Math.max(1, Math.min(options.maxConcurrency ?? 64, limit)));
  const things = kind === "embedding" ? "texts" : "recordings";
  const message =
    `Load test of ${manifest.project} at ${base}:\n` +
    `  ${kind === "embedding" ? `Texts of ${inputTokens} tokens` : `The recording ${basename(recording!)}`}, up to ${levels.at(-1)} at once.\n` +
    `It takes about ${Math.ceil((levels.length * (seconds + 1)) / 10) * 10} seconds, keeps the GPU busy and slows other users of this server.`;
  if (!(await context.confirm(message))) {
    context.log("Cancelled. Nothing was done.");
    return null;
  }
  // One alone first: it warms the server up, and shows a mistake before many are sent.
  const refuse = (details: string) => new Problem("SERVER-REPLY", "The server refused the first request.", { next: "Look at its log.", details });
  const first = await ask().catch((error) => { throw refuse(String(error)); });
  const answer = await first.text();
  if (!first.ok) throw refuse(`${first.status} ${answer.slice(0, 1000)}`);

  const steps: ServiceStep[] = [];
  for (const concurrency of levels) {
    const waits: number[] = [];
    let failed = 0;
    const started = performance.now();
    const worker = async () => {
      do {
        const sent = performance.now();
        try {
          const response = await ask();
          await response.arrayBuffer();
          if (response.ok) waits.push((performance.now() - sent) / 1000);
          else failed++;
        } catch {
          failed++;
        }
      } while (!failed && !context.signal?.aborted && performance.now() - started < seconds * 1000);
    };
    await Promise.all(Array.from({ length: concurrency }, worker));
    if (context.signal?.aborted) throw cancelled();
    const elapsed = (performance.now() - started) / 1000;
    waits.sort((a, b) => a - b);
    const at = (share: number) => waits[Math.max(0, Math.ceil(waits.length * share) - 1)] ?? 0;
    const step = { concurrency, completed: waits.length, failed, perSecond: waits.length / elapsed, waitMedianSeconds: at(0.5), waitP95Seconds: at(0.95) };
    steps.push(step);
    context.log(`${concurrency} at once: ${step.perSecond.toFixed(1)} ${things}/s, wait ${step.waitMedianSeconds.toFixed(2)} s, slowest 5% above ${step.waitP95Seconds.toFixed(2)} s${failed ? `, failed ${failed}` : ""}`);
    if (failed) break;
  }
  const good = steps.filter((s) => !s.failed);
  if (good.length) {
    const most = good.reduce((a, b) => (b.perSecond > a.perSecond ? b : a));
    context.log(`Most in a second: ${most.perSecond.toFixed(1)} ${things}, with ${most.concurrency} at once.`);
  }
  return {
    schemaVersion: 1, kind, model: manifest.model, revision: manifest.revision, engine: manifest.engine, image, contextLength,
    gpuNames: manifest.gpuNames, dpSize, inputTokens: kind === "embedding" ? inputTokens : null, recording: kind === "speech" ? basename(recording!) : null, steps,
  };
}
