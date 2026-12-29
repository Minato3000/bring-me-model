import { Problem,
  benchmarkCapacity,
  capacityIsLowerBound,
  spareSlots,
  stepPasses,
  type BenchmarkResult,
  type BenchmarkStep,
  type Targets,
} from "@bring-me-model/core";
import type { Context } from "./actions.js";
import { loadDeployment, modelOf, projectState } from "./deployment.js";

export interface LoadOptions {
  inputTokens: number;
  outputTokens: number;
  targets: Targets;
  /** Which model, when the folder serves several. */
  model?: string;
  maxConcurrency?: number;
  /** Requests each worker sends at one load level. */
  rounds?: number;
  fetch?: typeof fetch;
  random?: () => number;
  /** Called after each load level with everything measured so far, so it can be saved. */
  onProgress?: (result: BenchmarkResult) => void;
}

interface Sample {
  ok: boolean;
  firstToken: number;
  speed: number;
}

async function request(base: string, body: object, outputTokens: number, send: typeof fetch): Promise<Sample> {
  const started = performance.now();
  let first = 0;
  let last = 0;
  let tokens = 0;
  try {
    const response = await send(`${base}/v1/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok || !response.body) return { ok: false, firstToken: 0, speed: 0 };
    let buffered = "";
    const decoder = new TextDecoder();
    for await (const chunk of response.body as unknown as AsyncIterable<Uint8Array>) {
      buffered += decoder.decode(chunk, { stream: true });
      const lines = buffered.split("\n");
      buffered = lines.pop()!;
      for (const line of lines) {
        if (!line.startsWith("data: {")) continue;
        const data = JSON.parse(line.slice(6));
        if (data.choices?.length) {
          last = performance.now();
          first ||= last;
        }
        if (data.usage) tokens = data.usage.completion_tokens;
      }
    }
  } catch {
    return { ok: false, firstToken: 0, speed: 0 };
  }
  if (tokens !== outputTokens || last <= first) return { ok: false, firstToken: 0, speed: 0 };
  return { ok: true, firstToken: (first - started) / 1000, speed: ((tokens - 1) * 1000) / (last - first) };
}

/** Preemptions (vLLM) or retracted requests (SGLang) since the server started. */
async function preemptions(base: string, send: typeof fetch): Promise<number> {
  const response = await send(`${base}/metrics`);
  if (!response.ok) throw new Problem("SERVER-REPLY", "The server gave no counters.", { why: "Its /metrics address did not answer.", next: "Check that the server is ready, and that --enable-metrics (SGLang) or --metrics (llama.cpp) is in compose.yaml." });
  const text = await response.text();
  const matches = text.matchAll(/^(?:vllm:num_preemptions_total|sglang:num_retracted_reqs)\{[^}]*\} (\S+)/gm);
  return [...matches].reduce((sum, match) => sum + Number(match[1]), 0);
}

/**
 * Holds `concurrency` requests in flight. Workers start at random times and then send
 * back to back, so prompts arrive spread out rather than all at once.
 */
async function step(
  base: string,
  model: string,
  concurrency: number,
  options: LoadOptions,
  spreadMs: number,
): Promise<BenchmarkStep> {
  const send = options.fetch ?? fetch;
  const random = options.random ?? Math.random;
  const rounds = options.rounds ?? 3;
  const samples: Sample[] = [];
  const before = await preemptions(base, send);
  const worker = async () => {
    await new Promise((done) => setTimeout(done, random() * spreadMs));
    for (let round = 0; round < rounds; round++) {
      // Random token IDs, so no prompt is served from the prefix cache.
      const prompt = Array.from({ length: options.inputTokens }, () => 100 + Math.floor(random() * 99900));
      const body = {
        model, prompt, max_tokens: options.outputTokens, temperature: 0, ignore_eos: true,
        stream: true, stream_options: { include_usage: true },
      };
      const sample = await request(base, body, options.outputTokens, send);
      // The first request of each worker is warm-up, unless it failed.
      if (round > 0 || rounds === 1 || !sample.ok) samples.push(sample);
    }
  };
  await Promise.all(Array.from({ length: concurrency }, worker));
  const good = samples.filter((s) => s.ok);
  const firstTokens = good.map((s) => s.firstToken).sort((a, b) => a - b);
  return {
    concurrency,
    completed: good.length,
    failed: samples.length - good.length,
    preemptions: (await preemptions(base, send)) - before,
    firstTokenP99Seconds: firstTokens[Math.ceil(firstTokens.length * 0.99) - 1] ?? 0,
    tokensPerSecondMean: good.reduce((sum, s) => sum + s.speed, 0) / (good.length || 1),
  };
}

/** Doubles the load until the targets are missed, then binary-searches the boundary. */
export async function searchCapacity(
  measure: (concurrency: number) => Promise<BenchmarkStep>,
  targets: Targets,
  max: number,
  onStep: (step: BenchmarkStep) => void = () => {},
): Promise<BenchmarkStep[]> {
  const steps: BenchmarkStep[] = [];
  const passes = async (concurrency: number) => {
    const result = await measure(concurrency);
    steps.push(result);
    onStep(result);
    return stepPasses(result, targets);
  };
  let good = 0;
  let bad = 0;
  for (let n = 1; !bad && good < max; n = Math.min(n * 2, max)) {
    if (await passes(n)) good = n;
    else bad = n;
  }
  while (bad && bad - good > 1) {
    const middle = Math.floor((good + bad) / 2);
    if (await passes(middle)) good = middle;
    else bad = middle;
  }
  return steps.sort((a, b) => a.concurrency - b.concurrency);
}

/** The running model a test is for, how to reach it, and how many requests it runs at once. */
export async function targetOf(folder: string, options: { model?: string; fetch?: typeof fetch }, { system }: Context) {
  const whole = await loadDeployment(folder, system);
  const deployment = modelOf(whole, options.model);
  if ((await projectState(whole, system)) !== "running") {
    throw new Problem("STATE", "The server is not running.", { next: "Start it first." });
  }
  const { apiKey, dpSize, hostIp, manifest, maxRunning, port } = deployment;
  const plain = options.fetch ?? fetch;
  const send: typeof fetch = apiKey ? (url, init) => plain(url, { ...init, headers: { ...init?.headers, Authorization: `Bearer ${apiKey}` } }) : plain;
  // Above the engine's limit requests only queue, which would say nothing about the hardware.
  const limit = maxRunning === null ? Infinity : (maxRunning - spareSlots(manifest.engine)) * dpSize;
  return { deployment, base: `http://${!hostIp || hostIp === "0.0.0.0" ? "127.0.0.1" : hostIp}:${port}`, send, limit };
}

/** Load-tests a running deployment of the app, after confirmation. Returns null when declined. */
export async function runBenchmark(folder: string, options: LoadOptions, context: Context): Promise<BenchmarkResult | null> {
  const { deployment, base, send, limit } = await targetOf(folder, options, context);
  const { manifest, dpSize, tpSize } = deployment;
  if (manifest.kind === "embedding" || manifest.kind === "speech") throw new Error("This test is for models that write text.");
  if (options.inputTokens + options.outputTokens > deployment.contextLength) {
    throw new Problem("INPUT", `Prompt and reply together are longer than the ${deployment.contextLength} tokens this server allows.`, { next: "Choose smaller sizes." });
  }
  options = { ...options, fetch: send };
  const max = Math.min(options.maxConcurrency ?? 256, limit);
  if (max === limit) {
    context.log(
      `The deployment allows ${limit} requests at once, so the test stops there. ` +
        "To test higher, generate it again with a larger --max-running.",
    );
  }
  const message =
    `Load test of ${manifest.project} at ${base}:\n` +
    `  ${options.inputTokens} + ${options.outputTokens} tokens per request, up to ${max} at once.\n` +
    "A full search can take 20 minutes or more, keeps the GPU busy and slows other users of this server.\n" +
    "Results are saved after each load level.";
  if (!(await context.confirm(message))) {
    context.log("Cancelled. Nothing was done.");
    return null;
  }
  // Workers start across roughly one reply's duration.
  const spreadMs = options.random ? 0 : (options.outputTokens / options.targets.minTokensPerSecond) * 1000;
  const measured: BenchmarkStep[] = [];
  const result = (steps: BenchmarkStep[]): BenchmarkResult => ({
    schemaVersion: 1,
    model: manifest.model,
    revision: manifest.revision,
    engine: manifest.engine,
    image: deployment.image,
    kvCacheDtype: manifest.kvCacheDtype,
    ...(manifest.quantization ? { quantization: manifest.quantization } : {}),
    contextLength: deployment.contextLength,
    gpuNames: manifest.gpuNames,
    tpSize,
    dpSize,
    inputTokens: options.inputTokens,
    outputTokens: options.outputTokens,
    steps,
  });
  const steps = await searchCapacity(
    (n) => step(base, manifest.servedName, n, options, spreadMs),
    options.targets,
    max,
    (s) => {
      context.log(
        `${s.concurrency} at once: ${s.tokensPerSecondMean.toFixed(1)} tokens/s, first token p99 ` +
          `${s.firstTokenP99Seconds.toFixed(1)} s, failed ${s.failed}, preempted ${s.preemptions}`,
      );
      measured.push(s);
      options.onProgress?.(result([...measured].sort((a, b) => a.concurrency - b.concurrency)));
    },
  );
  const capacity = benchmarkCapacity(steps, options.targets);
  context.log(
    !capacity
      ? "No tested load met the targets."
      : `Largest load meeting the targets: ${capacity.concurrency}.` +
          (capacityIsLowerBound(steps, capacity, options.targets)
            ? " This was the highest load tested, so capacity may be higher."
            : ""),
  );
  return result(steps);
}
