import { parseBenchmark, type BenchmarkResult, type BenchmarkStep } from "./benchmark.js";
import type { Engine } from "./types.js";

/** Rough size of English text; other languages can differ a lot. */
export const LETTERS_PER_TOKEN = 4;
export const lettersToTokens = (letters: number): number => Math.ceil(letters / LETTERS_PER_TOKEN);

/** Each load level sends this many requests per slot; the first of each is warm-up. */
const ROUNDS = 4;
const INSIDE = "/tmp/bmm-benchmark.jsonl";

export interface BenchmarkCommandOptions {
  engine: Engine;
  /** Organisation/model, which is also its folder under /models in the container. */
  model: string;
  servedName: string;
  /** Its service in compose.yaml; "inference" unless the folder serves several models. */
  service?: string;
  /** The name of its API key in .env; numbered when the folder serves several models. */
  keyName?: string;
  inputTokens: number;
  outputTokens: number;
  /** Highest number of requests at once to test. */
  requests: number;
}

/** One request alone, half the load, and the load itself. */
export const benchmarkLevels = (requests: number): number[] =>
  [...new Set([1, Math.ceil(requests / 2), requests])].sort((a, b) => a - b);

export const benchmarkFile = (inputTokens: number, outputTokens: number): string => `benchmark-${inputTokens}-${outputTokens}.jsonl`;

/**
 * Shell commands that load-test a running deployment with random prompts, using the tool inside the
 * engine's own image. Run in the deployment's folder; they leave one result file there.
 */
export function benchmarkCommand(options: BenchmarkCommandOptions): string {
  const { engine, model, servedName, inputTokens, outputTokens, requests, service = "inference", keyName = "API_KEY" } = options;
  for (const [name, value] of Object.entries({ "Prompt tokens": inputTokens, "Reply tokens": outputTokens, Requests: requests })) {
    if (!Number.isInteger(value) || value < 1) throw new Error(`${name} must be a whole number above zero.`);
  }
  // One token gives no speed.
  if (outputTokens < 2) throw new Error("Reply tokens must be at least 2.");
  const file = benchmarkFile(inputTokens, outputTokens);
  if (engine === "llamacpp") return llamaCommand(options, service, file);
  const load =
    `--random-input-len ${inputTokens} --random-output-len ${outputTokens} ` +
    // A new seed each time, so no prompt is answered from the prefix cache.
    `--max-concurrency $n --num-prompts $((n * ${ROUNDS})) --seed $(date +%s)`;
  const tool =
    engine === "sglang"
      ? [
          "python3 -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port 8000",
          `--model /models/${model} --dataset-name random-ids --tokenize-prompt --random-range-ratio 1`,
          load,
          `--output-details --output-file ${INSIDE}`,
        ]
      : [
          "vllm bench serve --backend openai --base-url http://127.0.0.1:8000 --endpoint /v1/completions",
          `--model /models/${model} --served-model-name ${servedName} --dataset-name random --ignore-eos`,
          load,
          `--metadata bmm_input=${inputTokens} bmm_output=${outputTokens}`,
          `--save-result --save-detailed --append-result --result-filename ${INSIDE}`,
        ];
  return [
    "# The benchmark tool sends the server's API key.",
    `KEY=$(sed -n 's/^${keyName}=//p' .env)`,
    `docker compose exec -T ${service} rm -f ${INSIDE}`,
    `for n in ${benchmarkLevels(requests).join(" ")}; do`,
    `  docker compose exec -T -e "OPENAI_API_KEY=$KEY" ${service} ${tool.join(" \\\n    ")}`,
    "done",
    `docker compose cp ${service}:${INSIDE} ./${file}`,
  ].join("\n");
}

/**
 * llama.cpp's image has no load tester, so the shell and curl inside it do the work. The server
 * itself reports how long each reply took; the rest of the time was the wait for the first token.
 */
function llamaCommand({ model, inputTokens, outputTokens, requests }: BenchmarkCommandOptions, service: string, file: string): string {
  return `docker compose exec -T ${service} bash -s > ${file} <<'EOF'
worker() { # requests at once, number of this worker
  for round in $(seq ${ROUNDS}); do
    reply=$(awk -v seed="$RANDOM$2$round" 'BEGIN {
        srand(seed); printf "{\\"prompt\\":[1000"
        for (i = 1; i < ${inputTokens}; i++) printf ",%d", 1000 + int(rand() * 28000)
        print "],\\"n_predict\\":${outputTokens},\\"ignore_eos\\":true,\\"cache_prompt\\":false,\\"response_fields\\":[\\"timings\\"]}" }' |
      curl -s -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" -d @- \\
        -w ',"seconds":%{time_total}' http://127.0.0.1:8000/completion)
    echo "{\\"backend\\":\\"llamacpp\\",\\"model_id\\":\\"${model}\\",\\"input\\":${inputTokens},\\"output\\":${outputTokens},\\"at_once\\":$1,\\"round\\":$round,\\"reply\\":\${reply/#,/null,}}"
  done
}
for n in ${benchmarkLevels(requests).join(" ")}; do
  for i in $(seq $n); do worker $n $i & done; wait
done
EOF`;
}

/** The lines of that command, one for each request, in the form the other engines' tools use. */
function fromLlama(lines: Record<string, any>[]): Record<string, unknown>[] {
  return [...new Set(lines.map((line) => line.at_once))].map((level) => {
    // The first request of each worker is the warm-up.
    const own = lines.filter((line) => line.at_once === level).sort((a, b) => a.round - b.round);
    const ms = (line: Record<string, any>) => Number(line.reply?.timings?.predicted_ms ?? 0);
    return {
      backend: "llamacpp", model_id: own[0]!.model_id, max_concurrency: level, bmm_input: own[0]!.input, bmm_output: own[0]!.output,
      ttfts: own.map((line) => Math.max(0, Number(line.seconds) - ms(line) / 1000)),
      itls: own.map((line) => [ms(line) / 1000]),
      output_lens: own.map((line) => Number(line.reply?.timings?.predicted_n ?? 0)),
      errors: own.map((line) => (line.reply?.timings ? "" : "no reply")),
    };
  });
}

/** What a result file from the engine's tool does not say about the setup it ran on. */
export type BenchmarkSetup = Omit<BenchmarkResult, "schemaVersion" | "steps" | "inputTokens" | "outputTokens" | "origin">;

const NOT_A_RESULT = "This is not a benchmark result.";
const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);

/** One load level as the engine's tool recorded it, without its warm-up requests. */
function toStep(run: Record<string, unknown>): BenchmarkStep {
  const concurrency = Number(run.max_concurrency);
  const firstTokens = list(run.ttfts).map(Number);
  const gaps = list(run.itls).map(list);
  const lengths = list(run.output_lens).map(Number);
  if (!Number.isInteger(concurrency) || concurrency < 1 || !firstTokens.length || gaps.length !== firstTokens.length) {
    throw new Error(`${NOT_A_RESULT} It lacks the details of each request; use the benchmark command exactly as given.`);
  }
  const errors = list(run.errors);
  const requests = firstTokens.map((firstToken, i) => {
    const seconds = gaps[i]!.reduce<number>((sum, gap) => sum + Number(gap), 0);
    const ok = !errors[i] && lengths[i]! > 1 && seconds > 0;
    return { ok, firstToken, speed: ok ? (lengths[i]! - 1) / seconds : 0 };
  });
  // The first request of each slot starts at the same instant as the others, which real traffic does not.
  const counted = requests.filter((r, i) => i >= concurrency || !r.ok || requests.length <= concurrency);
  const good = counted.filter((r) => r.ok);
  const sorted = good.map((r) => r.firstToken).sort((a, b) => a - b);
  return {
    concurrency,
    completed: good.length,
    failed: counted.length - good.length,
    preemptions: null,
    firstTokenP99Seconds: sorted[Math.ceil(sorted.length * 0.99) - 1] ?? 0,
    tokensPerSecondMean: good.reduce((sum, r) => sum + r.speed, 0) / (good.length || 1),
  };
}

/**
 * Reads a result: a bring-me-model file as it is, or the file the benchmark command leaves, completed
 * with the setup it ran on. That file does not name the GPU or settings, so `setup` is taken on trust,
 * but an engine or model that contradicts it is refused.
 */
export function readBenchmark(source: string, setup: BenchmarkSetup | null): BenchmarkResult {
  // Python writes these for an unlimited request rate; they are not JSON.
  const text = source.replace(/:\s*(?:-?Infinity|NaN)\b/g, ": null");
  let runs: Record<string, unknown>[];
  try {
    const whole = JSON.parse(text) as Record<string, unknown>;
    if (whole?.schemaVersion !== undefined) return parseBenchmark(text);
    runs = [whole];
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error;
    try {
      runs = text.split("\n").filter((line) => line.trim()).map((line) => JSON.parse(line));
    } catch {
      throw new Error(NOT_A_RESULT);
    }
  }
  if (!runs.length || runs.some((run) => !run || typeof run !== "object")) throw new Error(NOT_A_RESULT);
  if (runs.every((run) => run.backend === "llamacpp" && run.at_once)) runs = fromLlama(runs);
  const steps = runs.map(toStep);
  if (!setup) throw new Error("This file does not say which model, engine and GPU it ran on. Name its deployment folder.");

  const sizes = (run: Record<string, unknown>) =>
    [run.bmm_input ?? run.random_input_len, run.bmm_output ?? run.random_output_len].map(Number) as [number, number];
  const [inputTokens, outputTokens] = sizes(runs[0]!);
  if (!(inputTokens > 0 && outputTokens > 0)) throw new Error(`${NOT_A_RESULT} It does not give its prompt and reply sizes.`);
  for (const run of runs) {
    const engine: Engine = run.backend === "sglang" || run.backend === "llamacpp" ? run.backend : "vllm";
    if (engine !== setup.engine) throw new Error(`This result is from ${engine}, not ${setup.engine}.`);
    const path = run.model_id ?? (run.server_info as Record<string, unknown> | null)?.model_path;
    if (typeof path === "string" && !path.endsWith(setup.model)) throw new Error(`This result is for ${path}, not ${setup.model}.`);
    if (sizes(run).join() !== `${inputTokens},${outputTokens}`) throw new Error("The file mixes request sizes; keep one size in each file.");
  }
  // A level that was run twice counts once: the later run.
  const latest = new Map(steps.map((step) => [step.concurrency, step]));
  return {
    schemaVersion: 1,
    ...setup,
    inputTokens,
    outputTokens,
    steps: [...latest.values()].sort((a, b) => a.concurrency - b.concurrency),
  };
}

/** A file name that tells results apart in a shared folder. */
export function benchmarkName(result: BenchmarkResult): string {
  const slug = (text: string) => text.toLowerCase().replace(/[^a-z0-9.]+/g, "-").replace(/^-+|-+$/g, "");
  const { model, gpuNames, engine, contextLength, inputTokens, outputTokens, quantization } = result;
  const gpu = `${gpuNames.length}x-${slug((gpuNames[0] ?? "gpu").replace(/^NVIDIA /, ""))}`;
  return `benchmark-${slug(model)}${quantization ? `-${slug(quantization)}` : ""}-${gpu}-${engine}-${contextLength}-${inputTokens}-${outputTokens}.json`;
}
