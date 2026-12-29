/** A load test of one deployment, written by the runner and read by the planner. */
export interface BenchmarkStep {
  /** Requests kept in flight. */
  concurrency: number;
  completed: number;
  failed: number;
  /** Null when the tool that ran the test does not record them. */
  preemptions: number | null;
  firstTokenP99Seconds: number;
  tokensPerSecondMean: number;
}

export interface BenchmarkResult {
  schemaVersion: 1;
  model: string;
  revision: string;
  engine: string;
  image: string;
  kvCacheDtype: string;
  /** "fp8" when the engine made the weights smaller while loading them; the version of a GGUF model. */
  quantization?: string;
  contextLength: number;
  gpuNames: string[];
  /** Absent in older results, which split one copy across all their GPUs. */
  tpSize?: number;
  dpSize?: number;
  inputTokens: number;
  outputTokens: number;
  steps: BenchmarkStep[];
  /** Set when loaded: this project's own measurement, or one somebody contributed. Absent: the user's own. */
  origin?: "stored" | "community";
}

export interface Targets {
  minTokensPerSecond: number;
  maxFirstTokenSeconds: number;
}

export const DEFAULT_TARGETS: Targets = { minTokensPerSecond: 20, maxFirstTokenSeconds: 3 };

export const stepPasses = (step: BenchmarkStep, targets: Targets): boolean =>
  step.completed > 0 &&
  step.failed === 0 &&
  !step.preemptions &&
  step.tokensPerSecondMean >= targets.minTokensPerSecond &&
  step.firstTokenP99Seconds <= targets.maxFirstTokenSeconds;

/** The largest tested load that meets the targets, below the first one that does not. */
export function benchmarkCapacity(steps: BenchmarkStep[], targets: Targets): BenchmarkStep | null {
  let best: BenchmarkStep | null = null;
  for (const step of [...steps].sort((a, b) => a.concurrency - b.concurrency)) {
    if (!stepPasses(step, targets)) break;
    best = step;
  }
  return best;
}

export function parseBenchmark(json: string): BenchmarkResult {
  const data = JSON.parse(json) as BenchmarkResult;
  const numbers = (step: BenchmarkStep) =>
    [step.concurrency, step.completed, step.failed, step.preemptions ?? 0, step.firstTokenP99Seconds, step.tokensPerSecondMean]
      .every((v) => typeof v === "number" && v >= 0);
  if (data?.schemaVersion !== 1 || !Array.isArray(data.steps) || !data.steps.every(numbers) || !Array.isArray(data.gpuNames)) {
    throw new Error("This file is not a benchmark result.");
  }
  delete data.origin;
  return data;
}

/** True when no higher load was seen to fail, so the real capacity may be above the one found. */
export const capacityIsLowerBound = (steps: BenchmarkStep[], best: BenchmarkStep, targets: Targets): boolean =>
  !steps.some((step) => step.concurrency > best.concurrency && !stepPasses(step, targets));

/** Why a result does not describe this setup; empty when it does. */
export function benchmarkMismatches(
  result: BenchmarkResult,
  setup: Omit<BenchmarkResult, "schemaVersion" | "steps">,
): string[] {
  const keys = [
    "model", "revision", "engine", "image", "kvCacheDtype", "quantization", "contextLength", "gpuNames", "tpSize", "dpSize",
    "inputTokens", "outputTokens",
  ] as const;
  const layout = (r: typeof setup) => ({ ...r, tpSize: r.tpSize ?? r.gpuNames.length, dpSize: r.dpSize ?? 1 });
  const [a, b] = [layout(result), layout(setup)];
  return keys.filter((key) => JSON.stringify(a[key]) !== JSON.stringify(b[key]));
}
