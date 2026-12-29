import { Problem } from "./problem.js";
import { checkFit, requestsOf, runsOn } from "./fit.js";
import { requestBytes } from "./windows.js";
import { benchmarkCapacity, benchmarkMismatches, capacityIsLowerBound, DEFAULT_TARGETS, type BenchmarkResult } from "./benchmark.js";
import { defaultImage, madeOf, spareSlots } from "./generate.js";
import { activeWeights, audioTokens, imageTokens, isEncoder, isWhisper, kindOf, languageConfig, writingWeights } from "./kind.js";
import { maxActiveUsers, slotsForUsers } from "./users.js";
import type { Engine, Fit, FitOptions, MachineSpecs, ModelInfo } from "./types.js";

const MiB = 1024 * 1024;
const TP_SIZES = [1, 2, 4, 8];
/** Share of requests allowed to wait for a free slot. */
const DEFAULT_MAX_WAIT = 0.01;

export interface GpuTable {
  gpus: {
    name: string;
    /** Other names nvidia-smi gives to editions of this card. */
    aka?: string[];
    bandwidthGBs: number;
    source: string;
    /** BF16 speed of the tensor cores; estimated from the bandwidth when missing. */
    teraflops?: number;
    teraflopsSource?: string;
    memoryGB: number;
    memorySource?: string;
    /** Readings from a real idle card, used by presets in place of memoryGB. */
    idle?: { totalMiB: number; freeMiB: number; source: string };
  }[];
}

export const gpuNamed = (table: GpuTable, name: string) => table.gpus.find((g) => g.name === name || g.aka?.includes(name));

/** TFLOPS per GB/s of the listed card with the least, for a card whose processing power is not given. */
const LEAST_POWER = 0.19;
/** An image model whose config does not say how many tokens an image takes. */
const IMAGE_TOKENS = 1400;
/** Embedding requests an engine is told to hold at once; more wait in its queue for a moment. */
const MOST_EMBEDDING = 512;

export interface Presets {
  contextTokens: number[];
  outputTokens: number[];
  concurrentRequests: number[];
  /** Benchmarked requests at once against the limits of the same setup: memory and its speed, and processing power. */
  benchmarkedShare?: Partial<Record<Engine, { measured: number; theoretical: number; processing: number }>>;
  /** Share of a GPU's processing power reached while reading prompts. */
  promptShare: Record<Exclude<Engine, "llamacpp"> | "encoder", number>;
  /** Values offered beside the input boxes. */
  choices: Record<"requests" | "users" | "activeShare" | "inputTokens" | "outputTokens" | "embeddingTokens" | "images" | "audioSeconds", number[]>;
  /** Typical requests of the kinds that are not plain text. */
  kinds: {
    image: { inputTokens: number; outputTokens: number; requestsPerMinutePerUser: number; images: number };
    embedding: { inputTokens: number; requestsPerMinutePerUser: number };
    speech: { audioSeconds: number; outputTokensPerSecond: number; requestsPerMinutePerUser: number };
  };
  /** A typical request, used when no size is given. */
  defaults: { inputTokens: number; outputTokens: number; requestsPerMinutePerUser: number };
  workloads: Record<string, { inputTokens: number; outputTokens: number; requestsPerMinutePerUser: number }>;
}

/**
 * How a number was obtained. "assumed" depends on what the user told us or on a default.
 * "estimated" is scaled from a benchmark of another setup; "measured" is from a benchmark of this one.
 */
export type Basis = "read" | "calculated" | "assumed" | "estimated" | "measured";

export interface Value {
  value: number;
  basis: Basis;
}

export interface PlanOptions extends FitOptions {
  /** Name of a workload preset; without one, the default request fills what is not given below. */
  workload?: string;
  /** Expected prompt and reply size of a typical request. */
  inputTokens?: number;
  outputTokens?: number;
  /** Image models: images in each request, counted at 1024 x 1024. */
  images?: number;
  /** Speech models: length of each recording. */
  audioSeconds?: number;
  /** Requests that must run at the same time. */
  requests?: number;
  /** People to serve, instead of requests; turned into requests at once. Needs a reply size and a rate. */
  users?: number;
  /** Share of those people active at the busiest time, above 0 and up to 1 (the default). */
  activeShare?: number;
  /** Slowest acceptable generation speed per request. */
  minTokensPerSecond?: number;
  requestsPerMinutePerUser?: number;
  maxWaitProbability?: number;
  maxFirstTokenSeconds?: number;
  /** A load test of this setup; ignored, with a note, if it describes another one. */
  benchmark?: BenchmarkResult;
  /** Results to look in for this exact setup when `benchmark` is absent or describes another. */
  stored?: BenchmarkResult[];
  engineImage?: string;
  /** A benchmark result: speed per request with this many requests running. */
  measured?: { requests: number; tokensPerSecond: number; firstTokenSeconds?: number };
}

export interface Plan {
  status: "fits" | "does-not-fit";
  /** Pass to generate(), together with settings. */
  fit: Fit;
  settings: { maxRunningRequests?: number };
  /** The fit's figures, each labelled with how it was obtained. */
  values: Record<"contextTokens" | "gpus" | "weightsMiBPerGpu" | "kvBytesPerToken" | "kvCapacityTokens" | "memFraction", Value>;
  /** Requests that fit with every one at full context. */
  guaranteedRequests: Value;
  /** Requests that fit at the expected size, over all copies; longer ones would reduce it. */
  typicalRequests: Value | null;
  /** Limit on tokens/s per request with every request at full length. Null when it cannot be worked out. */
  speedCeiling: { requests: number; tokensPerSecond: Value } | null;
  /** What to plan for: benchmarked, or the theoretical limit scaled by what benchmarks reached. */
  expectedRequests: Value;
  /** The hardware limit: the most that memory, memory speed and processing power allow. Not reached in practice. */
  theoreticalRequests: Value;
  /** Where the theoretical limit comes from. */
  limitedBy: "memory" | "speed" | "processing";
  /** Where the expected figure comes from. */
  speedBasis: "measured" | "estimated";
  /** Names of the GPUs used. */
  gpuNames: string[];
  /** Tokens/s of one request alone, by calculation; null when it cannot be worked out. */
  speedOfOne: number | null;
  /** Slowest speed accepted. */
  targetSpeed: number;
  /** Embeddings: texts a second, at the most and to plan for. Null for models that write text. */
  perSecond: { theoretical: number; expected: number } | null;
  /** Tokens/s per request that a benchmark showed at the supported load. */
  measuredSpeed: number | null;
  /** The benchmark behind these figures. `requests` is the largest load that met the targets, 0 for none. */
  benchmark: { origin: "yours" | "stored" | "community"; requests: number; minTokensPerSecond: number; higherFailed: boolean } | null;
  /** Requests running together that activeUsers, the speed ceiling and settings refer to. */
  runningRequests: number;
  activeUsers: Value | null;
  /** Inputs to the speed ceiling and user count, for explaining them. Null when not used. */
  workings: {
    tokensPerRequest: number;
    inputTokens: number;
    outputTokens: number;
    /** Images in each request and the tokens they add to it. */
    images: { count: number; tokens: number } | null;
    audioSeconds: number | null;
    bandwidth: { bytesPerSecond: number; source: string } | null;
    /** What the limit of processing power was worked out from. `seconds` is how long one request may take. */
    power: { teraflops: number; weights: number; seconds: number; limit: number; source: string } | null;
    users: { slots: number; requestsPerMinute: number; secondsPerRequest: number; maxWait: number } | null;
  };
  requirement: {
    requests: number;
    /** Active users those requests come from, when users were asked for. */
    activeUsers: number | null;
    tokensPerRequest: number;
    kvMiB: Value;
    /** True up to the expected requests, false above the theoretical limit, null between them. */
    met: boolean | null;
    /** GPUs that would satisfy it on this machine, if any. */
    tpSize: number | null;
  } | null;
  notes: string[];
}

function positive(value: number | undefined, name: string): void {
  if (value !== undefined && !(value > 0)) throw new Error(`${name} must be greater than zero.`);
}

export function contextChoices(model: ModelInfo, presets: Presets): { tokens: number; enabled: boolean }[] {
  const config = languageConfig(model);
  const max = typeof config.max_position_embeddings === "number" ? config.max_position_embeddings : null;
  const tokens = [...new Set([...presets.contextTokens, ...(max ? [max] : [])])].sort((a, b) => a - b);
  return tokens.map((t) => ({ tokens: t, enabled: max === null || t <= max }));
}

const isMixtureOfExperts = (model: ModelInfo): boolean => {
  const config = languageConfig(model);
  return Boolean(config.num_experts ?? config.num_local_experts ?? config.num_experts_per_tok);
};

interface Sized {
  images: { count: number; tokens: number } | null;
  audioSeconds: number | null;
}

/** The typical request of a model that is not plain text, turned into tokens. */
function sizeByKind(model: ModelInfo, options: PlanOptions, presets: Presets, notes: string[]): { options: PlanOptions; sized: Sized } {
  const kind = kindOf(model);
  const none: Sized = { images: null, audioSeconds: null };
  if (kind === "embedding") {
    const { inputTokens, requestsPerMinutePerUser } = presets.kinds.embedding;
    return {
      options: { ...options, inputTokens: options.inputTokens ?? inputTokens, outputTokens: 0, requestsPerMinutePerUser: options.requestsPerMinutePerUser ?? requestsPerMinutePerUser },
      sized: none,
    };
  }
  if (kind === "speech") {
    const usual = presets.kinds.speech;
    const audioSeconds = options.audioSeconds ?? usual.audioSeconds;
    positive(audioSeconds, "Recording length");
    if (isWhisper(model) && audioSeconds > 30) throw new Error("Whisper hears 30 seconds at a time: send longer recordings in parts of 30 seconds.");
    return {
      options: {
        ...options,
        inputTokens: audioTokens(model, audioSeconds),
        outputTokens: Math.ceil(audioSeconds * usual.outputTokensPerSecond),
        requestsPerMinutePerUser: options.requestsPerMinutePerUser ?? usual.requestsPerMinutePerUser,
      },
      sized: { ...none, audioSeconds },
    };
  }
  if (kind !== "image" || options.images === 0) return { options, sized: none };
  const usual = presets.kinds.image;
  const count = options.images ?? usual.images;
  if (!Number.isInteger(count) || count < 0) throw new Error("The number of images must be a whole number.");
  const each = imageTokens(model.config);
  if (each === null) notes.push(`This model does not say how many tokens an image takes; ${IMAGE_TOKENS} are assumed.`);
  const tokens = count * (each ?? IMAGE_TOKENS);
  const text = options.inputTokens ?? (options.workload === undefined ? usual.inputTokens : presets.workloads[options.workload]?.inputTokens);
  return { options: { ...options, inputTokens: text === undefined ? undefined : text + tokens }, sized: { ...none, images: { count, tokens } } };
}

function withDefaults(
  options: PlanOptions,
  presets: Presets,
): PlanOptions & Required<Pick<PlanOptions, "inputTokens" | "outputTokens" | "requestsPerMinutePerUser">> {
  const preset = options.workload === undefined ? presets.defaults : presets.workloads[options.workload];
  if (!preset) {
    throw new Error(`Unknown workload "${options.workload}". Choose one of: ${Object.keys(presets.workloads).join(", ")}.`);
  }
  return {
    ...options,
    inputTokens: options.inputTokens ?? preset.inputTokens,
    outputTokens: options.outputTokens ?? preset.outputTokens,
    requestsPerMinutePerUser: options.requestsPerMinutePerUser ?? preset.requestsPerMinutePerUser,
  };
}

export function planCapacity(
  model: ModelInfo,
  specs: MachineSpecs,
  table: GpuTable,
  presets: Presets,
  request: PlanOptions = {},
): Plan {
  const notes: string[] = [];
  const kind = kindOf(model);
  const { options: byKind, sized } = sizeByKind(model, request, presets, notes);
  const options = withDefaults(byKind, presets);
  const engine: Engine = options.engine ?? (model.gguf ? "llamacpp" : "sglang");
  if (model.gguf && options.contextLength === undefined) {
    // Every request has its whole context set aside, so the shortest one that holds a typical request serves the most.
    const typical = options.inputTokens + options.outputTokens;
    options.contextLength = Math.min(presets.contextTokens.find((c) => c >= typical) ?? typical, Number(model.config.max_position_embeddings) || Infinity);
  }
  const embeds = kind === "embedding";
  if (options.users !== undefined) {
    if (options.requests !== undefined) throw new Error("Give requests at once or users, not both.");
  }
  for (const [name, value] of Object.entries({
    "Input tokens": options.inputTokens,
    "Output tokens": embeds ? undefined : options.outputTokens,
    Requests: options.requests,
    Users: options.users,
    "Minimum speed": options.minTokensPerSecond,
    "Requests per minute": options.requestsPerMinutePerUser,
    "Measured requests": options.measured?.requests,
    "Measured speed": options.measured?.tokensPerSecond,
    "First-token target": options.maxFirstTokenSeconds,
  })) {
    positive(value, name);
  }
  // Every answer needs a speed to judge by.
  const target = options.minTokensPerSecond ?? DEFAULT_TARGETS.minTokensPerSecond;
  const maxWait = options.maxWaitProbability ?? DEFAULT_MAX_WAIT;
  if (!(maxWait > 0 && maxWait < 1)) throw new Error("The waiting probability must be between 0 and 1.");

  const activeShare = options.activeShare ?? 1;
  if (!(activeShare > 0 && activeShare <= 1)) throw new Error("The active share must be above 0 and at most 100%.");
  const activeNeeded = options.users === undefined ? null : Math.ceil(options.users * activeShare);
  // A text is answered in one go, so its whole time is the wait for the answer.
  const slotsNeeded = (firstToken: number, speed: number) =>
    slotsForUsers(activeNeeded!, options.requestsPerMinutePerUser, firstToken + options.outputTokens / speed, maxWait);
  // Until a speed is measured, requests are taken to run at the slowest speed accepted.
  let requests =
    activeNeeded === null
      ? options.requests
      : slotsNeeded(options.maxFirstTokenSeconds ?? DEFAULT_TARGETS.maxFirstTokenSeconds, target);

  const otherImage = options.engineImage !== undefined && options.engineImage !== defaultImage(engine);
  const fitOptions = { ...options, otherImage, requestTokens: options.inputTokens + options.outputTokens };
  let fit = checkFit(model, specs, fitOptions);
  let { inputTokens, outputTokens } = options;
  if (inputTokens + outputTokens > fit.contextLength) {
    if (request.inputTokens !== undefined || request.outputTokens !== undefined || request.workload !== undefined || request.images || sized.audioSeconds !== null) {
      throw new Problem("INPUT", `A request of ${inputTokens + outputTokens} tokens does not fit in a context of ${fit.contextLength}.`, { next: "Choose a longer context, or a shorter prompt and reply.", field: "Context" });
    }
    // The default request, made smaller.
    inputTokens = Math.floor(fit.contextLength / 2);
    outputTokens = embeds ? 0 : Math.floor(fit.contextLength / 4);
  }
  const tokens = inputTokens + outputTokens;

  // A text leaves memory in milliseconds, so memory limits how many are read together, not how many are answered in time.
  const holds = (candidate: Fit) =>
    candidate.fits && (requests === undefined || embeds || requestsOf(candidate, tokens) >= requests);
  const automatic = !model.gguf && (options.parallel ?? "auto") === "auto" && options.dpSize === undefined && options.tpSize === undefined;
  // Use more GPUs when the requirement needs them, so that every figure below refers to the same setup.
  if (requests !== undefined && automatic && !holds(fit)) {
    for (const tpSize of TP_SIZES.filter((n) => n > fit.tpSize)) {
      let candidate: Fit;
      try {
        candidate = checkFit(model, specs, { ...fitOptions, tpSize });
      } catch (error) {
        if (error instanceof Error && error.message.startsWith("Tensor-parallel")) continue;
        throw error;
      }
      if (holds(candidate)) {
        fit = candidate;
        notes.push(`Using ${tpSize} GPUs to hold ${requests} requests.`);
        break;
      }
    }
  }

  const guaranteed = fit.fits ? fit.guaranteedRequests : 0;
  const typical = fit.fits ? requestsOf(fit, tokens) : 0;

  // Every generation step reads the weights and each request's KV cache from GPU memory.
  const names = specs.gpus.filter((g) => fit.gpuIds.includes(g.index)).map((g) => g.name);
  const bandwidths = names.map((n) => gpuNamed(table, n)?.bandwidthGBs);
  let bytesPerSecond: number | null = null;
  if (!bandwidths.length || bandwidths.some((b) => b === undefined)) {
    notes.push("The memory speed of this GPU is not known, so only memory limits the figures.");
  } else {
    // Models side by side take turns, each for its share of the time.
    bytesPerSecond = Math.min(...(bandwidths as number[])) * 1e9 * fit.gpuShare;
  }
  if (isMixtureOfExperts(model)) notes.push("Speed counts every expert as read at each step, which puts it on the low side.");

  const weightsBytes = fit.weightsMiBPerGpu * MiB;
  const eachBytes = requestBytes(fit, tokens);
  // Copies share the requests; the busiest one sets the speed.
  const speedAt = (n: number) => bytesPerSecond! / (weightsBytes + Math.ceil(n / fit.dpSize) * eachBytes);
  const firstTokenTarget = options.maxFirstTokenSeconds ?? DEFAULT_TARGETS.maxFirstTokenSeconds;
  let power: Plan["workings"]["power"] = null;
  const weights = embeds ? activeWeights(model) : kind === "speech" ? null : writingWeights(model);
  const card = bytesPerSecond === null ? null : names.map((n) => gpuNamed(table, n)!).sort((a, b) => (a.teraflops ?? 0) - (b.teraflops ?? 0))[0]!;
  if (card && kind !== "speech" && !embeds && (weights === null || !card.teraflops)) {
    notes.push(`${weights === null ? "How much work this model does for each token" : "The processing power of this GPU"} is not known, so processing power is left out and the hardware limit may be too high.`);
  } else if (card && weights !== null) {
    if (!card.teraflops) notes.push("The processing power of this GPU was estimated from its memory speed.");
    power = {
      teraflops: (card.teraflops ?? card.bandwidthGBs * LEAST_POWER) * fit.gpuIds.length * fit.gpuShare,
      weights,
      // Every token of a request, read or written, must be worked on while the request runs.
      seconds: embeds ? firstTokenTarget : Math.max(firstTokenTarget, outputTokens / target),
      limit: 0,
      source: card.teraflopsSource ?? "Estimated from the memory speed.",
    };
  }
  // Each token takes one multiplication and one addition per weight.
  if (power) power.limit = Math.floor(((power.teraflops * 1e12) / (2 * power.weights * tokens)) * power.seconds);
  const speedSlots =
    bytesPerSecond !== null && !embeds
      ? fit.dpSize * Math.max(0, Math.floor((bytesPerSecond / target - weightsBytes) / eachBytes))
      : null;

  const { requestsPerMinutePerUser: rate } = options;
  let { measured } = options;
  // True when a benchmark of this setup showed that no load meets the targets.
  let noLoadPasses = false;
  let used: Plan["benchmark"] = null;
  // Benchmarks are of text requests to a model that has the GPU to itself.
  if (fit.gpuShare === 1 && fit.memoryMiB === null && !embeds && kind !== "speech" && !sized.images?.count) {
    const setup = {
      model: model.id,
      revision: model.revision,
      engine: fit.engine,
      image: options.engineImage ?? defaultImage(fit.engine),
      kvCacheDtype: fit.kvCacheDtype,
      quantization: madeOf(model, fit),
      contextLength: fit.contextLength,
      gpuNames: names,
      tpSize: fit.tpSize,
      dpSize: fit.dpSize,
      inputTokens,
      outputTokens,
    };
    let { benchmark } = options;
    const differs = benchmark ? benchmarkMismatches(benchmark, setup) : [];
    if (differs.length) {
      notes.push(`Benchmark ignored: it differs in ${differs.join(", ")}.`);
      benchmark = undefined;
    }
    // A speed the user measured is about their own machine, so it wins over a stored result.
    benchmark ??= measured ? undefined : options.stored?.find((b) => benchmarkMismatches(b, setup).length === 0);
    if (benchmark) {
      const targets = { minTokensPerSecond: target, maxFirstTokenSeconds: firstTokenTarget };
      const step = benchmarkCapacity(benchmark.steps, targets);
      const higherFailed = !step || !capacityIsLowerBound(benchmark.steps, step, targets);
      used = { origin: benchmark.origin ?? "yours", requests: step?.concurrency ?? 0, minTokensPerSecond: target, higherFailed };
      if (step && !higherFailed) {
        notes.push(`No load above ${step.concurrency} was seen to fail, so capacity and users may be higher than shown.`);
      }
      noLoadPasses = step === null;
      measured = step
        ? { requests: step.concurrency, tokensPerSecond: step.tokensPerSecondMean, firstTokenSeconds: step.firstTokenP99Seconds }
        : undefined;
      notes.push(
        step
          ? `Benchmark: ${step.concurrency} requests met the targets.`
          : "Benchmark: no tested load met the targets.",
      );
    }
  }
  if (activeNeeded !== null && measured) {
    requests = slotsNeeded(measured.firstTokenSeconds ?? firstTokenTarget, measured.tokensPerSecond);
  }
  // Only a speed the user asked for makes a hand-entered measurement too slow.
  const measuredTooSlow = measured !== undefined && options.minTokensPerSecond !== undefined && measured.tokensPerSecond < target;
  const powerSlots = power?.limit ?? Infinity;
  const inMemoryAndSpeed = Math.min(typical, speedSlots ?? typical);
  const limitedBy = power && (embeds || powerSlots < inMemoryAndSpeed) ? "processing" : speedSlots !== null && speedSlots < typical ? "speed" : "memory";
  let theoretical = !fit.fits ? 0 : embeds && power ? powerSlots : Math.min(inMemoryAndSpeed, powerSlots);
  if (noLoadPasses) theoretical = 0;
  else if (measuredTooSlow) theoretical = Math.min(theoretical, measured!.requests - 1);
  else if (measured) theoretical = Math.max(theoretical, Math.min(measured.requests, typical));
  const share = presets.benchmarkedShare?.[fit.engine];
  const scaled = embeds ? Math.floor(theoretical * presets.promptShare[isEncoder(model) ? "encoder" : fit.engine === "vllm" ? "vllm" : "sglang"]) : share
    // Each limit is scaled by how much of it the benchmark reached, and the lower result counts.
    ? Math.min(Math.floor((inMemoryAndSpeed * share.measured) / share.theoretical), power ? Math.floor((powerSlots * share.measured) / share.processing) : Infinity)
    : theoretical;
  const expected =
    measured && !measuredTooSlow ? Math.min(measured.requests, theoretical) : Math.min(theoretical, Math.max(1, scaled));
  const running = requests ?? expected;
  if (measuredTooSlow && measured) {
    notes.push(`Measured ${measured.tokensPerSecond} tokens/s at ${measured.requests} requests, below the target of ${target}.`);
  }

  let activeUsers: Value | null = null;
  let userWorkings: Plan["workings"]["users"] = null;
  const speed = measured?.tokensPerSecond ?? target;
  if (running > 0 && !measuredTooSlow && !noLoadPasses) {
    // Time one request occupies a slot: wait for the first token, then the reply.
    const seconds = (measured?.firstTokenSeconds ?? firstTokenTarget) + outputTokens / speed;
    if (seconds * rate > 60) {
      notes.push(
        `A request takes ${Math.round(seconds)} s, so one user cannot make ${rate} requests a minute; ` +
          "each user is counted as always busy.",
      );
    }
    const slots = measured ? Math.min(running, measured.requests) : running;
    if (fit.dpSize > 1) notes.push("Active users treat the copies as one queue; uneven balancing between them lowers the figure.");
    userWorkings = { slots, requestsPerMinute: rate, secondsPerRequest: seconds, maxWait };
    activeUsers = { value: maxActiveUsers(slots, rate, seconds, maxWait), basis: measured ? "assumed" : "estimated" };
  }

  let requirement: Plan["requirement"] = null;
  if (requests !== undefined) {
    const inMemory = holds(fit);
    requirement = {
      requests,
      activeUsers: activeNeeded,
      tokensPerRequest: tokens,
      kvMiB: {
        value: Math.ceil((requests * (fit.local ? requestBytes(fit, tokens) : tokens * fit.kvBytesPerTokenPerGpu) * fit.tpSize) / MiB),
        basis: "assumed",
      },
      met: requests > theoretical ? false : requests > expected ? null : true,
      tpSize: inMemory ? fit.tpSize : null,
    };
    if (inMemory && requests > guaranteed && !embeds) {
      notes.push(
        `${requests} requests fit only at about ${tokens} tokens each; ` +
          `at the full context of ${fit.contextLength}, ${guaranteed} fit.`,
      );
    }
  }

  const speedRequests = Math.max(1, running);
  const calculated = (value: number): Value => ({ value, basis: "calculated" });
  return {
    status: fit.fits ? "fits" : "does-not-fit",
    fit,
    // The engine limit that serves the figures below.
    settings:
      fit.fits && requirement?.met !== false && running > 0
        // The engine limit is per copy.
        ? { maxRunningRequests: Math.min(Math.ceil(running / fit.dpSize), embeds ? Math.max(1, Math.min(MOST_EMBEDDING, Math.floor(typical / fit.dpSize))) : Infinity) + spareSlots(fit.engine) }
        : {},
    values: {
      // Chosen by the user, or the default.
      contextTokens: { value: fit.contextLength, basis: "assumed" },
      gpus: calculated(fit.tpSize * fit.dpSize),
      weightsMiBPerGpu: calculated(fit.weightsMiBPerGpu),
      kvBytesPerToken: calculated(fit.kvBytesPerTokenPerGpu * fit.tpSize),
      kvCapacityTokens: calculated(fit.kvCapacityTokens),
      memFraction: calculated(fit.memFraction),
    },
    guaranteedRequests: calculated(guaranteed),
    typicalRequests: fit.fits ? { value: typical, basis: "assumed" } : null,
    speedCeiling:
      bytesPerSecond === null || !fit.fits || embeds
        ? null
        : { requests: speedRequests, tokensPerSecond: calculated(Math.floor(speedAt(speedRequests) * 10) / 10) },
    expectedRequests: { value: expected, basis: measured || noLoadPasses ? "measured" : "estimated" },
    theoreticalRequests: calculated(theoretical),
    limitedBy,
    speedBasis: measured || noLoadPasses ? "measured" : "estimated",
    gpuNames: names,
    speedOfOne: bytesPerSecond === null || embeds ? null : speedAt(1),
    targetSpeed: target,
    perSecond: embeds
      ? { theoretical: theoretical / firstTokenTarget, expected: expected / firstTokenTarget }
      : null,
    measuredSpeed: measured?.tokensPerSecond ?? null,
    benchmark: used,
    runningRequests: running,
    activeUsers,
    workings: {
      tokensPerRequest: tokens,
      inputTokens,
      outputTokens,
      ...sized,
      power,
      bandwidth:
        bytesPerSecond === null
          ? null
          : { bytesPerSecond, source: gpuNamed(table, names[0]!)!.source },
      users: userWorkings,
    },
    requirement,
    notes,
  };
}
