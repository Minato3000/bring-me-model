import { checkFit, CUDA_MIB, requestsOf } from "./fit.js";
import { planCapacity, type GpuTable, type Plan, type PlanOptions, type Presets } from "./plan.js";
import { cacheBytes } from "./windows.js";
import type { Fit, FitOptions, MachineSpecs, ModelInfo } from "./types.js";

/** Whole GB on each GPU; null when no amount is enough. */
export interface MemoryNeeds {
  /** To load at all, for one request that fills the context. */
  smallestGB: number | null;
  /** To hold the requests together. */
  suggestedGB: number | null;
}

/** The amounts to offer on empty GPUs, found with the same check that decides whether a model fits. */
export function memoryNeeds(model: ModelInfo, specs: MachineSpecs, options: FitOptions, load: { requests: number; tokens: number }): MemoryNeeds {
  const empty = { ...specs, diskFreeMiB: null, gpus: specs.gpus.map((g) => ({ ...g, memoryFreeMiB: g.memoryTotalMiB })) };
  const most = Math.floor(Math.min(...empty.gpus.map((g) => g.memoryTotalMiB)) / 1024);
  const at = (value: number) => checkFit(model, empty, { requestTokens: load.tokens, ...options, memory: { value, unit: "GB" } });
  const least = (enough: (fit: Fit) => boolean): number | null => {
    if (!(most >= 1) || !enough(at(most))) return null;
    let [low, high] = [1, most];
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (enough(at(middle))) high = middle;
      else low = middle + 1;
    }
    return low;
  };
  const holds = (fit: Fit) => fit.fits && requestsOf(fit, load.tokens) >= load.requests;
  // Enough to load without an 8-bit copy, where the GPU has that much.
  return { smallestGB: least((fit) => fit.fits), suggestedGB: least((fit) => holds(fit) && !fit.quantized?.copyMiB) ?? least(holds) };
}

/** GPU memory for one model on one type of GPU, in whole GiB on each. */
export interface MemoryGuide {
  /** To load, with one request that fills the context. */
  load: number;
  /** To hold the requests asked for; null when no number was given or no amount is enough. */
  need: number | null;
  /** More than this serves no more requests, because the GPU's speed is then the limit. Null when even one request is too slow. */
  most: number | null;
  /** The GPU is too slow for the requests asked for, however much memory it has. */
  tooSlow: boolean;
  gpus: number;
}

const LARGEST_GB = 4096;

/** What a model needs and can use of GPUs as fast as those in the plan, if they had any amount of memory. */
export function memoryGuide(model: ModelInfo, plan: Plan, specs: MachineSpecs, table: GpuTable, presets: Presets, options: PlanOptions = {}): MemoryGuide | null {
  const { fit, requirement, workings } = plan;
  const used = specs.gpus.find((g) => fit.gpuIds.includes(g.index)) ?? specs.gpus[0];
  if (!used || fit.blocked === "engine") return null;
  const gpus = fit.tpSize * fit.dpSize;
  // A result measured on the real card says nothing about one with other memory.
  const { benchmark: _, stored: __, measured: ___, memory: ____, parallel: _____, users: ______, activeShare: _______, ...rest } = options;
  const setup: PlanOptions = { ...rest, requests: requirement?.requests, engine: fit.engine, contextLength: fit.contextLength, tpSize: fit.tpSize, dpSize: fit.dpSize };
  const plans = new Map<number, Plan>();
  const at = (gb: number): Plan => {
    const memory = gb * 1024;
    const made = plans.get(gb) ?? planCapacity(model, {
      ...specs, diskFreeMiB: null, gpus: Array.from({ length: gpus }, (_, index) => ({ ...used, index, memoryTotalMiB: memory, memoryFreeMiB: memory })),
    }, table, presets, setup);
    plans.set(gb, made);
    return made;
  };
  const least = (enough: (p: Plan) => boolean): number | null => {
    if (!enough(at(LARGEST_GB))) return null;
    let [low, high] = [1, LARGEST_GB];
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (enough(at(middle))) high = middle;
      else low = middle + 1;
    }
    return low;
  };
  const load = least((p) => p.fit.fits);
  if (load === null) return null;
  const best = at(LARGEST_GB);
  const [limit, expected] = [best.theoreticalRequests.value, best.expectedRequests.value];
  const wanted = requirement?.requests;
  return {
    load, gpus,
    need: wanted === undefined ? null : least((p) => p.fit.fits && (requestsOf(p.fit, workings.tokensPerRequest) >= wanted || p.theoreticalRequests.value >= wanted)),
    most: limit === 0 || best.limitedBy === "memory" ? null : least((p) => p.fit.fits && p.theoreticalRequests.value >= limit && p.expectedRequests.value >= expected),
    tooSlow: limit === 0 || (wanted !== undefined && expected < wanted),
  };
}

/** What the memory of one GPU goes to. */
export function memoryParts(fit: Fit): { weightsMiB: number; requestsMiB: number; engineMiB: number } {
  const { weightsExactMiB: weightsMiB, freeMiB, kvShare } = fit.inputs;
  const requestsMiB = cacheBytes(fit) / kvShare / 1024 ** 2;
  return { weightsMiB, requestsMiB, engineMiB: Math.max(0, (fit.memoryMiB ?? freeMiB + CUDA_MIB) - weightsMiB - requestsMiB) };
}
