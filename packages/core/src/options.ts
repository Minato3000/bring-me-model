import { planCapacity, type GpuTable, type Plan, type PlanOptions, type Presets } from "./plan.js";
import { PRESET_COUNTS, presetSpecs } from "./presets.js";
import type { Engine, MachineSpecs, ModelInfo, Parallel } from "./types.js";
import { answer, capacityOf, type Answer, type Capacity, type Verdict } from "./verdict.js";

/** Plan options with the engine and parallel mode left open unless given. */
export interface RankOptions extends PlanOptions {
  /** Prefer what serves the most on all the GPUs, rather than the fewest GPUs that meet the need. */
  useAllGpus?: boolean;
}

/** One way to run a model on a machine. */
export interface Setting {
  engine: Engine;
  parallel: Parallel;
  plan: Plan;
  capacity: Capacity;
  answer: Answer;
}

/**
 * How much more a copy split over GPUs must promise before it is preferred to whole copies. The
 * traffic between GPUs is not in the estimate and has not been measured; the figure is a judgement.
 */
const SPLIT_HANDICAP = 1.5;

const ORDER: Verdict[] = ["yes", "tight", "no"];

/**
 * Every engine and parallel mode that this machine allows, best first: whether it meets the
 * need, then the fewest GPUs that do, then the most requests at once, with split copies held back.
 */
export function rankSettings(
  model: ModelInfo,
  specs: MachineSpecs,
  table: GpuTable,
  presets: Presets,
  options: RankOptions = {},
): Setting[] {
  const { engine, parallel, useAllGpus, ...rest } = options;
  const engines: Engine[] = engine ? [engine] : model.gguf ? ["llamacpp"] : ["sglang", "vllm"];
  const modes: Parallel[] = parallel
    ? [parallel]
    : !model.gguf && specs.gpus.length > 1 && rest.tpSize === undefined && rest.dpSize === undefined
      ? ["auto", "tensor", "data", "both"]
      : ["auto"];

  const settings: Setting[] = [];
  let failure: unknown;
  for (const e of engines) {
    for (const mode of modes) {
      try {
        const plan = planCapacity(model, specs, table, presets, { ...rest, engine: e, parallel: mode });
        const { tpSize, dpSize } = plan.fit;
        if (settings.some((s) => s.engine === e && s.plan.fit.tpSize === tpSize && s.plan.fit.dpSize === dpSize)) continue;
        settings.push({ engine: e, parallel: mode, plan, capacity: capacityOf(plan), answer: answer(plan) });
      } catch (error) {
        // A mode this machine or model cannot use; reported only if none is left.
        failure ??= error;
      }
    }
  }
  if (!settings.length) throw failure;

  const gpus = (s: Setting) => (!useAllGpus && s.plan.requirement && s.answer.verdict !== "no" ? s.plan.fit.gpuIds.length : 0);
  const promise = (s: Setting, requests: number) =>
    requests / (s.plan.fit.tpSize > 1 ? SPLIT_HANDICAP : 1);
  return settings.sort(
    (a, b) =>
      ORDER.indexOf(a.answer.verdict) - ORDER.indexOf(b.answer.verdict) ||
      gpus(a) - gpus(b) ||
      promise(b, b.capacity.expectedRequests) - promise(a, a.capacity.expectedRequests) ||
      promise(b, b.capacity.theoreticalRequests) - promise(a, a.capacity.theoreticalRequests),
  );
}

export interface HardwareOption {
  gpu: string;
  gpusPerServer: number;
  /** Identical servers needed; null when no need was given. */
  servers: { atLeast: number; expected: number } | null;
  /** What one server does. */
  setting: Setting;
}

export interface HardwareResult {
  options: HardwareOption[];
  /** GPUs that cannot run the model, and why. */
  rejected: { gpu: string; reason: string }[];
}

export interface HardwareOptions extends RankOptions {
  /** Names to consider; all listed GPUs when omitted. */
  gpus?: string[];
  /** GPUs in each server; the best of 1, 2, 4 and 8 when omitted. */
  count?: number;
}

/**
 * What each GPU would do for a model. With requests or users: how many GPUs and servers they take,
 * fewest GPUs first, then the smaller GPU. Without: what one server serves, most first. Several servers are assumed to
 * share the load evenly, each keeping its own waiting requests within the limit.
 */
export function compareHardware(model: ModelInfo, table: GpuTable, presets: Presets, options: HardwareOptions = {}): HardwareResult {
  const { gpus = table.gpus.map((g) => g.name), count, requests, users, activeShare = 1, ...rest } = options;
  if (requests !== undefined && users !== undefined) throw new Error("Give requests at once or users, not both.");
  if (!(activeShare > 0 && activeShare <= 1)) throw new Error("The active share must be above 0 and at most 100%.");
  const need = users === undefined ? requests : Math.ceil(users * activeShare);
  if (need !== undefined && !(need > 0)) throw new Error("The need must be greater than zero.");
  const serversFor = (each: number) => Math.ceil(need! / each);

  const memory = (o: HardwareOption) => table.gpus.find((g) => g.name === o.gpu)!.memoryGB;
  const result: HardwareResult = { options: [], rejected: [] };
  for (const name of gpus) {
    let best: HardwareOption | null = null;
    let reason = "";
    for (const n of count === undefined ? PRESET_COUNTS : [count]) {
      const specs = presetSpecs(table, name, n);
      let setting: Setting;
      try {
        setting = rankSettings(model, specs, table, presets, rest)[0]!;
      } catch (error) {
        // An error that does not depend on the GPU would repeat for all of them.
        if (n === 1 || count !== undefined) reason = error instanceof Error ? error.message : String(error);
        continue;
      }
      const { capacity } = setting;
      const [most, expected] =
        users === undefined ? [capacity.theoreticalRequests, capacity.expectedRequests] : [capacity.theoreticalUsers, capacity.expectedUsers];
      if (!setting.plan.fit.fits || !most || !expected) {
        reason = `${setting.answer.title} ${setting.answer.because}`;
        continue;
      }
      const option: HardwareOption = {
        gpu: specs.gpus[0]!.name,
        gpusPerServer: n,
        servers: need === undefined ? null : { atLeast: serversFor(most), expected: serversFor(expected) },
        setting,
      };
      if (!best || (need !== undefined && total(option) < total(best))) best = option;
      // With equal totals the larger server wins: fewer machines to run.
      else if (need !== undefined && total(option) === total(best)) best = option;
    }
    if (best) result.options.push(best);
    else result.rejected.push({ gpu: name, reason });
  }
  result.options.sort((a, b) =>
    need === undefined
      ? b.setting.capacity.expectedRequests - a.setting.capacity.expectedRequests ||
        b.setting.capacity.theoreticalRequests - a.setting.capacity.theoreticalRequests
      : total(a) - total(b) || memory(a) - memory(b),
  );
  return result;
}

/** GPUs in all, by the expected figures. */
const total = (o: HardwareOption): number => o.servers!.expected * o.gpusPerServer;
