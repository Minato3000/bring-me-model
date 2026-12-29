import { rankSettings, type RankOptions } from "./options.js";
import { gpuNamed, type GpuTable, type Plan, type Presets } from "./plan.js";
import { presetSpecs } from "./presets.js";
import { memoryNeeds } from "./memory.js";
import { weightBits } from "./search.js";
import { ENGINE_NAMES, type Engine, type MachineSpecs, type ModelInfo } from "./types.js";
import { withVersion } from "./gguf.js";
import { answer, capacityOf, gpuText } from "./verdict.js";

/** One change that turns the answer into a yes. */
export interface Fix {
  text: string;
  change:
    | { requests: number } | { users: number } | { engine: Engine } | { contextLength: number } | { weights: 8 | 4 } | { version: string }
    | { gpu: string; count: number } | { minTokensPerSecond: number }
    /** Another model; the only one that is not worked out. */
    | { model: true }
    /** Something outside the application. */
    | null;
}

const MOST = 3;
const size = (tokens: number) => (tokens % 1024 === 0 ? `${tokens / 1024}K` : String(tokens));

/** What would help when the answer is not a yes. Each change was planned, and only those that give a yes are named. */
export function fixes(model: ModelInfo, specs: MachineSpecs, table: GpuTable, presets: Presets, options: RankOptions, plan: Plan): Fix[] {
  const { verdict } = answer(plan);
  if (verdict === "yes") return [];
  const { fit } = plan;
  if (fit.blocked === "gpu") return [{ text: "Read the server again, on the machine that has the GPU", change: null }];
  if (fit.blocked === "disk") return [{ text: "Free some disk space, then read the server again", change: null }, { text: "Choose a smaller model", change: { model: true } }];

  if (fit.blocked === "memory" && options.memory) {
    const { smallestGB } = memoryNeeds(model, specs, { ...options, engine: fit.engine }, { requests: 1, tokens: fit.contextLength });
    if (smallestGB) return [{ text: `Give it at least ${smallestGB} GiB of each GPU`, change: null }];
  }

  const works = (change: RankOptions, m = model, s = specs) => {
    try {
      return rankSettings(m, s, table, presets, { ...options, ...change })[0]!.answer.verdict === "yes";
    } catch {
      return false;
    }
  };
  const found: Fix[] = [];
  const offer = (text: string, change: Fix["change"], yes: () => boolean) => { if (found.length < MOST && yes()) found.push({ text, change }); };
  const engineFix = () => {
    if (model.gguf) return;
    for (const engine of ["sglang", "vllm"] as const) {
      if (engine !== fit.engine) offer(`Use ${ENGINE_NAMES[engine]}`, { engine }, () => works({ engine, ...(engine === "sglang" ? { kvCacheDtype: "bfloat16" as const } : {}) }));
    }
  };
  if (fit.blocked === "engine") {
    engineFix();
    return [...found, { text: "Choose another model", change: { model: true } }];
  }
  if (fit.blocked === "busy") found.push({ text: "Free the GPU, then read the server again", change: null });

  const { expectedRequests, expectedUsers } = capacityOf(plan);
  if (options.users !== undefined) {
    const users = Math.floor(expectedUsers / (options.activeShare ?? 1));
    if (users > 0) offer(`Plan for ${users} users`, { users }, () => works({ users }));
  } else if (options.requests !== undefined && expectedRequests > 0) {
    offer(`Plan for ${expectedRequests} at once`, { requests: expectedRequests }, () => works({ requests: expectedRequests }));
  }
  engineFix();
  const typical = plan.workings.tokensPerRequest;
  const shorter = presets.contextTokens.filter((c) => c < fit.contextLength && c >= typical).sort((a, b) => b - a).find((contextLength) => works({ contextLength }));
  if (shorter) offer(`Limit each request to ${size(shorter)} tokens`, { contextLength: shorter }, () => true);

  if (model.gguf) {
    const smaller = model.gguf.versions.filter((v) => v.bytes < model.gguf!.bytes).reverse()
      .find((v) => { const other = withVersion(model, v); return other && works({}, other); });
    if (smaller) offer(`Use the smaller ${smaller.name} version`, { version: smaller.name }, () => true);
  } else if (!model.quantizeTo && !model.mistralFormat && weightBits(model.config) === 16) {
    const bits = ([8, 4] as const).find((quantizeTo) => works({}, { ...model, quantizeTo }));
    if (bits) offer(`${bits === 8 ? "Load" : "Plan"} it with ${bits}-bit weights`, { weights: bits }, () => true);
  }

  // Hardware can only be chosen for listed GPUs, which are then taken as empty.
  const own = gpuNamed(table, plan.gpuNames[0] ?? specs.gpus[0]?.name ?? "");
  const count = model.gguf ? 1 : specs.gpus.length;
  const free = { parallel: undefined, tpSize: undefined, dpSize: undefined, useAllGpus: true };
  const with_ = (name: string, n: number) => works(free, model, presetSpecs(table, name, n));
  if (own && !model.gguf) {
    const more = [2, 4, 8].find((n) => n > count && with_(own.name, n));
    if (more) offer(`Use ${gpuText(Array(more).fill(own.name))}`, { gpu: own.name, count: more }, () => true);
  }
  if ([1, 2, 4, 8].includes(count)) {
    const larger = table.gpus.filter((g) => g.name !== own?.name && (!own || g.memoryGB > own.memoryGB || g.bandwidthGBs > own.bandwidthGBs))
      .sort((a, b) => a.memoryGB - b.memoryGB || a.bandwidthGBs - b.bandwidthGBs).find((g) => with_(g.name, count));
    if (larger) offer(`Use ${gpuText(Array(count).fill(larger.name))}`, { gpu: larger.name, count }, () => true);
  }
  const slower = Math.floor(plan.speedOfOne ?? 0);
  if (plan.theoreticalRequests.value === 0 && fit.fits && slower >= 5) {
    offer(`Accept ${slower} tokens a second`, { minTokensPerSecond: slower }, () => works({ minTokensPerSecond: slower }));
  }
  return verdict === "no" ? [...found, { text: "Choose a smaller model", change: { model: true } }] : found;
}
