import { holdsOne } from "./windows.js";
import type { Plan, Presets } from "./plan.js";
import { ENGINE_NAMES, type Fit, type ModelKind } from "./types.js";
import { maxActiveUsers } from "./users.js";

/** What one setup serves. */
export interface Capacity {
  /** The hardware limit: the most that memory, memory speed and processing power allow. */
  theoreticalRequests: number;
  /** What to plan for. */
  expectedRequests: number;
  /** Active users for each. */
  theoreticalUsers: number;
  expectedUsers: number;
}

export function capacityOf(plan: Plan): Capacity {
  const [theoreticalRequests, expectedRequests] = [plan.theoreticalRequests.value, plan.expectedRequests.value];
  const { users } = plan.workings;
  const usersFor = (slots: number) =>
    users === null || slots === 0 ? 0 : maxActiveUsers(slots, users.requestsPerMinute, users.secondsPerRequest, users.maxWait);
  return { theoreticalRequests, expectedRequests, theoreticalUsers: usersFor(theoreticalRequests), expectedUsers: usersFor(expectedRequests) };
}

/** "yes": within what to expect. "tight": above that, but not above the theoretical limit. "no": above it, or does not fit. */
export type Verdict = "yes" | "tight" | "no";

export interface Answer {
  verdict: Verdict;
  /** True when a benchmark of exactly this setup is behind it, false for an estimate. */
  measured: boolean;
  /** The answer in one sentence, without the word for it. */
  title: string;
  /** The word for it and the title. */
  headline: string;
  /** The reason, with the figures behind it. */
  because: string;
}

/** Regular requests, and those that each fill the context, in one sentence; empty for kinds without a reply. */
export function countsText({ fit, workings, expectedRequests, guaranteedRequests }: Plan): string {
  if (!fit.fits || (fit.kind !== "text" && fit.kind !== "image")) return "";
  const size = fit.contextLength % 1024 ? fit.contextLength.toLocaleString("en") : `${fit.contextLength / 1024}K`;
  if (fit.engine === "llamacpp") return `About ${expectedRequests.value} at once. Each has the whole ${size} to itself.`;
  const regular = `About ${expectedRequests.value} regular requests at once (about ${workings.tokensPerRequest.toLocaleString("en")} tokens each)`;
  return guaranteedRequests.value < expectedRequests.value ? `${regular}, or ${guaranteedRequests.value} that each fill ${size}.` : `${regular}. Memory holds them also when each fills ${size}.`;
}

/** What sets the hardware limit, in words. */
export const LIMIT_WORDS: Record<Plan["limitedBy"], string> = { memory: "GPU memory", speed: "memory speed", processing: "processing power" };

/** What one request is, by kind of model. */
export const REQUEST_WORDS: Record<ModelKind, string> = { text: "requests", image: "requests", embedding: "texts", speech: "recordings" };

/** Whether memory is the reason, or one of them, that a model cannot run. */
export const lacksMemory = (fit: Fit): boolean => !holdsOne(fit, fit.contextLength);

/** GPUs in words: "one L40S", "2 × L40S". */
export function gpuText(names: string[]): string {
  const short = (names[0] ?? "GPU").replace(/^NVIDIA /, "").replace(/ (Generation|Blackwell)$/, "");
  if (names.length < 2) return names.length ? `one ${short}` : "this GPU";
  return names.every((name) => name === names[0]) ? `${names.length} × ${short}` : `these ${names.length} GPUs`;
}
const capital = (text: string) => text[0]!.toUpperCase() + text.slice(1);
const speedText = (speed: number) => (speed < 10 ? speed.toFixed(1) : String(Math.floor(speed)));

const BLOCKED: Record<NonNullable<Fit["blocked"]>, (gpus: string, plan: Plan) => string> = {
  engine: (_, { fit }) => `${ENGINE_NAMES[fit.engine]} cannot run this model.`,
  gpu: () => "No NVIDIA GPU was found on this machine.",
  disk: () => "There is not enough disk space for this model.",
  busy: () => "Too little GPU memory is free for this model.",
  memory: (gpus, { fit }) => (fit.weightsMiBPerGpu >= fit.inputs.totalMiB * 0.9 ? `This model is too big for ${gpus}.` : `This model leaves too little room for requests on ${gpus}.`),
};

/** The short answer to a plan, the same in every application. */
export function answer(plan: Plan): Answer {
  const { fit, requirement, benchmark } = plan;
  const gpus = gpuText(plan.gpuNames);
  const things = REQUEST_WORDS[fit.kind];
  const measured = plan.speedBasis === "measured";
  const say = (verdict: Verdict, title: string, because: string): Answer => ({ verdict, measured: measured && fit.fits, title, headline: `${{ yes: "Yes", tight: "Tight", no: "No" }[verdict]}. ${title}`, because });
  // The step that comes before the first start.
  const first = fit.quantized?.copyMiB ? " An 8-bit copy of this model is made first, once." : "";
  if (!fit.fits) return say("no", BLOCKED[fit.blocked ?? "engine"](gpus, plan), fit.errors.join(" "));

  const [expected, most] = [plan.expectedRequests.value, plan.theoreticalRequests.value];
  const texts = plan.perSecond !== null;
  if (most === 0) {
    const why = measured ? `No load in ${benchmark ? WHOSE[benchmark.origin] : "your measurement"} reached the speed you need.`
      : texts || plan.speedOfOne === null || plan.speedOfOne >= plan.targetSpeed ? "Even one request alone would take longer than you allow."
      : `One request alone reaches about ${speedText(plan.speedOfOne)} tokens a second, and you need at least ${plan.targetSpeed}.`;
    return say("no", `This model is too slow on ${gpus}.`, why);
  }
  const source = !measured ? "This is an estimate." : benchmark ? `Measured in ${WHOSE[benchmark.origin]}.` : "From the speed you measured.";
  const about = `about ${expected}${benchmark && !benchmark.higherFailed ? " or more" : ""}`;
  const rate = plan.perSecond ? ` That is about ${Math.round(plan.perSecond.expected)} texts a second.` : "";
  const figures = `Plan for ${about} at once; the hardware limit is ${most}, set by ${LIMIT_WORDS[plan.limitedBy]}.${rate} ${source}`;
  const engine = ENGINE_NAMES[fit.engine];

  if (!requirement) return say("yes", `${capital(gpus)} can serve ${about} ${things} at once with ${engine}.`, `The hardware limit is ${most}, set by ${LIMIT_WORDS[plan.limitedBy]}.${rate} ${source}${first}`);
  const { requests, activeUsers, met } = requirement;
  const need = activeUsers === null ? `${requests} ${things} at once` : `${activeUsers} active users (${requests} ${things} at once)`;
  if (met) return say("yes", `${capital(gpus)} can handle ${need} with ${engine}.`, figures + first);
  return met === null
    ? say("tight", `${need} may be slow on ${gpus}.`, `Plan for ${about} at once. Replies can become slower than you want above that. The hardware limit is ${most}, set by ${LIMIT_WORDS[plan.limitedBy]}, and servers do not reach it in practice. ${source}${first}`)
    : say("no", `${need} ${requests === 1 ? "is" : "are"} too many for ${gpus}.`, `The hardware limit is ${most}, set by ${LIMIT_WORDS[plan.limitedBy]}. Plan for ${about} at once. ${source}`);
}

const WHOSE = { yours: "your benchmark", stored: "our benchmark", community: "a benchmark that a user provided" };
