import { parseDocument, type YAMLMap } from "yaml";
import { CUDA_MIB } from "./fit.js";
import { deploymentFiles, readRecord, RECORD_FILE, recordText, type Deployable, type DeploymentRecord, type GenerateOptions, instructions } from "./generate.js";
import { planCapacity, type GpuTable, type Plan, type PlanOptions, type Presets } from "./plan.js";
import type { Gpu, MachineSpecs, ModelInfo } from "./types.js";
import { answer, lacksMemory, type Answer, type Verdict } from "./verdict.js";

/** A model that is to run beside others, with its own need. */
export interface Neighbour {
  model: ModelInfo;
  options?: PlanOptions;
}

export interface Placed {
  model: ModelInfo;
  plan: Plan;
  answer: Answer;
  /** The GPU it runs on. */
  gpu: number;
  /** Its part of that GPU's memory and time. */
  share: number;
}

export interface Together {
  /** The worst of the models' answers. */
  verdict: Verdict;
  /** One for each model, in the order given; empty when they do not all fit. */
  placed: Placed[];
  /** Why they do not fit; empty when they do. */
  because: string;
}

const STEPS = 20;
const VERDICTS: Verdict[] = ["yes", "tight", "no"];

/**
 * Divides the GPUs among several models. Each model stays on one GPU, gets the smallest share that
 * meets its need, and then what is left in proportion. Shares count for memory and for speed, as if
 * every model were busy at once.
 */
export function planTogether(neighbours: Neighbour[], specs: MachineSpecs, table: GpuTable, presets: Presets): Together {
  if (neighbours.length < 2) throw new Error("Name at least two models.");
  if (neighbours.some(({ model }) => model.gguf)) throw new Error("GGUF models cannot be planned beside others yet.");
  if (!specs.gpus.length) throw new Error("The report of this machine lists no NVIDIA GPU.");
  // A nearly full GPU must not stop the others from being used, so the fullest are left out step by step.
  let best: Together | null = null;
  for (const room of [...new Set(specs.gpus.map((g) => g.memoryFreeMiB))].sort((a, b) => a - b)) {
    const found = placeOn(neighbours, { ...specs, gpus: specs.gpus.filter((g) => g.memoryFreeMiB >= room) }, table, presets);
    const better = !best || VERDICTS.indexOf(found.verdict) < VERDICTS.indexOf(best.verdict) || (!best.placed.length && found.placed.length > 0);
    // With no answer at all, the GPUs with the most room give the most useful reason.
    if (better || (!best!.placed.length && !found.placed.length)) best = found;
    if (best!.verdict === "yes") break;
  }
  return best!;
}

function placeOn(neighbours: Neighbour[], specs: MachineSpecs, table: GpuTable, presets: Presets): Together {
  // Planned for the GPU with the least room, so that any of these will do.
  const least = [...specs.gpus].sort((a, b) => a.memoryFreeMiB - b.memoryFreeMiB)[0]!;
  const planOn = ({ model, options }: Neighbour, gpu: Gpu, share: number) =>
    planCapacity(model, { ...specs, gpus: [gpu] }, table, presets, {
      ...options, parallel: "auto", tpSize: 1, dpSize: 1, ...(share < 1 ? { gpuShare: share } : {}),
    });

  // For each model, the smallest share for each answer. A share too small to hold it at all has none.
  const smallest = neighbours.map((one) => {
    const found: Partial<Record<Verdict, number>> = {};
    for (let step = 1; step <= STEPS; step++) {
      const plan = planOn(one, least, step / STEPS);
      if (!plan.fit.fits || plan.theoreticalRequests.value === 0) continue;
      const { verdict } = answer(plan);
      for (const v of VERDICTS.slice(VERDICTS.indexOf(verdict))) found[v] ??= step;
      if (verdict === "yes") break;
    }
    return found;
  });
  const alone = smallest.findIndex((s) => s.no === undefined);
  if (alone >= 0) {
    const { id } = neighbours[alone]!.model;
    const whole = planOn(neighbours[alone]!, least, 1);
    return { verdict: "no", placed: [], because: lacksMemory(whole.fit) ? `${id} does not fit on one GPU, so it cannot share one. Plan it on its own.` : `${id} cannot run. ${whole.fit.errors.join(" ")}` };
  }

  for (const goal of VERDICTS) {
    const wanted = smallest.map((s) => s[goal]);
    if (wanted.some((w) => w === undefined)) continue;
    const on = pack(wanted as number[], specs.gpus.length);
    if (!on) continue;
    const total = specs.gpus.map((_, g) => on.reduce((sum, at, i) => (at === g ? sum + wanted[i]! : sum), 0));
    const placed = neighbours.map((one, i): Placed => {
      const gpu = specs.gpus[on[i]!]!;
      const share = Math.floor((wanted[i]! / total[on[i]!]!) * 100) / 100;
      const plan = planOn(one, gpu, share);
      return { model: one.model, plan, answer: answer(plan), gpu: gpu.index, share };
    });
    startInOrder(placed, specs);
    const worst = Math.max(...placed.map((p) => VERDICTS.indexOf(p.answer.verdict)));
    return { verdict: VERDICTS[worst]!, placed, because: "" };
  }
  const need = smallest.reduce((sum, s) => sum + s.no!, 0) / STEPS;
  return {
    verdict: "no", placed: [],
    because: `These models need about ${Math.ceil(need * 100)}% of one GPU just to load; there ${specs.gpus.length === 1 ? "is one GPU" : `are ${specs.gpus.length} GPUs`}. Add a GPU, or use quantized versions or shorter contexts.`,
  };
}

/** Puts the largest first, each on the GPU with the most room. Null when one finds no room. */
function pack(sizes: number[], gpus: number): number[] | null {
  const room = Array<number>(gpus).fill(STEPS);
  const on = sizes.map(() => -1);
  for (const i of sizes.map((_, n) => n).sort((a, b) => sizes[b]! - sizes[a]!)) {
    const most = room.indexOf(Math.max(...room));
    if (room[most]! < sizes[i]!) return null;
    room[most]! -= sizes[i]!;
    on[i] = most;
  }
  return on;
}

/** SGLang takes a fraction of what is free when it starts, which depends on the models started before it. */
function startInOrder(placed: Placed[], specs: MachineSpecs): void {
  for (const { index, memoryFreeMiB } of specs.gpus) {
    let held = 0;
    for (const { plan: { fit }, share } of placed.filter((p) => p.gpu === index)) {
      const { freeMiB, totalMiB } = fit.inputs;
      const own = (fit.engine === "vllm" ? totalMiB : freeMiB) * fit.memFraction;
      if (fit.engine === "sglang" && share < 1) {
        fit.startFraction = Math.min(0.98, Math.ceil((own / (memoryFreeMiB - held - CUDA_MIB)) * 1000) / 1000);
      }
      held += own + CUDA_MIB;
    }
  }
}

export interface FilesFor {
  /** The baseline for this model's engine. */
  baseline: string;
  options?: GenerateOptions;
}

/** One folder that runs all the models: a service, a port and an API key for each. */
export function filesTogether(together: Together, specs: MachineSpecs, each: FilesFor[], environment = "prod"): Deployable {
  const { placed } = together;
  if (!placed.length || together.verdict === "no") throw new Error("No files can be made. The models do not fit together, or cannot serve the load asked for.");
  const project = environment === "prod" ? "together" : `together-${environment}`;
  const names = new Set<string>();
  const parts = placed.map((p, i) => {
    const { baseline, options = {} } = each[i]!;
    const made = deploymentFiles(baseline, p.model, p.plan, { ...specs, gpus: specs.gpus.filter((g) => g.index === p.gpu) }, { ...options, environment });
    const number = i + 1;
    const doc = parseDocument(made.files["compose.yaml"]!.replace("${API_KEY:", `\${API_KEY_${number}:`));
    let service = made.servedName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "model";
    if (names.has(service)) service += `-${number}`;
    names.add(service);
    const env = made.files[".env"]!.replace(/^API_KEY=/, `API_KEY_${number}=`);
    const record: DeploymentRecord = { ...readRecord(made.files[RECORD_FILE]!), project, service };
    return { made, body: doc.getIn(["services", "inference"]) as YAMLMap, service, env, record, placed: p, number };
  });

  const doc = parseDocument(`name: ${project}\nservices:\n`);
  // A block, not a one-line map.
  doc.set("services", doc.createNode({}, { flow: false }));
  parts.forEach(({ body, service, placed: p }, i) => {
    const before = parts.slice(0, i).filter((other) => other.placed.gpu === p.gpu).at(-1);
    const next = parts.slice(i + 1).some((other) => other.placed.gpu === p.gpu);
    // Models on one GPU load one after another, so each finds the memory it was planned for.
    if (before) body.set("depends_on", doc.createNode({ [before.service]: { condition: "service_healthy" } }));
    if (next) {
      body.set("healthcheck", doc.createNode(
        { test: ["CMD", "curl", "-fs", "http://127.0.0.1:8000/health"], interval: "10s", timeout: "10s", retries: 6, start_period: "30m" }, { flow: true },
      ));
    }
    doc.setIn(["services", service], body);
  });
  const compose = doc.toString({ lineWidth: 0, flowCollectionPadding: false });
  const env = parts.map(({ env: line, service, placed: p }) => `# ${service}: ${Math.round(p.share * 100)}% of GPU ${p.gpu}\n${line}`).join("\n");

  // The same steps, with each model's own commands where they differ.
  const forEach = (commands: string[], { number, service }: (typeof parts)[number]) =>
    commands.map((c) => c.replace("s/^API_KEY=", `s/^API_KEY_${number}=`).replace("--tail 50 inference", `--tail 50 ${service}`));
  const steps = parts[0]!.made.steps.map((step, s) => ({
    ...step,
    commands: [...new Set(parts.flatMap((part) => forEach(part.made.steps[s]!.commands, part)))],
  }));
  const briefs: Record<string, string> = { Download: "Download the models", "Use it": "Try each" };
  for (const step of steps) step.brief &&= briefs[step.title] ?? step.brief;
  // A key is read again before each model's own request, so repeated lines must stay.
  for (const [s, step] of steps.entries()) {
    if (step.title === "Check" || step.title === "Use it") step.commands = parts.flatMap((part) => forEach(part.made.steps[s]!.commands, part));
  }
  const all = (list: (p: (typeof parts)[number]) => string[]) => [...new Set(parts.flatMap((p) => list(p).map((text) => `${p.service}: ${text}`)))];
  return {
    servedName: "together",
    steps,
    actions: all((p) => p.made.actions),
    warnings: ["Shares are planned as if every model were busy at once. Nothing stops one model from slowing another.", ...all((p) => p.made.warnings)],
    files: {
      "compose.yaml": compose,
      ".env": env,
      "commands.txt": instructions(steps, parts.map((p) => `${p.placed.model.id} on GPU ${p.placed.gpu}, port ${each[p.number - 1]!.options?.port ?? 11502}`).join("; ")),
      [RECORD_FILE]: recordText(parts.map((p) => p.record)),
    },
  };
}
