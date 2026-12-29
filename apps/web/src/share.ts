import { parseBenchmark, parseSpecs, PRESET_COUNTS, Problem } from "@bring-me-model/core";
import { CUSTOM_GPU, gpus, startForm, type Form } from "./logic.js";

/** A plan's inputs. Tokens and API keys are never part of it. */
export interface PlanInputs {
  modelId: string;
  report: string;
  form: Form;
}

const MARK = "#p=";
const MOST = 200_000;

export function encodePlan({ modelId, report, form }: PlanInputs): string {
  const changed = Object.fromEntries(Object.entries(form).filter(([key, value]) => value !== startForm[key as keyof Form]));
  const bytes = new TextEncoder().encode(JSON.stringify({ v: 2, model: modelId, report: report || undefined, form: changed }));
  return btoa(Array.from(bytes, (b) => String.fromCharCode(b)).join("")).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export const planLink = (inputs: PlanInputs, page: string): string => `${page.split("#")[0]}${MARK}${encodePlan(inputs)}`;

const CHOICES: Partial<Record<keyof Form, readonly string[]>> = {
  gpuModel: [CUSTOM_GPU, ...gpus.gpus.map((g) => g.name)],
  gpuCount: PRESET_COUNTS.map(String),
  parallel: ["auto", "tensor", "data", "both"],
  engine: ["sglang", "vllm", "best"],
  weights: ["", "16", "8", "4"],
  needBy: ["requests", "users"],
  keyMode: ["generate", "own", "none"],
};

/** Reads a link or its last part. Links come from other people, so only known fields with sound values are used. `own` is for what this browser kept itself. */
export function readPlan(text: string, own = false): PlanInputs {
  const code = text.trim().split(MARK).pop()!;
  try {
    if (code.length > MOST) throw new Error();
    const bytes = Uint8Array.from(atob(code.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));
    const data = JSON.parse(new TextDecoder().decode(bytes)) as { v: unknown; model: unknown; report?: unknown; form?: Record<string, unknown> };
    if ((data.v !== 1 && data.v !== 2) || typeof data.model !== "string" || data.model.length > 200) throw new Error();
    // Before version 2, vLLM was what a link left out.
    const form: Record<string, unknown> = { ...startForm, ...(data.v === 1 ? { engine: "vllm" } : {}) };
    for (const [key, usual] of Object.entries(startForm)) {
      const value = data.form?.[key];
      if (value === undefined || value === null) continue;
      if (key === "benchmark") {
        // Someone else's result: shown as provided by a user, not as this visitor's own.
        form.benchmark = { ...parseBenchmark(JSON.stringify(value)), ...(own ? {} : { origin: "community" as const }) };
        continue;
      }
      const allowed = CHOICES[key as keyof Form];
      if (typeof value !== typeof usual || (typeof value === "string" && value.length > 100) || (allowed && !allowed.includes(value as string))) throw new Error();
      form[key] = value;
    }
    const report = typeof data.report === "string" ? data.report : "";
    if (report) parseSpecs(report);
    return { modelId: data.model, report, form: form as unknown as Form };
  } catch {
    throw new Problem("INPUT", "That plan link is not complete.", { why: "Part of it is missing, or it was made by another version.", next: "Copy the whole link again, or ask for a new one." });
  }
}

export interface SavedPlan {
  name: string;
  code: string;
}
const KEPT = "plans";

export function savedPlans(): SavedPlan[] {
  try {
    const list = JSON.parse(localStorage.getItem(KEPT) ?? "[]") as SavedPlan[];
    return Array.isArray(list) ? list.filter((p) => typeof p?.name === "string" && typeof p?.code === "string") : [];
  } catch {
    return [];
  }
}

export function keepPlans(plans: SavedPlan[]): void {
  localStorage.setItem(KEPT, JSON.stringify(plans));
}
