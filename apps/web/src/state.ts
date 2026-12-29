import { ModelError, newApiKey, type Problem } from "@bring-me-model/core";
import { useSyncExternalStore } from "react";
import { chooseModel, modelName, SAMPLE_MODEL, startForm, type Chosen, type Form, type Question } from "./logic.js";
import { keep } from "./log.js";
import { encodePlan, readPlan, type PlanInputs } from "./share.js";

/** What the left column shows, and the right one. The two swap in place; there are no pages. */
export type Left = "ask" | "options" | "size" | "server" | "find" | "share" | "scale" | "issue";
export type Right = "answer" | "settings" | "calc" | "figures" | "files" | "run" | "prove";

/** What is known about the model named in the box. */
export type Reading =
  | { state: "none" | "checking" }
  | { state: "ok"; chosen: Chosen }
  /** `weightBytes` is known for a model too new for the engines. */
  | { state: "failed"; problem: Problem; weightBytes?: number }
  /** Needs a key. `why` is said after a key was refused; `busy` while one is being tried, so that the form stays in place. */
  | { state: "locked"; problem: Problem; why: string; busy: boolean };

/** Everything the page remembers. What it shows is worked out from this. */
export interface State {
  question: Question;
  left: Left;
  right: Right;
  mode: "dark" | "light";
  modelId: string;
  form: Form;
  report: string;
  reading: Reading;
  /** The popup for the key is open, or will be once the model turns out to be locked. */
  asking: boolean;
  /** Why a plan link could not be opened. */
  linkError: string;
  /** The three keys are held in memory only: never stored, put in a link or saved with a plan. */
  token: string;
  ownKey: string;
  newKey: string;
}

const KEPT = "now";
const QUESTIONS: Question[] = ["run", "compare"];
const LEFTS: Left[] = ["ask", "options", "size", "server", "find", "share", "scale", "issue"];
const RIGHTS: Right[] = ["answer", "settings", "calc", "figures", "files", "run", "prove"];

/** Browsers may refuse storage; the page then works without it. */
function stored(kind: "localStorage" | "sessionStorage", key: string, value?: string): string | null {
  try {
    const place = globalThis[kind];
    if (value === undefined) return place?.getItem(key) ?? null;
    place?.setItem(key, value);
  } catch { /* Nothing is kept. */ }
  return null;
}

type Place = Pick<State, "question" | "left" | "right">;
const place = (value: unknown): Place => {
  const { question, left, right } = (value ?? {}) as Partial<State>;
  return {
    question: QUESTIONS.includes(question!) ? question! : "run",
    left: LEFTS.includes(left!) ? left! : "ask",
    right: RIGHTS.includes(right!) ? right! : "answer",
  };
};
const placeOf = ({ question, left, right }: State): Place => ({ question, left, right });

/** The plan in the page's address wins over what this tab held before a refresh. */
function begin(): State {
  const state: State = {
    question: "run", left: "ask", right: "answer", mode: stored("localStorage", "mode") === "light" ? "light" : "dark",
    modelId: SAMPLE_MODEL, form: startForm, report: "", reading: { state: "none" }, asking: true, linkError: "", token: "", ownKey: "", newKey: newApiKey(),
  };
  const hash = globalThis.location?.hash ?? "";
  if (hash.startsWith("#p=")) {
    try {
      return { ...state, ...readPlan(hash) };
    } catch (error) {
      return { ...state, linkError: keep("opening a plan link", error).message };
    }
  }
  try {
    const { plan, at } = JSON.parse(stored("sessionStorage", KEPT) ?? "");
    return { ...state, ...readPlan(plan, true), ...place(at) };
  } catch {
    return state;
  }
}

let state = begin();
const listeners = new Set<() => void>();
export const getState = (): State => state;

function update(patch: Partial<State>): void {
  const before = state;
  state = { ...state, ...patch };
  const { modelId, report, form } = state;
  const at = placeOf(state);
  const moved = at.question !== before.question || at.left !== before.left || at.right !== before.right;
  if (modelId !== before.modelId || report !== before.report || form !== before.form || moved) {
    stored("sessionStorage", KEPT, JSON.stringify({ plan: encodePlan({ modelId, report, form }), at }));
  }
  // Each view is a place the browser's Back button returns to.
  if (moved && !returning) globalThis.history?.pushState(at, "");
  listeners.forEach((tell) => tell());
  if (modelId.trim() !== before.modelId.trim() || form.weights !== before.form.weights || form.gguf !== before.form.gguf) readModel(600);
}
let returning = false;

export function useApp(): State {
  return useSyncExternalStore((tell) => {
    listeners.add(tell);
    return () => listeners.delete(tell);
  }, getState, getState);
}

let latest = 0;
/** Reads the named model from Hugging Face. Only the newest call may answer. */
function readModel(delay: number): void {
  const call = ++latest;
  const { modelId, form: { weights, gguf }, token, reading } = state;
  const id = modelId.trim();
  const finish = (next: Reading) => { if (call === latest) update({ reading: next }); };
  if (!id) return finish({ state: "none" });
  if (delay === 0 && reading.state === "locked" && token.trim()) finish({ ...reading, busy: true });
  else update({ reading: { state: "checking" }, asking: true });
  setTimeout(async () => {
    if (call !== latest) return;
    try {
      finish({ state: "ok", chosen: await chooseModel(id, weights, token.trim() || undefined, undefined, gguf) });
    } catch (error) {
      const problem = keep(`reading ${id}`, error);
      if (!(problem instanceof ModelError && problem.reason === "gated")) return finish({ state: "failed", problem, weightBytes: problem instanceof ModelError ? problem.weightBytes : undefined });
      finish({
        state: "locked", problem, busy: false,
        why: token.trim() ? `${problem.why} ${problem.next}` : "",
      });
    }
  }, delay);
}

/** The only ways the page's state changes. */
export const actions = {
  setForm: (patch: Partial<Form>) => update({ form: { ...state.form, ...patch } }),
  setReport: (report: string) => update({ report }),
  setToken: (token: string) => update({ token }),
  setOwnKey: (ownKey: string) => update({ ownKey }),
  /** Another model starts from its own published weights and usual request. */
  nameModel(typed: string) {
    const modelId = modelName(typed);
    // A space added to the same name changes nothing, so the sizes that were typed stay.
    if (modelId === state.modelId) return;
    update({ modelId, form: { ...state.form, weights: "", gguf: "", input: "", output: "", images: "", audioSeconds: "", rate: "", servedName: "" } });
  },
  retry: () => readModel(0),
  askForKey: () => update({ asking: true }),
  stopAsking: () => update({ asking: false }),
  /** Goes to a question, with its answer beside it. */
  ask: (question: Question) => update({ question, left: "ask", right: "answer" }),
  /** The Ask button: reads the model now if it is not known yet, and shows the answer. */
  answer() {
    // Words without an owner are something to search for.
    if (state.modelId && !state.modelId.includes("/")) return update({ left: "find" });
    update({ right: "answer", asking: true });
    if (state.reading.state !== "ok") readModel(0);
  },
  left(left: Left) {
    // A key given in the options may open a model that was refused.
    const retry = state.left === "options" && state.token.trim() && !["ok", "none"].includes(state.reading.state);
    update({ left });
    if (retry) readModel(0);
  },
  right: (right: Right) => update({ right }),
  /** Opens the check with settings found elsewhere. */
  show: (patch: Partial<Form>, report = state.report) =>
    update({ form: { ...state.form, ...patch }, report, question: "run", left: "ask", right: "answer" }),
  openPlan: (plan: PlanInputs) => update({ ...plan, question: "run", left: "ask", right: "answer", linkError: "" }),
  closeNotice: () => update({ linkError: "" }),
  /** Back to the start, without what was typed. */
  reset: () => update({ modelId: SAMPLE_MODEL, form: startForm, report: "", question: "run", left: "ask", right: "answer", linkError: "", token: "", ownKey: "" }),
  switchMode() {
    const mode = state.mode === "dark" ? "light" : "dark";
    stored("localStorage", "mode", mode);
    update({ mode });
  },
};

/** Connects the state to the browser. Called once, when the page starts. */
export function start(): void {
  // Read once: a link left in the address bar would go stale with the first change.
  const clean = () => history.replaceState(placeOf(state), "", location.pathname + location.search);
  clean();
  window.addEventListener("hashchange", () => {
    if (!location.hash.startsWith("#p=")) return;
    try {
      actions.openPlan(readPlan(location.hash));
    } catch (error) {
      update({ linkError: keep("opening a plan link", error).message });
    }
    clean();
  });
  window.addEventListener("popstate", (event) => {
    if (!event.state) return;
    returning = true;
    update(place(event.state));
    returning = false;
  });
  // A model that could not be read for want of a connection is read once there is one.
  window.addEventListener("online", () => {
    if (state.reading.state === "failed" && state.reading.problem.code === "HF-OFFLINE") readModel(0);
  });
  if (state.modelId.trim()) readModel(0);
}
