import { hideSecrets, Problem, problemOf } from "@bring-me-model/core";

/** The last things that went wrong on this page, in memory only. */
const lines: string[] = [];
const MOST = 50;

export function keep(during: string, error: unknown): Problem {
  const problem = problemOf(error);
  const line = hideSecrets(`${new Date().toISOString()} ${during}: ${problem.code}: ${problem.message}${problem.details ? `\n${problem.details}` : ""}`);
  lines.push(line);
  if (lines.length > MOST) lines.shift();
  console.warn(line);
  return problem;
}

export const logText = () => lines.join("\n\n");

/** Faults outside of what the page draws, which would otherwise go unseen. */
export function watchFaults(): void {
  window.addEventListener("error", (event) => { if (event.error) keep("page", event.error); });
  window.addEventListener("unhandledrejection", (event) => { keep("page", event.reason); });
}
