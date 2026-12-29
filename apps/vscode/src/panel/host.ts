import type { Calls, Event } from "../messages.js";

const editor = (window as unknown as { acquireVsCodeApi: () => { postMessage: (message: unknown) => void } }).acquireVsCodeApi();
const waiting = new Map<number, { done: (out: never) => void; failed: (error: Error) => void }>();
const listeners = new Set<(event: Event) => void>();
let last = 0;

window.addEventListener("message", ({ data }: MessageEvent<Event>) => {
  if (data.event !== "answer") {
    for (const listen of listeners) listen(data);
    return;
  }
  const { done, failed } = waiting.get(data.id) ?? {};
  waiting.delete(data.id);
  if (data.problem) failed?.(Object.assign(new Error(data.problem), { tell: data.tell }));
  else done?.(data.out as never);
});

/** Asks the extension to do something. Fails with a sentence for the person. */
export function ask<K extends keyof Calls>(call: K, ...[input]: Calls[K]["in"] extends undefined ? [] : [Calls[K]["in"]]): Promise<Calls[K]["out"]> {
  const id = ++last;
  return new Promise((done, failed) => {
    waiting.set(id, { done: done as never, failed });
    editor.postMessage({ id, call, in: input });
  });
}

export function listen(to: (event: Event) => void): () => void {
  listeners.add(to);
  return () => listeners.delete(to);
}
