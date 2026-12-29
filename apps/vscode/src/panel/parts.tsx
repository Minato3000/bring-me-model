import { createContext, useContext, type ReactNode } from "react";
import type { Row } from "../messages.js";

export const Trouble = createContext<(error: unknown) => void>(() => {});
/** Shows what went wrong at the bottom of the panel. */
export const useTrouble = () => useContext(Trouble);

export const size = (tokens: number) => (tokens % 1024 === 0 ? `${tokens / 1024}K` : tokens.toLocaleString("en"));
export const gib = (bytes: number) => `${(bytes / 2 ** 30).toFixed(bytes < 10 * 2 ** 30 ? 1 : 0)} GiB`;

/** What a model holds, and what it was given. */
export const memoryOf = ({ usedGB, memoryGB }: Row) => (usedGB !== null ? `${usedGB}${memoryGB === null ? "" : ` of ${memoryGB}`} GiB` : memoryGB !== null && `${memoryGB} GiB`);

export const Bar = ({ used, total }: { used: number; total: number }) => (
  <span className="bar" aria-hidden="true"><i className={used / total >= 0.92 ? "high" : used / total >= 0.75 ? "warm" : ""} style={{ width: `${Math.min(100, (used / total) * 100)}%` }} /></span>
);

export const Field = ({ label, note, children }: { label: ReactNode; note?: string; children: ReactNode }) => (
  <div className={note === undefined ? "field full" : "field"}><span className="k">{label}</span><span className="min">{children}</span>{note !== undefined && <span className="sub">{note}</span>}</div>
);

export function Chips<T extends string | number>({ value, options, onPick, label }: { value: T; options: { value: T; label: string; hint?: string }[]; onPick: (value: T) => void; label?: string }) {
  return (
    <span className="chips" role="group" aria-label={label}>
      {options.map((o) => <button key={o.value} type="button" className="chip" title={o.hint} aria-pressed={o.value === value} onClick={() => onPick(o.value)}>{o.label}</button>)}
    </span>
  );
}

export const StartStop = ({ on, name, busy, big, onClick }: { on: boolean; name: string; busy: boolean; big?: boolean; onClick: () => void }) => (
  <button type="button" className={`run-btn ${on ? "halt" : "start"}${big ? " big" : ""}`} aria-label={`${on ? "Stop" : "Start"} ${name}`} disabled={busy} onClick={onClick}>
    <span className={on ? "i-stop" : "i-play"} aria-hidden="true" />{on ? "Stop" : "Start"}
  </button>
);
