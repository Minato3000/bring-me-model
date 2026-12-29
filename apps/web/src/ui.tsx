import { createContext, useContext, useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties, type InputHTMLAttributes, type KeyboardEvent, type ReactNode } from "react";
import { numberText } from "./logic.js";

export const Link = ({ onClick, strong, children }: { onClick: () => void; strong?: boolean; children: ReactNode }) => (
  <button type="button" className={`link ${strong ? "font-bold" : ""}`} onClick={onClick}>{children}</button>
);

export interface Option<T extends string> { value: T; label: string; hint?: string; disabled?: boolean; title?: string }

const Arrow = () => (
  <svg aria-hidden="true" className="arrow" width="12" height="8" viewBox="0 0 12 8" fill="none" stroke="currentColor" strokeWidth="1.8"><path d="M1 1l5 5 5-5" /></svg>
);

/** An open list: which row is pointed at, the keys that move it, and closing on a press outside. */
function useList<T extends string>(options: Option<T>[], value: string | null, onPick: (value: T) => void) {
  const [open, setOpen] = useState(false);
  const [at, setAt] = useState(-1);
  const box = useRef<HTMLSpanElement>(null);
  const id = useId();
  useEffect(() => {
    if (!open) return;
    const outside = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [open]);
  const show = () => { setAt(options.findIndex((o) => o.value === value)); setOpen(true); };
  const pick = (o: Option<T>) => { if (o.disabled) return; onPick(o.value); setOpen(false); };
  const move = (step: number) => setAt((i) => {
    let next = i;
    do next += step; while (options[next]?.disabled);
    return options[next] ? next : i;
  });
  /** True when the key was used. */
  const key = (e: KeyboardEvent): boolean => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      if (!open) show();
      else move(e.key === "ArrowDown" ? 1 : -1);
    } else if (open && e.key === "Escape") setOpen(false);
    else if (open && e.key === "Enter" && options[at]) pick(options[at]);
    else {
      if (e.key === "Tab") setOpen(false);
      return false;
    }
    e.preventDefault();
    return true;
  };
  const active = open && at >= 0 ? `${id}-${at}` : undefined;
  return { open, setOpen, show, key, box, id, active, list: open && <List {...{ id, options, value, at, setAt, pick }} /> };
}

function List<T extends string>({ id, options, value, at, setAt, pick }: {
  id: string; options: Option<T>[]; value: string | null; at: number; setAt: (i: number) => void; pick: (o: Option<T>) => void;
}) {
  const menu = useRef<HTMLSpanElement>(null);
  // Moved left or above its word where it would leave the column or the window.
  useLayoutEffect(() => {
    const element = menu.current!;
    const { left, right, bottom, height } = element.getBoundingClientRect();
    const column = element.closest("section")?.getBoundingClientRect();
    const over = right - (column?.right ?? window.innerWidth);
    if (over > 0) element.style.left = `${-Math.min(over, left - (column?.left ?? 0))}px`;
    if (bottom > window.innerHeight && element.parentElement!.getBoundingClientRect().top > height) element.classList.add("up");
  }, []);
  return (
    <span ref={menu} id={id} role="listbox" className={`menu ${options.length > 6 && options.some((o) => o.hint) ? "wide" : ""}`}>
      {options.map((o, i) => (
        <span key={o.value} id={`${id}-${i}`} role="option" className="opt" aria-selected={o.value === value} aria-disabled={o.disabled || undefined} data-at={i === at || undefined}
          title={o.title} onMouseDown={(e) => e.preventDefault()} onMouseEnter={() => setAt(i)} onClick={() => pick(o)}>
          <span>{o.label}</span>{o.hint && <span className="hint">{o.hint}</span>}
        </span>
      ))}
    </span>
  );
}

/** A blank in the sentence that is filled from a list. */
export function Pick<T extends string>({ label, value, shown, options, onPick }: {
  label: string; value: T | null; shown?: string; options: Option<T>[]; onPick: (value: T) => void;
}) {
  const { open, setOpen, show, key, box, id, active, list } = useList(options, value, onPick);
  const now = shown ?? options.find((o) => o.value === value)?.label ?? "choose";
  return (
    <span ref={box} className="hold">
      <button type="button" className="blank" role="combobox" aria-label={label} aria-haspopup="listbox" aria-expanded={open} aria-controls={open ? id : undefined}
        aria-activedescendant={active} onClick={() => (open ? setOpen(false) : show())}
        onKeyDown={(e) => { key(e); }}>
        {now}<Arrow />
      </button>
      {list}
    </span>
  );
}

/** A number to type in the sentence, or to take from a list of common values. */
export function Combo({ label, value, usual, choices, onValue, max, name = String }: {
  label: string; value: string; usual?: number; choices: number[]; onValue: (value: string) => void; max?: number;
  /** What a value is called in the list. */
  name?: (value: number) => string;
}) {
  const now = value || String(usual ?? "");
  const { open, setOpen, show, key, box, id, active, list } = useList(choices.map((n) => ({ value: String(n), label: name(n) })), now, onValue);
  return (
    <span ref={box} className="hold">
      <input className="blank" type="text" inputMode="numeric" autoComplete="off" role="combobox" aria-label={label} aria-expanded={open}
        aria-controls={open ? id : undefined} aria-activedescendant={active} value={value} placeholder={usual === undefined ? "" : String(usual)}
        style={{ width: `calc(${Math.max(2, now.length)}ch + 26px)` }}
        onChange={(e) => {
          const digits = e.target.value.replace(/\D/g, "").slice(0, 7);
          onValue(max && Number(digits) > max ? String(max) : digits);
          setOpen(false);
        }}
        onClick={() => (open ? setOpen(false) : show())} onKeyDown={key} />
      <Arrow />
      {list}
    </span>
  );
}

type InputProps = Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "width"> & { label: string; value: string; onValue: (value: string) => void };

/** What a box for numbers keeps of what is typed. */
const kept = (mode: InputProps["inputMode"], text: string) => (mode === "numeric" || mode === "decimal" ? numberText(text, mode === "numeric") : text);

/** A blank in the sentence that is typed; it grows with what it holds. `tidy` corrects it on leaving. */
export function Blank({ label, value, onValue, least = 2, style, tidy, ...input }: InputProps & { least?: number; style?: CSSProperties; tidy?: (text: string) => string }) {
  const length = Math.max(least, (value || input.placeholder || "").length);
  return (
    <input className="blank text-center" aria-label={label} title={label} value={value} onChange={(e) => onValue(kept(input.inputMode, e.target.value))}
      onBlur={() => { if (tidy && tidy(value) !== value) onValue(tidy(value)); }}
      style={{ width: `calc(${length}ch + 14px)`, ...style }} {...input} />
  );
}

/** The box that something is wrong with, and what. */
export const Wrong = createContext<{ box: string; text: string } | null>(null);
/** Said under the control whose box is one of these. */
export function WrongNote({ name = "" }: { name?: string }) {
  const wrong = useContext(Wrong);
  return wrong && name.split(" ").includes(wrong.box) ? <span role="alert" className="wrong">{wrong.text}</span> : null;
}

/** One line of a list of settings: what it is, and its control. `name` is its box in the form. */
export const Row = ({ label, name, children }: { label: string; name?: string; children: ReactNode }) => <div className="pair"><span>{label}</span>{children}<WrongNote name={name} /></div>;

/** The same with a box to type in. */
export const Field = ({ label, name, value, onValue, width, tidy, ...input }: InputProps & { width: number; tidy?: (text: string) => string }) => (
  <label className="pair">
    <span>{label}</span>
    <input className="line text-right" value={value} onChange={(e) => onValue(kept(input.inputMode, e.target.value))}
      onBlur={() => { if (tidy && tidy(value) !== value) onValue(tidy(value)); }} style={{ width }} {...input} />
    <WrongNote name={name} />
  </label>
);

export interface Figure { value: ReactNode; text: ReactNode; from?: string; tone?: "good" | "warn" }

/** Figures under each other, each with where it comes from. */
export const Figures = ({ rows }: { rows: Figure[] }) => (
  <dl className="figures">
    {rows.map(({ value, text, from, tone }, i) => (
      <div key={i}><dt>{value}</dt><dd>{text}</dd><dd className={`from ${tone ?? ""}`}>{from}</dd></div>
    ))}
  </dl>
);

export const Links = ({ children }: { children: ReactNode }) => <div className="flex flex-wrap items-center gap-x-6">{children}</div>;
