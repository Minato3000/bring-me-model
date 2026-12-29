import { useEffect, useRef, useState } from "react";
import type { Found } from "../messages.js";
import { ask } from "./host.js";

/** The model's name, with a list to pick from: those on this machine first, then Hugging Face. */
export function Picker({ value, onChange }: { value: string; onChange: (model: string) => void }) {
  const [open, setOpen] = useState(false);
  const [at, setAt] = useState(-1);
  const [seen, setSeen] = useState<{ text: string; found: Found[] } | null>(null);
  const list = useRef<HTMLUListElement>(null);

  useEffect(() => {
    if (!open || seen?.text === value) return;
    let live = true;
    const done = (found: Found[]) => { if (live) { setSeen({ text: value, found }); setAt(-1); } };
    const timer = setTimeout(() => ask("search", { text: value }).then(done, () => done([])), seen ? 300 : 0);
    return () => { live = false; clearTimeout(timer); };
  }, [value, open]);
  useEffect(() => { list.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" }); }, [at]);

  const found = seen?.found ?? [];
  const waiting = seen?.text !== value;
  const pick = (id: string) => { onChange(id); setOpen(false); };
  const shown = open && (found.length > 0 || value.trim().length > 1);

  return (
    <div className="picker">
      <input className="in2" role="combobox" aria-label="Model" aria-expanded={shown} aria-controls="found" aria-autocomplete="list" aria-activedescendant={shown && at >= 0 ? `found-${at}` : undefined}
        placeholder="Search models" spellCheck={false} autoComplete="off" autoFocus={!value} value={value}
        onChange={(e) => { onChange(e.target.value); setOpen(true); }} onClick={() => setOpen(true)} onBlur={() => setOpen(false)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            setOpen(true);
            if (found.length) setAt((now) => (e.key === "ArrowDown" ? (now + 1) % found.length : (now <= 0 ? found.length : now) - 1));
          } else if (e.key === "Enter" && shown && found[at]) pick(found[at].id);
          else if (e.key === "Enter" || e.key === "Escape") setOpen(false);
        }} />
      {shown && (
        // The pointer must not take the focus, or the list would close before the click.
        <ul className="menu" id="found" role="listbox" aria-label="Models" ref={list} onMouseDown={(e) => e.preventDefault()}>
          {found.map(({ id, what, here }, i) => {
            const [owner, name] = id.includes("/") ? [id.slice(0, id.indexOf("/")), id.slice(id.indexOf("/") + 1)] : ["", id];
            return (
              <li key={id} id={`found-${i}`} role="option" aria-selected={i === at} title={id} onMouseEnter={() => setAt(i)} onClick={() => pick(id)}>
                <b className="cut">{name}</b>{here && <span className="here">Downloaded</span>}
                <span className="sub cut">{[owner, what].filter(Boolean).join(" · ")}</span>
              </li>
            );
          })}
          {!found.length && <li className="sub" role="presentation">{waiting ? "Searching…" : "No model found by that name."}</li>}
        </ul>
      )}
    </div>
  );
}
