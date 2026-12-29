import { useEffect, useRef, useState } from "react";
import type { Checked, EngineChoice, Form } from "../messages.js";
import { ask } from "./host.js";
import { Picker } from "./Picker.js";
import { Bar, Chips, Field, gib, size, useTrouble } from "./parts.js";

export const NEW: Form = { model: "", gpus: [], split: "data", requests: "12", context: 16384, engine: "best", port: "", unit: "GB", own: "", version: "", weights: "", name: "", keyMode: "", input: "", output: "", toolParser: "auto", reasoningParser: "auto", deterministic: false, editing: "" };
const CONTEXTS = [8192, 16384, 32768];
export const ENGINES: { value: EngineChoice; label: string }[] = [{ value: "best", label: "Best" }, { value: "vllm", label: "vLLM" }, { value: "sglang", label: "SGLang" }];

export interface Progress { text: string; part: number }

export function Load({ start, progress, onLoad, onAsk }: { start: Form; progress: Progress | null; onLoad: (form: Form & { ownKey?: string; later?: boolean }) => void; onAsk: () => void }) {
  const [form, setForm] = useState(start);
  const [seen, setSeen] = useState<{ form: Form; checked: Checked } | null>(null);
  // Kept out of the form, which is sent to be checked at every change.
  const [ownKey, setOwnKey] = useState("");
  const [typedContext, setTypedContext] = useState(CONTEXTS.includes(start.context) ? "" : String(start.context));
  const trouble = useTrouble();
  const turn = useRef(0);
  const change = (part: Partial<Form>) => setForm((now) => ({ ...now, ...part }));

  // The answer follows the form, once typing pauses. An older answer never replaces a newer one.
  useEffect(() => {
    if (progress) return;
    const mine = ++turn.current;
    const timer = setTimeout(() => {
      ask("check", form).then((checked) => { if (mine === turn.current) setSeen({ form, checked }); }, (error) => { if (mine === turn.current) trouble(error); });
    }, seen ? 350 : 0);
    return () => clearTimeout(timer);
  }, [form, progress === null]);

  const { checked } = seen ?? {};
  const answer = checked?.answer ?? null;
  // Between a change and its answer the figures shown belong to the values before.
  const stale = seen?.form !== form;
  const gpus = checked?.gpus ?? [];
  const chosen = form.gpus.length ? form.gpus : checked?.chosen ?? [];
  const memory = answer?.memory ?? null;
  const common = CONTEXTS.filter((c) => !answer || c <= answer.longest);
  const contexts = common.length ? common : [answer!.longest];
  const context = answer && !stale ? answer.context : form.context;
  const percent = (gb: number) => `${Math.round((gb / memory!.totalGB) * 100)}% of ${memory!.totalGB} GiB`;
  const amount = memory && (form.unit === "%" ? `${form.own || memory.suggested}%` : `${form.own || memory.suggested} GiB`);
  const good = answer?.can === "yes" || answer?.can === "partly";
  const busy = progress !== null;

  const pick = (index: number) => {
    const next = form.gpus.includes(index) ? form.gpus.filter((g) => g !== index) : [...form.gpus, index].sort();
    change({ gpus: next, own: "" });
  };
  const submit = (later: boolean) => onLoad({ ...form, context, later, ...(form.keyMode === "own" ? { ownKey } : {}) });
  const typeContext = (text: string) => {
    setTypedContext(text);
    const [, digits, k] = /^(\d+)(k)?$/i.exec(text.replace(/[\s,]/g, "")) ?? [];
    // Nothing typed goes back to the usual one; what is not a number is answered with what to type.
    change({ context: !text.trim() ? NEW.context : digits ? Number(digits) * (k ? 1024 : 1) : 0 });
  };
  const parser = (label: string, name: "toolParser" | "reasoningParser", row: { found: string; names: string[] }) => (
    <Field label={label}>
      <select className="in2" aria-label={label} value={row.names.includes(form[name]) || form[name] === "none" ? form[name] : "auto"} onChange={(e) => change({ [name]: e.target.value })}>
        <option value="auto">{row.found ? `Auto: ${row.found}` : "Auto: none known for this model"}</option>
        <option value="none">None</option>
        {row.names.map((n) => <option key={n} value={n}>{n}</option>)}
      </select>
    </Field>
  );
  const button = checked?.locked ? { text: "Add your Hugging Face key", act: () => void ask("key").then((given) => given && change({}), trouble) }
    : answer?.can === "small" && form.own ? { text: "Use suggested", act: () => change({ own: "" }) }
    : answer?.can === "busy" && answer.other !== null ? { text: "Use the other GPU", act: () => change({ gpus: [answer.other!] }) }
    : answer?.can === "busy" && form.own ? { text: "Use suggested", act: () => change({ own: "" }) }
    : { text: amount ? `Review files · ${amount}` : "Review files", act: () => submit(false), off: !good || stale };

  return (
    <>
      <main>
        <div className="pad load" inert={busy}>
          <span className="k">Model</span>
          <Picker value={form.model} onChange={(model) => change({ model, version: "", weights: "", own: "" })} />
          {answer && answer.versions.length > 0 && (
            <Field label="Version">
              <select className="in2" aria-label="Version" value={form.version || answer.version} onChange={(e) => change({ version: e.target.value })}>
                {answer.versions.map((v) => <option key={v.name} value={v.name}>{v.name} · {gib(v.bytes)}</option>)}
              </select>
            </Field>
          )}
          {answer && answer.quantization.choices.length + answer.quantization.ready.length > 0 && (
            <div>
              <Field label="Quantization">
                <select className="in2" aria-label="Quantization" value={stale ? form.weights : answer.quantization.now} onChange={(e) => change(e.target.value.includes("/") ? { model: e.target.value, version: "", weights: "", own: "" } : { weights: e.target.value, own: "" })}>
                  <option value="">None, as published</option>
                  {answer.quantization.choices.map((q) => <option key={q.value} value={q.value}>{q.label}</option>)}
                  {answer.quantization.ready.length > 0 && (
                    <optgroup label="Another model, ready-made">
                      {answer.quantization.ready.map((q) => <option key={q.id} value={q.id}>{q.label}</option>)}
                    </optgroup>
                  )}
                </select>
              </Field>
              {!stale && answer.quantization.note && <p className="sub above">{answer.quantization.note}</p>}
            </div>
          )}
          {answer?.quantization.already && <Field label="Quantization"><span>{answer.quantization.already}</span></Field>}
          <div className="between"><b>GPU</b><button type="button" className="chip" aria-pressed={!form.gpus.length} onClick={() => change({ gpus: [], own: "" })}>Auto</button></div>
          <div role="group" aria-label="GPUs to load on" className="stack">
            {!checked && <span className="sub">Reading this machine…</span>}
            {gpus.map((g) => (
              <button key={g.index} type="button" className="gpu" aria-pressed={chosen.includes(g.index)} title={`${g.name} · ${g.who}`} onClick={() => pick(g.index)}>
                <b className="badge">GPU {g.index}</b><span className="fig">{g.freeGB} GiB free</span><span className="sub cut">{g.name} · {g.who}</span><Bar used={g.totalGB - g.freeGB} total={g.totalGB} />
              </button>
            ))}
          </div>
          {chosen.length > 1 && (
            <Field label="Split">
              <Chips value={form.split} options={[{ value: "data", label: "Data", hint: "A whole copy on each GPU" }, { value: "tensor", label: "Tensor", hint: "One copy split over the GPUs" }]} onPick={(split) => change({ split, own: "" })} />
            </Field>
          )}
          <Field label="Requests" note="at once">
            <input className="in2" type="text" inputMode="numeric" aria-label="Requests at once" value={form.requests} onChange={(e) => change({ requests: e.target.value })} />
          </Field>
          <Field label="Context">
            <span className="ctx">
              <Chips value={typedContext ? 0 : context} options={contexts.map((c) => ({ value: c, label: size(c) }))} onPick={(c) => { setTypedContext(""); change({ context: c }); }} />
              <input className="in2" type="text" aria-label="Your own context length" placeholder="or type" title={answer ? `Tokens, up to ${answer.longest.toLocaleString("en")}` : "Tokens, as in 20000 or 20k"} value={typedContext} onChange={(e) => typeContext(e.target.value)} />
            </span>
          </Field>
          {answer?.versions.length ? <Field label="Engine"><span>{answer.engine}</span></Field> : (
            <Field label="Engine">
              <Chips value={form.engine} options={ENGINES} onPick={(engine) => change({ engine, own: "" })} />
            </Field>
          )}
          <Field label="Port" note={answer && !stale ? (answer.portFree ? "free" : "in use") : undefined}>
            <input className="in2" type="text" inputMode="numeric" aria-label="Port" placeholder={answer ? String(answer.port) : "a free one"} value={form.port} onChange={(e) => change({ port: e.target.value })} />
          </Field>
          <details className="extra">
            <summary>More</summary>
            {!form.editing && (
              <Field label="Name"><input className="in2" type="text" aria-label="Name" spellCheck={false} placeholder="after the model" title="Your applications ask for the model by this name" value={form.name} onChange={(e) => change({ name: e.target.value.replace(/\s+/g, "-") })} /></Field>
            )}
            <Field label="API key">
              <select className="in2" aria-label="API key" value={form.keyMode} onChange={(e) => change({ keyMode: e.target.value as Form["keyMode"] })}>
                <option value="">{form.editing ? "As it is" : "A new one"}</option>
                {form.editing && <option value="generate">A new one</option>}
                <option value="own">My own</option>
                <option value="none">None: anyone who reaches the port can use it</option>
              </select>
            </Field>
            {form.keyMode === "own" && <Field label="Your key"><input className="in2" type="password" autoComplete="off" aria-label="Your API key" placeholder="8 or more letters" value={ownKey} onChange={(e) => setOwnKey(e.target.value)} /></Field>}
            {answer?.usual && (["input", "output"] as const).map((name) => (
              <Field key={name} label={name === "input" ? "Prompt" : "Reply"} note="tokens"><input className="in2" type="text" inputMode="numeric" aria-label={name === "input" ? "Typical prompt" : "Typical reply"} placeholder={String(answer.usual![name])} title="A typical one. The figures use it; it limits nothing." value={form[name]} onChange={(e) => change({ [name]: e.target.value.replace(/\D/g, "") })} /></Field>
            ))}
            {answer?.parsers && parser("Tool calls", "toolParser", answer.parsers.tool)}
            {answer?.parsers && parser("Thinking", "reasoningParser", answer.parsers.reasoning)}
            {answer?.parsers?.same && (
              <Field label="Same answer"><Chips value={form.deterministic ? "on" : "off"} options={[{ value: "off", label: "Off" }, { value: "on", label: "On", hint: "The same prompt gives the same answer more often, but slower" }]} onPick={(v) => change({ deterministic: v === "on" })} /></Field>
            )}
          </details>
          {memory && (
            <>
              <div className="between">
                <span><b>GPU memory</b> <span className="small sub inline">{chosen.length > 1 ? "on each GPU" : `on GPU ${chosen[0]}`}</span></span>
                <Chips value={form.unit} options={[{ value: "GB", label: "GiB" }, { value: "%", label: "%" }]} label="Unit" onPick={(unit) => unit !== form.unit && change({
                  unit, own: form.own && (unit === "%" ? String(Math.ceil((memory.givenGB / memory.totalGB) * 100)) : String(memory.givenGB)),
                })} />
              </div>
              <div className="mem" role="img" aria-label={`${memory.givenGB} of ${memory.totalGB} GiB`}>
                {memory.parts.map((gb, i) => <i key={i} style={{ width: `${Math.min(100, (gb / memory.totalGB) * 100)}%` }} />)}
              </div>
              <div className="key">{["weights", "requests", "engine"].map((name, i) => <span key={name}><b />{name} {memory.parts[i]} GiB</span>)}</div>
              <div className="stack">
                <button type="button" className="opt2" aria-pressed={!form.own} onClick={() => change({ own: "" })}>
                  <span>Suggested</span><span className="sub">{form.unit === "%" ? `${memory.suggestedGB} GiB` : percent(memory.suggested)}</span><b>{memory.suggested}{form.unit === "%" ? "%" : " GiB"}</b>
                </button>
                <label className="opt2 text" data-on={Boolean(form.own)}>
                  <span>My own</span><span className="sub">{form.own && !stale ? (form.unit === "%" ? `${memory.givenGB} GiB` : percent(memory.givenGB)) : ""}</span>
                  <span><input className="in2 num" type="text" inputMode="decimal" aria-label="My own GPU memory" placeholder={form.unit === "%" ? "%" : "GiB"} value={form.own} onChange={(e) => change({ own: e.target.value.replace(/[^\d.]/g, "") })} />
                    </span><span>{form.unit === "%" ? "%" : "GiB"}</span>
                </label>
              </div>
            </>
          )}
        </div>
      </main>
      <div className="foot">
        <div aria-live="polite">
          {answer && !stale && (
            <>
              <p className={`verdict ${answer.can === "yes" ? "ok" : answer.can === "partly" ? "warn" : "bad"}`} title={answer.why}>{answer.title}</p>
              {!busy && answer.speed && <p className="sub">{answer.speed}</p>}
              {!busy && good && answer.counts && <p className="sub">{answer.counts}</p>}
              {!busy && <p className="sub below">{answer.can === "yes" ? [answer.engine, answer.download].filter(Boolean).join(" · ") : answer.why}</p>}
            </>
          )}
          {checked?.problem && !checked.locked && !stale && <p className="sub below bad">{checked.problem} {checked.unsupported && <button type="button" className="link" onClick={onAsk}>Ask for this model</button>}</p>}
        </div>
        {progress && (
          <>
            <span className="track"><i style={{ width: `${progress.part * 100}%` }} /></span>
            <p className="sub below cut" aria-live="polite" title={progress.text}>{progress.text}</p>
          </>
        )}
        {busy ? <button type="button" className="go ghost" onClick={() => void ask("cancel")}>Cancel</button>
          : <button type="button" className="go" disabled={button.off} onClick={button.act}>{button.text}</button>}
        {!busy && !stale && !form.editing && answer?.can === "busy" && <p className="under"><button type="button" className="txt small" onClick={() => submit(true)}>Download now, start later</button></p>}
      </div>
    </>
  );
}
