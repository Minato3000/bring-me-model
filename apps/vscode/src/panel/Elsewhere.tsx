import { useEffect, useRef, useState } from "react";
import type { Elsewhere as Asked, ElsewhereAnswer } from "../messages.js";
import { ask } from "./host.js";
import { Picker } from "./Picker.js";
import { Chips, Field, size, useTrouble } from "./parts.js";

const CONTEXTS = [8192, 16384, 32768, 65536, 131072];
const COUNTS = [1, 2, 4, 8];

/** Whether another machine could run a model. It is only worked out: nothing connects to that machine. */
export function Elsewhere() {
  const [form, setForm] = useState<Asked>({ model: "", gpu: "", count: 1, report: "", context: 32768, requests: "" });
  const [gpus, setGpus] = useState<{ name: string; memoryGB: number }[]>([]);
  const [answer, setAnswer] = useState<ElsewhereAnswer | null>(null);
  const [asking, setAsking] = useState(false);
  const turn = useRef(0);
  const trouble = useTrouble();
  const change = (part: Partial<Asked>) => { setForm((now) => ({ ...now, ...part })); };

  useEffect(() => { ask("otherGpus").then((all) => { setGpus(all); change({ gpu: all[0]?.name ?? "" }); }, trouble); }, []);
  useEffect(() => {
    const mine = ++turn.current;
    setAnswer(null);
    if (!/^[\w.-]+\/[\w.-]+$/.test(form.model.trim()) || !(form.gpu || form.report) || !/^\d*$/.test(form.requests.trim())) return setAsking(false);
    setAsking(true);
    const timer = setTimeout(() => void ask("elsewhere", form).then((now) => { if (mine === turn.current) setAnswer(now); }, (error) => { if (mine === turn.current) trouble(error); })
      .finally(() => { if (mine === turn.current) setAsking(false); }), 350);
    return () => clearTimeout(timer);
  }, [form]);

  const contexts = CONTEXTS.filter((c) => !answer?.contexts.length || answer.contexts.includes(c));
  return (
    <>
      <main><div className="pad load">
        <h2 className="empty">Will it run on another machine?</h2>
        <span className="k">Model</span>
        <Picker value={form.model} onChange={(model) => change({ model })} />
        {form.report ? (
          <Field label="Machine"><span className="line wide"><code title={form.report}>{form.report.split(/[\\/]/).at(-1)}</code><button type="button" className="txt small" onClick={() => change({ report: "" })}>Pick a GPU</button></span></Field>
        ) : (
          <>
            <Field label="GPU">
              <select className="in2" aria-label="GPU" value={form.gpu} onChange={(e) => change({ gpu: e.target.value })}>
                {gpus.map((g) => <option key={g.name} value={g.name}>{g.name.replace(/^NVIDIA /, "")} · {g.memoryGB} GB</option>)}
              </select>
            </Field>
            <Field label="How many"><Chips value={form.count} options={COUNTS.map((n) => ({ value: n, label: String(n) }))} onPick={(count) => change({ count })} /></Field>
            <button type="button" className="txt small" onClick={() => void ask("openReport").then((report) => report && change({ report }), trouble)}>Use a report from that machine</button>
          </>
        )}
        <Field label="Context"><Chips value={form.context} options={contexts.map((c) => ({ value: c, label: size(c) }))} onPick={(context) => change({ context })} /></Field>
        <Field label="Requests" note="at once"><input className="in2" type="text" inputMode="numeric" aria-label="Requests at once" placeholder="any" value={form.requests} onChange={(e) => change({ requests: e.target.value })} /></Field>
      </div></main>
      <div className="foot" aria-live="polite">
        {asking && !answer && <p className="sub">Working it out…</p>}
        {!asking && !answer && <p className="sub">Name a model to see the answer.</p>}
        {answer && (
          <>
            <p className={`verdict ${answer.verdict === "yes" ? "ok" : answer.verdict === "tight" ? "warn" : "bad"}`}>{answer.title}</p>
            {answer.counts && <p className="sub">{answer.counts}</p>}
            {answer.why && <p className="sub">{answer.why}</p>}
            {answer.setup && <p className="sub below">{answer.setup}</p>}
            {answer.locked && <button type="button" className="go" onClick={() => void ask("key").then((given) => given && change({}), trouble)}>Add your Hugging Face key</button>}
          </>
        )}
      </div>
    </>
  );
}
