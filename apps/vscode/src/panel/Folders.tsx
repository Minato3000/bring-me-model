import { useState } from "react";
import type { MachineCheck, Settings as Saved } from "../messages.js";
import { ask } from "./host.js";
import { ENGINES } from "./Load.js";
import { Chips, Field, gib, useTrouble } from "./parts.js";

/** The first run, and the settings: the same two folders. */
export function Folders({ saved, first, onSaved, onChanged, onIssue }: { saved: Saved; first: boolean; onIssue?: () => void; onSaved: (now: Saved) => void; onChanged: (now: Saved) => void }) {
  const [models, setModels] = useState(saved.models);
  const [files, setFiles] = useState(saved.files);
  const [port, setPort] = useState(String(saved.port));
  const [engine, setEngine] = useState(saved.engine);
  const [checks, setChecks] = useState<MachineCheck[] | "looking" | null>(null);
  const trouble = useTrouble();
  const folder = (label: string, value: string, set: (text: string) => void, free: number | null, about: string) => (
    <div className="block">
      <span className="sub">{label}</span>
      <div className="path">
        <input className="in2" type="text" aria-label={label} spellCheck={false} value={value} onChange={(e) => set(e.target.value)} />
        <button type="button" className="txt" onClick={() => void ask("browse", { folder: value }).then((chosen) => chosen && set(chosen), trouble)}>Browse</button>
      </div>
      <span className="sub">{about}{free !== null && ` ${gib(free)} free there.`}</span>
    </div>
  );
  const save = () => void ask("save", first ? { models, files } : { models, files, port, engine }).then(onSaved, trouble);
  return (
    <>
      <main><div className="pad">
        {first && <><h2 className="empty">Two folders, once.</h2><p className="sub below">You can change them in Settings.</p></>}
        {folder("Models folder", models, setModels, models === saved.models ? saved.modelsFree : null, "Weights are downloaded here. Models already in it are listed.")}
        {folder("Files folder", files, setFiles, files === saved.files ? saved.filesFree : null, "One subfolder per model: compose.yaml, .env, start.sh, stop.sh.")}
        {!first && (
          <>
            <Field label="Port" note="default"><input className="in2" type="text" inputMode="numeric" aria-label="Default port" value={port} onChange={(e) => setPort(e.target.value)} /></Field>
            <Field label="Engine"><Chips value={engine} options={ENGINES} onPick={setEngine} /></Field>
            <p className="above more"><button type="button" className="txt small" disabled={checks === "looking"} onClick={() => { setChecks("looking"); ask("machine").then(setChecks, (error) => { setChecks(null); trouble(error); }); }}>{checks === "looking" ? "Checking this machine…" : "Check this machine"}</button></p>
            {Array.isArray(checks) && checks.map((c) => <div key={c.name} className="fact"><span className="sub">{c.name}</span><span className={c.ok ? "" : "bad"}>{c.ok ? c.text : `${c.text} ${c.next}`}</span></div>)}
            <p className="sub above more">Downloaded models</p>
            {!saved.stored.length && <p className="sub">None yet.</p>}
            {saved.stored.map((m) => (
              <div key={m.id} className="line three">
                <b className="cut" title={m.id}>{m.id}</b><span className="sub">{gib(m.bytes)}</span>
                <button type="button" className="txt small" aria-label={`Delete ${m.id}`} disabled={m.usedBy.length > 0} title={m.usedBy.length ? `Used by ${m.usedBy.join(", ")}` : "Delete"} onClick={() => void ask("deleteModel", { id: m.id }).then(onChanged, trouble)}>Delete</button>
              </div>
            ))}
            {onIssue && <p className="above more"><button type="button" className="txt small" onClick={onIssue}>Raise an issue, or ask for something</button></p>}
          </>
        )}
      </div></main>
      <div className="foot"><button type="button" className="go" onClick={save}>{first ? "Continue" : "Save"}</button></div>
    </>
  );
}
