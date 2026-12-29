import type { FileRow, Review as Seen } from "../messages.js";
import { ask } from "./host.js";
import { useTrouble } from "./parts.js";
import type { Progress } from "./Load.js";

/** Files by name; a click opens one in the editor. `name` is empty for those being reviewed. */
export function FileList({ name, files }: { name: string; files: FileRow[] }) {
  const trouble = useTrouble();
  return (
    <div className="files">
      {files.map((f) => (
        <button key={f.name} type="button" className="file" title={`Open ${f.name} in the editor`} onClick={() => void ask("openFile", { name, file: f.name }).catch(trouble)}>
          <b>{f.name}</b>{f.edited && <span className="here">Edited</span>}<span className="sub">{f.about}</span>
        </button>
      ))}
    </div>
  );
}

/** What is about to run, before it does. */
export function Review({ seen, progress, onBack, onStart }: { seen: Seen; progress: Progress | null; onBack: () => void; onStart: (downloadOnly: boolean) => void }) {
  const busy = progress !== null;
  return (
    <>
      <div className="sub-head"><div className="nav"><button type="button" className="txt" disabled={busy} onClick={onBack}>← Back</button><b title={seen.model}>{seen.name}</b></div></div>
      <main><div className="pad" inert={busy}>
        <h2 className="empty">Check the files.</h2>
        <p className="sub below">Nothing runs yet. Click a file to open it. You can edit and save it before you start.</p>
        <FileList name="" files={seen.files} />
        {seen.replaces.length > 0 && <p className="note">You edited {seen.replaces.join(" and ")} by hand before. Starting replaces those edits; the old files are kept in the folder &quot;previous&quot;.</p>}
        <span className="cap">What will run</span>
        {seen.facts.map(([label, value]) => <div key={label} className="fact"><span className="sub">{label}</span><span>{value}</span></div>)}
      </div></main>
      <div className="foot">
        {seen.problem && <p className="sub below bad" role="alert">{seen.problem}</p>}
        {progress && (
          <>
            <span className="track"><i style={{ width: `${progress.part * 100}%` }} /></span>
            <p className="sub below cut" aria-live="polite" title={progress.text}>{progress.text}</p>
          </>
        )}
        {busy ? <button type="button" className="go ghost" onClick={() => void ask("cancel")}>Cancel</button>
          : <button type="button" className="go" disabled={seen.problem !== ""} onClick={() => onStart(seen.later)}>{seen.later ? "Download only" : seen.editing ? "Apply and start" : "Start"}</button>}
        {!busy && !seen.editing && <p className="under">{seen.later ? <span className="sub">The GPU has no room now. Start it from the list when it has.</span>
          : <button type="button" className="txt small" disabled={seen.problem !== ""} onClick={() => onStart(true)}>Download only, start later</button>}</p>}
      </div>
    </>
  );
}
