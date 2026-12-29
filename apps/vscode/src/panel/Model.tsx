import { useEffect, useRef, useState } from "react";
import type { Calls, FileRow, LiveNow, Reach, Row } from "../messages.js";
import { FileList } from "./Files.js";
import { ask, listen } from "./host.js";
import { gib, memoryOf, StartStop, useTrouble } from "./parts.js";

const STATES = { running: "Running", starting: "Starting", stopped: "Stopped", failed: "Failed" } as const;
const TABS = { log: "Log", live: "Live", try: "Try", use: "Use", files: "Files" } as const;
const LIVE_MS = 3000;
type Tab = keyof typeof TABS;
/** The newest part of a log that is long. */
const MOST = 60_000;

export function Model({ row, removing: asked, busy, act, onBack, onChange }: { row: Row; removing: boolean; busy: boolean; act: (row: Row, action: "up" | "stop" | "restart") => void; onBack: () => void; onChange: () => void }) {
  const [tab, setTab] = useState<Tab>("log");
  const [removing, setRemoving] = useState(asked);
  const trouble = useTrouble();
  const up = row.state === "running" || row.state === "starting";
  const tell = (promise: Promise<unknown>) => void promise.catch(trouble);
  const elsewhere = row.ours ? undefined : "Only for models loaded with Bring Me Model";

  return (
    <>
      <div className="sub-head">
        <div className="nav"><button type="button" className="txt" onClick={onBack}>← Models</button><b title={row.model ?? ""}>{row.title}</b></div>
        <h2 className={`status ${row.state === "running" ? "ok" : row.state === "failed" ? "bad" : "mute"}`}><i aria-hidden="true" />{STATES[row.state]}</h2>
        <p className="sub cut" title={row.model ?? ""}>{[row.model ?? row.name, row.gpuIds.length && `GPU ${row.gpuIds.join("+")}`, memoryOf(row)].filter(Boolean).join(" · ")}</p>
        {!row.ours && <p className="sub">Not made with Bring Me Model, so it is never changed or removed here.</p>}
        {row.state === "failed" && <p className="note">Likely cause: {row.cause || "not known. Read the end of the log."}</p>}
        <div className="acts">
          <StartStop on={up} name={row.title} busy={busy} big onClick={() => act(row, up ? "stop" : "up")} />
          {up ? <button type="button" className="btn" disabled={busy} onClick={() => act(row, "restart")}>Restart</button>
            : <button type="button" className="btn" disabled={busy || !row.ours} title={elsewhere} onClick={onChange}>Change</button>}
        </div>
        <div className="seg">{(Object.keys(TABS) as Tab[]).filter((t) => t !== "files" || row.ours).map((t) => <button key={t} type="button" className="sw" aria-pressed={t === tab} onClick={() => setTab(t)}>{TABS[t]}</button>)}</div>
      </div>
      {tab === "log" ? <Log key={`${row.name} ${up}`} name={row.name} /> : tab === "try" ? <Try name={row.name} up={row.state === "running"} /> : tab === "files" ? <Files name={row.name} up={up} /> : tab === "live" ? <Live name={row.name} up={row.state === "running"} /> : <Use row={row} />}
      {removing ? (
        <Delete row={row} busy={busy} onKeep={() => setRemoving(false)} onDelete={(weights) => ask("remove", { name: row.name, weights }).then(onBack, trouble)} />
      ) : (
        <nav className="band" aria-label="Model actions">
          <button type="button" disabled={busy || !row.ours} title={elsewhere} onClick={onChange}>Change</button>
          <button type="button" disabled={busy || !row.ours || row.state !== "running"} title={elsewhere ?? (row.state !== "running" ? "Start it first" : undefined)} onClick={() => tell(ask("benchmark", { name: row.name }))}>Benchmark</button>
          <button type="button" disabled={busy || !row.ours} title={elsewhere} onClick={() => setRemoving(true)}>Delete</button>
        </nav>
      )}
    </>
  );
}

function Files({ name, up }: { name: string; up: boolean }) {
  const [files, setFiles] = useState<FileRow[]>([]);
  const trouble = useTrouble();
  useEffect(() => { ask("files", { name }).then(setFiles, trouble); }, [name]);
  return (
    <main><div className="pad above">
      <p className="sub below">Click a file to open it in the editor. After you save an edit, press {up ? "Restart" : "Start"} to use it.</p>
      <FileList name={name} files={files} />
    </div></main>
  );
}

function Delete({ row, busy, onKeep, onDelete }: { row: Row; busy: boolean; onKeep: () => void; onDelete: (weights: boolean) => Promise<void> }) {
  const [stored, setStored] = useState<{ bytes: number; others: string[] } | null>(null);
  const [weights, setWeights] = useState(false);
  const [sent, setSent] = useState(false);
  useEffect(() => { ask("weights", { name: row.name }).then(setStored, () => {}); }, [row.name]);
  return (
    <div className="foot">
      <p className="note">Delete {row.title}? Its containers, settings, API key and benchmark results go.</p>
      {stored && (
        <label className="tick" data-off={stored.others.length > 0}>
          <input type="checkbox" checked={weights} disabled={stored.others.length > 0} onChange={(e) => setWeights(e.target.checked)} />
          <span>Also delete the downloaded weights ({gib(stored.bytes)})
            <span className="sub">{stored.others.length ? `Kept: ${stored.others.join(", ")} still needs them.` : "Loading it again would download them again."}</span></span>
        </label>
      )}
      <div className="two">
        <button type="button" className="go ghost" onClick={onKeep}>Keep it</button>
        <button type="button" className="go danger" disabled={busy || sent} onClick={() => { setSent(true); void onDelete(weights).finally(() => setSent(false)); }}>{sent ? "Deleting…" : "Delete"}</button>
      </div>
    </div>
  );
}

function Log({ name }: { name: string }) {
  const [text, setText] = useState("");
  const box = useRef<HTMLElement>(null);
  const atEnd = useRef(true);
  useEffect(() => {
    const stop = listen((e) => { if (e.event === "log") setText((now) => `${now}${e.text.endsWith("\n") ? e.text : `${e.text}\n`}`.slice(-MOST)); });
    void ask("follow", { name }).catch(() => {});
    return () => { stop(); void ask("unfollow"); };
  }, [name]);
  // Stays at the newest line unless the person has scrolled up.
  useEffect(() => { if (atEnd.current && box.current) box.current.scrollTop = box.current.scrollHeight; }, [text]);
  return (
    <main ref={box} onScroll={(e) => { const b = e.currentTarget; atEnd.current = b.scrollHeight - b.scrollTop - b.clientHeight < 40; }}>
      <div className="pad above"><pre className="code tall">{text || "Nothing yet."}</pre><p className="sub above below">Keys are hidden.</p></div>
    </main>
  );
}

function Try({ name, up }: { name: string; up: boolean }) {
  const [prompt, setPrompt] = useState("Hello");
  const [reply, setReply] = useState("");
  const [end, setEnd] = useState("");
  const [sending, setSending] = useState(false);
  const trouble = useTrouble();
  useEffect(() => listen((e) => { if (e.event === "reply") setReply((now) => now + e.text); }), []);
  const send = () => {
    setReply(""); setEnd(""); setSending(true);
    ask("try", { name, prompt }).then(setEnd, trouble).finally(() => setSending(false));
  };
  return (
    <main><div className="pad above">
      <textarea className="in2" rows={2} aria-label="Prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} />
      <button type="button" className="btn send" disabled={!up || sending} title={up ? undefined : "Start it first"} onClick={send}>{sending ? "Waiting…" : "Send"}</button>
      <pre className="code reply" aria-live="polite">{reply}{end && `${reply ? "\n\n" : ""}${end}`}</pre>
    </div></main>
  );
}

/** Counters of the server, read while this is open. No prompt is sent. */
function Live({ name, up }: { name: string; up: boolean }) {
  const [now, setNow] = useState<LiveNow | null>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    if (!up) return;
    let open = true;
    let timer: ReturnType<typeof setTimeout>;
    const read = () => void ask("live", { name })
      .then((live) => { if (open) { setNow(live); setProblem(""); } }, (error: Error) => { if (open) { setNow(null); setProblem(error.message); } })
      .finally(() => { if (open) timer = setTimeout(read, LIVE_MS); });
    read();
    return () => { open = false; clearTimeout(timer); };
  }, [name, up]);
  const line = (label: string, value: string) => <div className="stat"><span className="k">{label}</span><span>{value}</span></div>;
  return (
    <main><div className="pad above">
      {!up ? <p className="sub">Start it first.</p> : problem ? <p className="sub">{problem}</p> : !now ? <p className="sub">Reading…</p> : (
        <>
          {line("Running", `${now.running} request${now.running === 1 ? "" : "s"}`)}
          {line("Waiting", String(now.waiting))}
          {line("Speed", now.speed === null ? "…" : `${now.speed.toFixed(now.speed < 10 ? 1 : 0)} tokens/s`)}
          <p className="sub above">Speed is for all requests together. Read every 3 seconds.</p>
        </>
      )}
    </div></main>
  );
}

function Use({ row }: { row: Row }) {
  const [reach, setReach] = useState<Reach | null>(null);
  const [key, setKey] = useState("");
  const [typed, setTyped] = useState<string | null>(null);
  const [copied, setCopied] = useState("");
  const [busy, setBusy] = useState(false);
  const trouble = useTrouble();
  useEffect(() => { ask("access", { name: row.name }).then(setReach, trouble); }, [row.name]);
  if (!reach) return <main><div className="pad above"><p className="sub">Reading…</p></div></main>;
  const copy = (what: Calls["copyAccess"]["in"]["what"]) => void ask("copyAccess", { name: row.name, what }).then(() => { setCopied(what); setTimeout(() => setCopied(""), 1500); }, trouble);
  const Copy = ({ what, label = "Copy" }: { what: Calls["copyAccess"]["in"]["what"]; label?: string }) => <button type="button" className="txt small" onClick={() => copy(what)}>{copied === what ? "Copied" : label}</button>;
  const line = (label: string, value: string, what: Calls["copyAccess"]["in"]["what"]) => (
    <div className="line reach"><span className="k">{label}</span><code title={value}>{value}</code><Copy what={what} /></div>
  );
  const change = () => {
    setBusy(true);
    ask("changeKey", { name: row.name, key: typed ?? "" }).then((done) => { if (done) { setTyped(null); setKey(""); } }, trouble).finally(() => setBusy(false));
  };
  return (
    <main><div className="pad above">
      {line("URL", reach.url, "url")}
      {line("Port", String(reach.port), "port")}
      {line("Model", reach.model, "model")}
      {!reach.needsKey ? <p className="sub above">It needs no API key.</p> : !reach.ours ? <p className="sub above">It needs an API key. Ask whoever set it up.</p> : (
        <>
          <div className="line reach"><span className="k">API key</span>
            <code title={key ? undefined : "Hidden"}>{key || "••••••••••••"}</code>
            <span className="pair"><button type="button" className="txt small" onClick={() => (key ? setKey("") : void ask("showKey", { name: row.name }).then(setKey, trouble))}>{key ? "Hide" : "Show"}</button><Copy what="key" /></span>
          </div>
          {typed === null ? <button type="button" className="txt small" onClick={() => setTyped("")}>Change the API key</button> : (
            <div className="stack above">
              <input className="in2" type="password" autoComplete="off" aria-label="New API key" placeholder="Your own, or empty for a new one" value={typed} onChange={(e) => setTyped(e.target.value)} />
              <div className="two"><button type="button" className="btn" disabled={busy} onClick={() => setTyped(null)}>Cancel</button><button type="button" className="btn" disabled={busy} onClick={change}>{busy ? "Changing…" : "Change key"}</button></div>
            </div>
          )}
        </>
      )}
      <div className="between above"><span className="k">Code</span><span className="pair"><Copy what="code" /><Copy what="all" label="Copy all values" /></span></div>
      <pre className="code">{reach.code}</pre>
    </div></main>
  );
}
