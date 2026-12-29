import { Component, useCallback, useEffect, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import type { Form, GpuUse, Review as Seen, Row, Settings } from "../messages.js";
import { Elsewhere } from "./Elsewhere.js";
import { Folders } from "./Folders.js";
import { ask, listen } from "./host.js";
import { Review } from "./Files.js";
import { Issue } from "./Issue.js";
import { Load, NEW, type Progress } from "./Load.js";
import { Model } from "./Model.js";
import { Bar, memoryOf, size, StartStop, Trouble } from "./parts.js";
import "./panel.css";

type Page = { at: "models" } | { at: "settings" } | { at: "elsewhere" } | { at: "issue"; about: boolean; name: string } | { at: "load"; form: Form; title: string } | { at: "review"; form: Form; title: string; review: Seen } | { at: "model"; name: string; removing?: boolean };

const isUp = (row: Row) => row.state === "running" || row.state === "starting";

const Stat = ({ label, children }: { label: string; children: ReactNode }) => <div className="stat"><span className="k">{label}</span>{children}</div>;

function Panel() {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [rows, setRows] = useState<Row[] | null>(null);
  const [gpus, setGpus] = useState<GpuUse[]>([]);
  const [page, setPage] = useState<Page>({ at: "models" });
  const [busy, setBusy] = useState<ReadonlySet<string>>(new Set());
  const [progress, setProgress] = useState<Progress | null>(null);
  const [problem, setProblem] = useState("");
  const [tell, setTell] = useState(false);
  const trouble = useCallback((error: unknown) => { setProblem(error instanceof Error ? error.message : String(error)); setTell(Boolean((error as { tell?: boolean } | null)?.tell)); }, []);
  const go = (next: Page) => { setProblem(""); setPage(next); };
  const openLoad = () => go({ at: "load", form: { ...NEW, engine: settings?.engine ?? "best" }, title: "Load" });
  const openSettings = () => void ask("settings").then((now) => { setSettings(now); go({ at: "settings" }); }, trouble);

  useEffect(() => { ask("settings").then(setSettings, trouble); ask("list").then(setRows, trouble); void ask("gpus").then(setGpus); }, []);
  useEffect(() => listen((e) => {
    if (e.event === "list") { setRows(e.rows); setGpus(e.gpus); }
    if (e.event === "review") setPage((now) => (now.at === "review" ? { ...now, review: e.review } : now));
    if (e.event === "open" && !progress) go({ at: "model", name: e.name });
    if (e.event === "progress") setProgress({ text: e.text, part: e.part });
    // A load that runs keeps its page.
    if (e.event === "go" && !progress) e.page === "load" ? openLoad() : e.page === "settings" ? openSettings() : go(e.page === "issue" ? { at: "issue", about: true, name: "" } : { at: "models" });
  }), [settings, progress]);

  const act = (row: Row, action: "up" | "stop" | "restart") => {
    setProblem("");
    setBusy((now) => new Set(now).add(row.name));
    ask("act", { name: row.name, action }).catch(trouble).finally(() => setBusy((now) => { const next = new Set(now); next.delete(row.name); return next; }));
  };
  const load = ({ ownKey, later, ...form }: Form & { ownKey?: string; later?: boolean }) => {
    setProblem("");
    setProgress({ text: "Writing the files…", part: 0 });
    ask("prepare", { ...form, ownKey, later }).then((review) => go({ at: "review", form, title: form.editing ? "Change" : "Load", review }), trouble).finally(() => setProgress(null));
  };
  const start = (form: Form, title: string, downloadOnly: boolean) => {
    setProblem("");
    setProgress({ text: "Checking once more…", part: 0 });
    ask("start", { downloadOnly }).then((done) => {
      go(done ? { at: "model", name: done.name } : { at: "load", form, title });
      if (done?.problem) { setProblem(done.problem); setTell(true); }
    }, trouble).finally(() => setProgress(null));
  };
  const change = (row: Row) => void ask("form", { name: row.name }).then((form) => go({ at: "load", form, title: `Change ${row.title}` }), trouble);

  const first = settings?.first ?? false;
  const title = !settings || page.at === "models" && !first ? "Models" : first ? "Setup" : page.at === "load" ? (page.form.editing ? "Change" : "Load") : page.at === "review" ? "Review" : page.at === "model" ? "Model" : page.at === "issue" ? "Issue" : page.at === "elsewhere" ? "Another machine" : "Settings";
  useEffect(() => { void ask("page", { title }); }, [title]);
  const row = page.at === "model" ? rows?.find((r) => r.name === page.name) : undefined;
  return (
    <Trouble.Provider value={trouble}>
      {settings && !first && (page.at === "load" || page.at === "settings" || page.at === "issue" || page.at === "elsewhere") && (
        <div className="sub-head"><div className="nav"><button type="button" className="txt" disabled={progress !== null} onClick={() => go({ at: "models" })}>← Models</button><b>{page.at === "load" && page.form.editing ? page.title : ""}</b></div></div>
      )}
      {!settings ? <main><div className="pad"><p className="sub above">{problem ? "" : "Reading this machine…"}</p></div></main>
        : first ? <Folders saved={settings} first onSaved={setSettings} onChanged={setSettings} />
        : page.at === "settings" ? <Folders saved={settings} first={false} onIssue={() => go({ at: "issue", about: false, name: "" })} onChanged={setSettings} onSaved={(now) => { setSettings(now); go({ at: "models" }); void ask("list").then(setRows, trouble); }} />
        : page.at === "issue" ? <Issue about={page.about} name={page.name} />
        : page.at === "elsewhere" ? <Elsewhere />
        : page.at === "load" ? <Load key={page.form.editing} start={page.form} progress={progress} onLoad={load} onAsk={() => go({ at: "issue", about: true, name: "" })} />
        : page.at === "review" ? <Review seen={page.review} progress={progress} onStart={(downloadOnly) => start(page.form, page.title, downloadOnly)}
          onBack={() => { void ask("discard").catch(trouble); go({ at: "load", form: page.form, title: page.title }); }} />
        : page.at === "model" && row ? <Model key={row.name} removing={page.removing ?? false} row={row} busy={busy.has(row.name)} act={act} onBack={() => go({ at: "models" })} onChange={() => change(row)} />
        : (
          <>
            <main><div className="pad">
              {rows === null && <p className="sub above">Looking for model servers…</p>}
              {rows?.length === 0 && <><h2 className="status">Bring me a model.</h2><p className="sub">Nothing is set up yet.</p></>}
              {rows && <List rows={rows} gpus={gpus} busy={busy} act={act} onOpen={(name, removing) => go({ at: "model", name, removing })} />}
            </div></main>
            <div className="foot"><button type="button" className="go" onClick={openLoad}>+ Load a model</button><p className="under"><button type="button" className="txt small" onClick={() => go({ at: "elsewhere" })}>Will it run on another machine?</button></p></div>
          </>
        )}
      {problem && <p className="trouble" role="alert"><span>{problem} <button type="button" className="link" onClick={() => void ask("openLog").catch(() => {})}>Show the log</button>{tell && <> · <button type="button" className="link" onClick={() => go({ at: "issue", about: true, name: page.at === "model" ? page.name : "" })}>Raise an issue</button></>}</span><button type="button" className="ic" aria-label="Close" onClick={() => setProblem("")}>×</button></p>}
    </Trouble.Provider>
  );
}

/** Shows a mistake in the panel itself, in place of an empty panel. */
class Guard extends Component<{ children: ReactNode }, { problem: string }> {
  override state = { problem: "" };
  static getDerivedStateFromError = (error: unknown) => ({ problem: error instanceof Error ? error.message : String(error) });
  override render() {
    if (!this.state.problem) return this.props.children;
    return (
      <main><div className="pad">
        <h2 className="empty">The panel stopped.</h2>
        <p className="sub below">Your models are not affected. If this comes back, run Developer: Reload Window from the Command Palette.</p>
        <p className="sub below bad">{this.state.problem}</p>
        <button type="button" className="go" onClick={() => this.setState({ problem: "" })}>Open it again</button>
      </div></main>
    );
  }
}

/** What runs, under the GPU it runs on, and then what does not run. */
function List({ rows, gpus, busy, act, onOpen }: { rows: Row[]; gpus: GpuUse[]; busy: ReadonlySet<string>; act: (row: Row, action: "up" | "stop") => void; onOpen: (name: string, removing?: boolean) => void }) {
  const up = rows.filter(isUp);
  const rest = rows.filter((r) => !isUp(r));
  const card = (r: Row) => (
    <div key={r.name} className="card">
      <div className="card-head">
        <button type="button" className="open" title={r.model ?? r.name} onClick={() => onOpen(r.name)}><b>{r.title}</b></button>
        <StartStop on={isUp(r)} name={`${r.title}${r.port === null ? "" : ` on port ${r.port}`}`} busy={busy.has(r.name)} onClick={() => act(r, isUp(r) ? "stop" : "up")} />
      </div>
      {r.state === "failed" && <Stat label="State"><span className="bad">Failed</span></Stat>}
      {r.state === "starting" && <Stat label="State"><span>Starting</span></Stat>}
      {isUp(r) && memoryOf(r) && <Stat label="Memory"><span>{memoryOf(r)}</span></Stat>}
      {r.gpuIds.length > 1 && <Stat label="GPUs"><span>{r.gpuIds.join("+")}</span></Stat>}
      {r.context !== null && <Stat label="Context"><span>{size(r.context)}</span></Stat>}
      <div className="ends"><span>{r.engine}</span>{r.port !== null && <span>:{r.port}</span>}
        {!isUp(r) && r.ours && <button type="button" className="link del" aria-label={`Delete ${r.title}`} disabled={busy.has(r.name)} onClick={() => onOpen(r.name, true)}>Delete</button>}
      </div>
    </div>
  );
  const indexes = [...new Set([...gpus.map((g) => g.index), ...up.flatMap((r) => r.gpuIds)])].sort((a, b) => a - b);
  const nowhere = up.filter((r) => !r.gpuIds.length);
  return (
    <>
      {indexes.map((index) => {
        const gpu = gpus.find((g) => g.index === index);
        const first = up.filter((r) => r.gpuIds[0] === index);
        const also = up.filter((r) => r.gpuIds.indexOf(index) > 0);
        return (
          <section key={index} aria-label={`GPU ${index}`}>
            <div className="gpuhead">
              <div><em className="cut">{gpu?.name}</em>{gpu && <span className="fig">{gpu.usedGB} / {gpu.totalGB} GiB</span>}<span className="badge">GPU {index}</span></div>
              {gpu && <Bar used={gpu.usedGB} total={gpu.totalGB} />}
            </div>
            {first.map(card)}
            {also.length > 0 && <p className="none">Also used by {also.map((r) => r.title).join(", ")}.</p>}
            {!first.length && !also.length && <p className="none">{gpu && gpu.usedGB > 0.5 ? "Used by other programs." : "Nothing loaded."}</p>}
          </section>
        );
      })}
      {nowhere.length > 0 && <><div className="cap"><span>Running, GPU not known</span><span>{nowhere.length}</span></div>{nowhere.map(card)}</>}
      {rest.length > 0 && <><div className="cap"><span>Not running</span><span>{rest.length}</span></div>{rest.map(card)}</>}
    </>
  );
}

createRoot(document.getElementById("root")!).render(<Guard><Panel /></Guard>);
