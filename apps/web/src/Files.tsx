import { benchmarkCommand, benchmarkDefaults, benchmarkLevels, benchmarkName, canBenchmark, lettersToTokens, parserChoice, parserChoices, parserFor, problemOf, RECORD_FILE, type Engine, type ModelInfo, type ParserKind, type ModelKind, type Plan, type Problem, type RunStep } from "@bring-me-model/core";
import { useState } from "react";
import { Back } from "./Answer.js";
import { copy, save } from "./host.js";
import { keep } from "./log.js";
import { boxOf, loadResult, plainName, presets, type Form } from "./logic.js";
import { EnginePick } from "./Question.js";
import { actions } from "./state.js";
import { Trouble } from "./Trouble.js";
import { Combo, Field, Figures, Link, Links, Pick, Row } from "./ui.js";

const { setForm: set, right } = actions;

function CopyLink({ text }: { text: string }) {
  const [done, setDone] = useState<boolean | null>(null);
  return (
    <button type="button" className="link" onBlur={() => setDone(null)} onClick={async () => setDone(await copy(text))}>
      <span aria-live="polite">{done === null ? "Copy" : done ? "Copied" : "Select the text to copy it"}</span>
    </button>
  );
}

export const Blocked = ({ checking }: { checking: boolean }) => (
  <div className="view">
    <h2>{checking ? "Checking the model…" : "Nothing to deploy yet"}</h2>
    <p>{checking ? "The files appear here when it is done." : "No files are written while the answer is No or the model is not checked."}</p>
    <Links><Back /></Links>
  </div>
);

/** Settings that change the files but, apart from the engine, not the figures. */
export function FileSettings({ form, ownKey, kind, model, engine, more, onMore }: { form: Form; ownKey: string; kind: ModelKind; model: ModelInfo | null; engine: Engine; more: boolean; onMore: () => void }) {
  const gguf = engine === "llamacpp";
  const parser = (what: ParserKind, label: string, name: "toolParser" | "reasoningParser") => (
    <Row label={label} name={name}>
      <Pick label={label} value={parserChoice(engine, what, form[name])} onPick={(value) => set({ [name]: value })} options={[
        { value: "auto", label: (model && parserFor(model, engine, what)) ?? "none known", hint: "for this model" }, { value: "none", label: "none" },
        ...parserChoices(engine, what).map((value) => ({ value, label: value })),
      ]} />
    </Row>
  );
  return (
    <div className="pairs tightly">
      <Row label="Engine" name="engine"><EnginePick form={form} kind={kind} gguf={gguf} /></Row>
      <Field label="Port" name="port" width={90} inputMode="numeric" value={form.port} onValue={(port) => set({ port })} />
      <Field label="Environment" name="environment" width={210} value={form.environment} tidy={(text) => plainName(text).toLowerCase()} onValue={(environment) => set({ environment })} />
      <Field label="Name applications ask for" name="servedName" width={210} value={form.servedName} placeholder="after the model" tidy={plainName} onValue={(servedName) => set({ servedName })} />
      <Field label="Model folder" name="modelPath" width={210} value={form.modelPath} tidy={(text) => text.trim()} onValue={(modelPath) => set({ modelPath })} />
      <Row label="API key">
        <Pick label="API key" value={form.keyMode} onPick={(keyMode) => set({ keyMode })}
          options={[{ value: "generate", label: "a new one" }, { value: "own", label: "my own" }, { value: "none", label: "none" }]} />
      </Row>
      {form.keyMode === "own" && <Field label="Your API key" name="ownKey" width={210} type="password" autoComplete="off" value={ownKey} placeholder="8 or more letters" onValue={actions.setOwnKey} />}
      {!gguf && (kind === "text" || kind === "image") && <Row label="Tool calls and thinking"><Link onClick={onMore}>{more ? "Less" : "Change"}</Link></Row>}
      {more && !gguf && (kind === "text" || kind === "image") && (
        <>
          {parser("tool", "Read tool calls as", "toolParser")}
          {parser("reasoning", "Keep thoughts apart as", "reasoningParser")}
          {engine === "sglang" && (
            <Row label="Same answer every time">
              <Pick label="Same answer every time" value={form.deterministic ? "on" : "off"} onPick={(value) => set({ deterministic: value === "on" })} options={[{ value: "off", label: "off" }, { value: "on", label: "on", hint: "slower" }]} />
            </Row>
          )}
        </>
      )}
    </div>
  );
}

export function Files({ files, folder, todo, problem, form, ownKey, kind, model, engine }: {
  /** Null while a setting is wrong; the settings stay, so that it can be corrected. */
  files: Record<string, string> | null; folder: string; todo: string[]; problem: Problem | null; form: Form; ownKey: string; kind: ModelKind; model: ModelInfo | null; engine: Engine;
}) {
  const [shown, setShown] = useState("compose.yaml");
  const [tall, setTall] = useState(false);
  // Closed at first, so that the page fits the screen.
  const [more, setMore] = useState(false);
  const settings = <FileSettings form={form} ownKey={ownKey} kind={kind} model={model} engine={engine} more={more} onMore={() => setMore(!more)} />;
  if (!files) {
    return (
      <div className="view">
        <h2>Review your files</h2>
        {settings}
        {problem && !boxOf(problem) && <Trouble problem={problem} />}
        <p className="note">The files appear again once this is right.</p>
        <Links><Back /></Links>
      </div>
    );
  }
  const text = files[shown] ?? "";
  return (
    <div className="view">
      <h2>Review your files</h2>
      {!tall && settings}
      <div className="flex items-center justify-between gap-5">
        <div role="group" aria-label="Files" className="flex flex-wrap gap-x-5">
          {Object.keys(files).filter((name) => name !== RECORD_FILE).map((name) => <button key={name} type="button" className="tab" aria-pressed={name === shown} onClick={() => setShown(name)}>{name}</button>)}
        </div>
        <span className="flex gap-5">
          <Link onClick={() => setTall(!tall)}>{tall ? "Shrink" : "Expand"}</Link>
          <CopyLink key={shown} text={text} />
        </span>
      </div>
      {/* A new element each time, so that a height set by dragging does not stay. */}
      <pre key={String(tall)} className={`code resize-y ${tall ? "h-[max(240px,calc(100dvh-400px))]" : more ? "h-[max(120px,calc(100dvh-800px))]" : "h-[max(120px,calc(100dvh-690px))]"}`} tabIndex={0} aria-label={shown}>{text}</pre>
      <p className="note text-warn">
        {form.keyMode === "none" ? "No API key: anyone who can reach the port can use the server." : "The key is in .env only."} The server listens on all network interfaces. Nothing starts from this page.
        {todo.length > 0 && ` ${todo.join(" ")}`}
      </p>
      <Links>
        <button type="button" className="go" onClick={() => { save(files, folder); right("run"); }}>Download the files</button>
        <Link onClick={() => right("run")}>Commands</Link>
        <Link onClick={() => right("answer")}>Back</Link>
      </Links>
    </div>
  );
}

export function Run({ steps, open: noKey }: { steps: RunStep[]; open: boolean }) {
  const [at, setAt] = useState(0);
  return (
    <div className="view">
      <h2>Now run it on your server</h2>
      <p className="note">This page cannot start anything. Read the files, then run these in their folder.</p>
      <ol className="border-t border-line">
        {steps.map(({ title, about, commands }, i) => (
          <li key={title} className="border-b border-line">
            <button type="button" className="tab grid w-full grid-cols-[40px_minmax(0,1fr)] items-baseline py-2 text-left" aria-expanded={i === at} onClick={() => setAt(i)}>
              <span className="text-[22px] font-semibold text-accent">{i + 1}</span>
              <span><span className="font-bold">{title}</span>{i === at && <span className="text-sm"> {about}</span>}</span>
            </button>
            <div hidden={i !== at} className="pb-2 pl-10">
              <pre className="code resize-y" style={{ height: `min(${commands.length * 21 + 36}px, max(95px, 100dvh - 720px))` }} tabIndex={0} aria-label={`Commands: ${title}`}>{commands.join("\n")}</pre>
              <CopyLink text={commands.join("\n")} />
            </div>
          </li>
        ))}
      </ol>
      <p className={`note ${noKey ? "text-warn" : ""}`}>
        {noKey ? "There is no API key: anyone who can reach the port can use the server." : <>Your applications send the API key from <b>.env</b> as a Bearer token.</>}
      </p>
      <Links>
        <Link strong onClick={() => right("prove")}>Benchmark it</Link>
        <Link onClick={() => right("files")}>Back to the files</Link>
        <Link onClick={() => actions.ask("run")}>Ask something else</Link>
      </Links>
    </div>
  );
}

interface ProveProps {
  model: ModelInfo | null;
  plan: Plan | null;
  /** The plan without the visitor's own result. */
  before: Plan | null;
  report: string;
  form: Form;
  servedName: string | null;
}

export function Prove({ model, plan, before, report, form, servedName }: ProveProps) {
  const [problem, setProblem] = useState<Problem | null>(null);
  const own = plan?.benchmark?.origin === "yours" ? plan.benchmark : null;
  const expected = before?.fit.fits ? before.expectedRequests.value : null;
  const note = own
      ? own.requests ? `Result loaded. Your measured figure now replaces the estimate.${own.higherFailed ? "" : " Higher loads were not seen to fail, so it may do more."}`
        : `Result loaded. No load you tested reached ${own.minTokensPerSecond} tokens/s with the first token in time.`
    : form.benchmark ? "The result you loaded is for another setup, so it is not used here." : "";

  async function read(file: File | undefined) {
    if (!file || !model || !plan) return;
    try {
      const benchmark = loadResult(await file.text(), model, report, plan, form);
      setProblem(null);
      // The figures must be for the sizes that were tested.
      set({ benchmark, input: String(benchmark.inputTokens), output: String(benchmark.outputTokens) });
    } catch (e) {
      setProblem(keep("reading a benchmark result", e));
    }
  }

  return (
    <div className="view">
      <h2>Prove it on your own server</h2>
      <p className="note">Benchmark the running server, then load the result here. What it measured replaces the estimate.</p>
      <Figures rows={[
        { value: expected ?? "—", text: "at once, what we expect" },
        { value: own ? `${own.requests}${own.requests && !own.higherFailed ? "+" : ""}` : "—", text: "at once, what your server does", from: own ? "measured" : "no result yet", tone: own ? "good" : undefined },
      ]} />
      {problem ? <Trouble problem={problem}><span className="note">That file was not used.</span></Trouble> : note && <p aria-live="polite" className="note">{note}</p>}
      {model && plan && !canBenchmark(plan) ? <p className="note">The benchmark is for models that write text. For embeddings and speech, compare the estimate with your own load.</p>
        : model && plan && servedName ? <BenchmarkBuilder model={model} plan={plan} servedName={servedName} />
        : <p className="note">The benchmark command appears here once a model is checked and can be deployed.</p>}
      <Links>
        <label className={`go focus-within:outline-2 focus-within:outline-offset-2 ${model && plan ? "" : "pointer-events-none opacity-40"}`}>
          Load a result
          <input type="file" accept=".json,.jsonl" className="sr-only" disabled={!model || !plan} aria-label="Benchmark result file"
            onChange={(e) => { void read(e.target.files?.[0]); e.target.value = ""; }} />
        </label>
        {form.benchmark && (
          <>
            <Link onClick={() => save({ [benchmarkName(form.benchmark!)]: JSON.stringify(form.benchmark, null, 2) })}>Save it to share</Link>
            <Link onClick={() => set({ benchmark: null })}>Remove it</Link>
          </>
        )}
        <Back />
      </Links>
    </div>
  );
}

function BenchmarkBuilder({ model, plan, servedName }: { model: ModelInfo; plan: Plan; servedName: string }) {
  const [unit, setUnit] = useState<"tokens" | "letters">("tokens");
  const [typed, setTyped] = useState({ input: "", output: "", requests: "" });
  const usual = benchmarkDefaults(plan);
  const { choices } = presets;
  const size = (text: string, otherwise: number) => (!text.trim() ? otherwise : unit === "letters" ? lettersToTokens(Number(text)) : Number(text));
  const inputTokens = size(typed.input, usual.inputTokens);
  const outputTokens = size(typed.output, usual.outputTokens);
  const requests = typed.requests.trim() ? Number(typed.requests) : usual.requests;
  let command = "";
  let problem: Problem | null = null;
  try {
    if (inputTokens + outputTokens > plan.fit.contextLength) throw new Error(`Prompt and reply together are above the context of ${plan.fit.contextLength} tokens.`);
    command = benchmarkCommand({ engine: plan.fit.engine, model: model.id, servedName, inputTokens, outputTokens, requests });
  } catch (e) {
    problem = problemOf(e);
  }
  const each = unit === "letters" ? 4 : 1;
  const sizes = (list: number[]) => list.map((n) => n * each);
  return (
    <section aria-label="Benchmark command">
      <p className="sentence fine">
        Send random prompts of <Combo label="Prompt size" value={typed.input} usual={usual.inputTokens * each} choices={sizes(choices.inputTokens)} onValue={(input) => setTyped({ ...typed, input })} />{" "}
        and replies of <Combo label="Reply size" value={typed.output} usual={usual.outputTokens * each} choices={sizes(choices.outputTokens)} onValue={(output) => setTyped({ ...typed, output })} />{" "}
        <Pick label="Sizes in" value={unit} onPick={setUnit} options={[{ value: "tokens", label: "tokens" }, { value: "letters", label: "letters", hint: "4 to a token, for English" }]} />,
        up to <Combo label="Requests at once, up to" value={typed.requests} usual={usual.requests} choices={choices.requests} onValue={(requests) => setTyped({ ...typed, requests })} /> at once.
      </p>
      {problem ? <Trouble problem={problem} /> : (
        <>
          <pre className="code h-[max(90px,calc(100dvh-680px))] resize-y" tabIndex={0} aria-label="Command">{command}</pre>
          <div className="flex items-baseline justify-between gap-4">
            <span className="note">Tries {benchmarkLevels(requests).join(", ")} at once. Run it in the deployment's folder; it keeps the GPU busy for some minutes.</span>
            <CopyLink key={command} text={command} />
          </div>
        </>
      )}
    </section>
  );
}
