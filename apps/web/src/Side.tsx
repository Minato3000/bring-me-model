import { lettersToTokens, parseSpecs, problemOf, promptTokens, searchModels, type ModelInfo, type ModelKind, Problem, type PromptDesign, type FoundModel } from "@bring-me-model/core";
import { useEffect, useMemo, useState } from "react";
import probeScript from "../../../probe/probe.sh?raw";
import { Trouble } from "./Trouble.js";
import { keep } from "./log.js";
import { copy, save } from "./host.js";
import { CUSTOM_GPU, pickContext, presets, shortGpu, sizeHardware, usual, type Chosen, type Form } from "./logic.js";
import { BitsPick, ContextPick, EnginePick, type AskProps } from "./Question.js";
import { encodePlan, keepPlans, planLink, readPlan, savedPlans, type PlanInputs } from "./share.js";
import { actions } from "./state.js";
import { Combo, Field, Link, Links, Pick, Row } from "./ui.js";

const { setForm: set, left } = actions;
const back = () => left("ask");

type Tab = "request" | "engine" | "access";
const TABS: [Tab, string][] = [["request", "Request"], ["engine", "Engine"], ["access", "Server and access"]];

/** Everything behind the question, one setting on a line. */
export function Options({ form, report, kind, model, chosen, used, token, wrong }: AskProps & {
  /** The box to look at, when one is wrong. */
  wrong: string | null;
  model: ModelInfo | null; chosen: Chosen | null; used: number | undefined; token: string;
}) {
  const [tab, setTab] = useState<Tab>(wrong === "token" ? "access" : ["context", "firstToken", "minSpeed"].includes(wrong ?? "") ? "engine" : "request");
  const { choices } = presets;
  const normal = usual(kind);
  const gguf = Boolean(model?.gguf);
  return (
    <div className="view">
      <h2>Change the details</h2>
      <div role="group" aria-label="Details" className="flex flex-wrap gap-x-5">
        {TABS.map(([key, label]) => <button key={key} type="button" className="tab" aria-pressed={key === tab} onClick={() => setTab(key)}>{label}</button>)}
      </div>
      {tab === "request" && (
        <div className="pairs">
          {!report && form.gpuModel === CUSTOM_GPU && (
            <>
              <Field label="GPU memory, GB" name="gpuMemory" width={90} inputMode="decimal" value={form.gpuMemory} onValue={(gpuMemory) => set({ gpuMemory })} />
              <Field label="GPU memory speed, GB/s" name="gpuBandwidth" width={90} inputMode="decimal" value={form.gpuBandwidth} onValue={(gpuBandwidth) => set({ gpuBandwidth })} />
            </>
          )}
          <Row label={gguf ? "Version" : "Weights"}><BitsPick form={form} chosen={chosen} /></Row>
          {form.needBy === "users" && <Field label="Requests a minute from each user" name="rate" width={90} inputMode="decimal" value={form.rate} placeholder={String(normal.rate)} onValue={(rate) => set({ rate })} />}
          {kind === "image" && <Row label="Images in each request" name="images"><Combo label="Images in each request" value={form.images} usual={normal.images} choices={choices.images} onValue={(images) => set({ images })} /></Row>}
          {kind === "speech" && <Row label="Seconds in each recording" name="audioSeconds"><Combo label="Seconds in each recording" value={form.audioSeconds} usual={normal.audioSeconds} choices={choices.audioSeconds} onValue={(audioSeconds) => set({ audioSeconds })} /></Row>}
          {kind === "embedding" && <Row label="Tokens in each text" name="input"><Combo label="Tokens in each text" value={form.input} usual={normal.input} choices={choices.embeddingTokens} onValue={(input) => set({ input })} /></Row>}
          {(kind === "text" || kind === "image") && (
            <>
              <Row label="Tokens in, typical request" name="input"><Combo label="Prompt tokens of a typical request" value={form.input} usual={normal.input} choices={choices.inputTokens} onValue={(input) => set({ input })} /></Row>
              <Row label="Tokens out, typical reply" name="output"><Combo label="Reply tokens of a typical request" value={form.output} usual={normal.output} choices={choices.outputTokens} onValue={(output) => set({ output })} /></Row>
            </>
          )}
          {kind === "text" && <Row label="Not sure of the sizes?"><Link onClick={() => left("size")}>Work them out</Link></Row>}
        </div>
      )}
      {tab === "engine" && (
        <div className="pairs">
          <Row label="Engine"><EnginePick form={form} kind={kind} gguf={gguf} /></Row>
          {kind !== "speech" && <Row label="Longest request allowed (context)" name="context"><ContextPick form={form} model={model} used={used} onPick={(tokens) => set(pickContext(form, tokens))} /></Row>}
          {!gguf && <Row label="Cache">
            <Pick label="Cache" value={form.fp8 ? "8" : "16"} onPick={(bits) => set(bits === "8" ? { fp8: true, engine: "vllm" } : { fp8: false })}
              options={[{ value: "16", label: "16-bit" }, { value: "8", label: "8-bit", hint: "twice the room, vLLM only", title: "Check the answers: its effect on quality is not measured" }]} />
          </Row>}
          {!gguf && <Row label="Use of several GPUs">
            <Pick label="Parallel" value={form.parallel} onPick={(parallel) => set({ parallel })}
              options={[
                { value: "auto", label: "auto", hint: "serves the most" }, { value: "tensor", label: "tensor", hint: "one copy over all GPUs" },
                { value: "data", label: "data", hint: "a copy on each GPU" }, { value: "both", label: "both", hint: "several split copies" },
              ]} />
          </Row>}
          {kind !== "embedding" && (
            <>
              <Field label="Start replying within, seconds" name="firstToken" width={90} inputMode="decimal" value={form.firstToken} onValue={(firstToken) => set({ firstToken })} />
              <Field label="Slowest speed allowed, tokens/s" name="minSpeed" width={90} inputMode="decimal" value={form.minSpeed} placeholder="20" onValue={(minSpeed) => set({ minSpeed })} />
            </>
          )}
        </div>
      )}
      {tab === "access" && (
        <>
          <div className="pairs">
            <Row label="My own server"><Link onClick={() => left("server")}>{report ? "Change the report" : "Paste a probe report"}</Link></Row>
            {model && <Row label="Planning for more people"><Link onClick={() => left("scale")}>GPUs and servers needed</Link></Row>}
            <Row label="A benchmark result"><Link onClick={() => actions.right("prove")}>{form.benchmark ? "Change or remove it" : "Make or load one"}</Link></Row>
            <Field label="Key for gated models" width={210} type="password" autoComplete="off" aria-label="Hugging Face key" value={token} placeholder="Hugging Face key" onValue={actions.setToken} />
          </div>
          <p className="note text-warn">
            This page is plain HTTP: don't enter a key on a network you don't trust. It is not stored, and sent only to huggingface.co.
          </p>
        </>
      )}
      <Links><button type="button" className="go" onClick={back}>Done</button></Links>
    </div>
  );
}

type SearchKind = ModelKind | "all";
const KINDS: { value: SearchKind; label: string }[] = [
  { value: "all", label: "all" }, { value: "text", label: "text" }, { value: "image", label: "image" }, { value: "embedding", label: "embedding" }, { value: "speech", label: "speech" },
];

/** Searches Hugging Face by name, over every kind of model unless one is chosen. */
export function FindModel({ token, start }: { token: string; start: string }) {
  const [query, setQuery] = useState(start);
  const [kind, setKind] = useState<SearchKind>("all");
  const [turn, setTurn] = useState(0);
  const [found, setFound] = useState<{ hits: FoundModel[]; problem: Problem | null } | null>(null);
  useEffect(() => {
    setFound(null);
    if (query.trim().length < 2) return;
    let current = true;
    const timer = setTimeout(async () => {
      try {
        const hits = await searchModels(query, { kind: kind === "all" ? undefined : kind, token: token.trim() || undefined });
        if (current) setFound({ hits, problem: null });
      } catch (error) {
        if (current) setFound({ hits: [], problem: keep("searching", error) });
      }
    }, 400);
    return () => { current = false; clearTimeout(timer); };
  }, [query, kind, token, turn]);
  const pick = (id: string) => { actions.nameModel(id); actions.ask("run"); };
  return (
    <div className="view">
      <h2>Find <Pick label="Kind of model" value={kind} options={KINDS} onPick={setKind} /> models</h2>
      <input className="line w-full" type="search" aria-label="Search Hugging Face" placeholder="Search Hugging Face by name" autoFocus value={query} onChange={(e) => setQuery(e.target.value)} />
      <p className="note" aria-live="polite">
        {found?.problem ? "" : (found ? (found.hits.length ? "Models that can run here come first, then by downloads. Downloads say nothing about quality." : "No model has that in its name. Check the spelling, or type a shorter part of it.") : query.trim().length < 2 ? "Type a name, or a part of one." : "Searching…")}
      </p>
      {found?.problem && <Trouble problem={found.problem}><Link strong onClick={() => setTurn(turn + 1)}>Try again</Link></Trouble>}
      {found && found.hits.length > 0 && (
        <div className="rows scroll">
          {found.hits.map((hit) => (
            <button key={hit.id} type="button" className="tr min-h-10" style={{ gridTemplateColumns: "minmax(0,1fr) auto 44px" }} onClick={() => pick(hit.id)}>
              <span className={`truncate ${hit.use === "yes" ? "font-semibold" : "text-mute"}`} title={hit.id}>{hit.id}</span>
              <span className={`from ${hit.use === "yes" ? "good" : "warn"}`}>{hit.what}{hit.gated && ", needs a key"}</span>
              <span className="from text-right" title={`${hit.downloads.toLocaleString("en")} downloads`}>{Intl.NumberFormat("en", { notation: "compact" }).format(hit.downloads)}</span>
            </button>
          ))}
        </div>
      )}
      <Links><Link onClick={back}>Back to the question</Link></Links>
    </div>
  );
}

export function ReadServer({ report }: { report: string }) {
  const [text, setText] = useState(report);
  const [problem, setProblem] = useState<Problem | null>(null);
  function use(value: string) {
    try {
      if (!parseSpecs(value).gpus.length) throw new Problem("INPUT", "The report lists no NVIDIA GPU.", { why: "Bring Me Model plans for NVIDIA GPUs.", next: "Run probe.sh on the server that has them, and check that nvidia-smi works there." });
      actions.show({}, value);
    } catch (e) {
      setProblem(keep("reading a report", e));
    }
  }
  return (
    <div className="view">
      <h2>Read my server</h2>
      <p className="note">A browser cannot read your GPUs. Run this on the server, then paste what it prints. It only reads, and sends nothing.</p>
      <div className="pair border-t"><code className="font-mono">sh probe.sh</code><Link onClick={() => save({ "probe.sh": probeScript })}>Download probe.sh</Link></div>
      <textarea className="line w-full resize-none font-mono text-[13px]" rows={7} aria-label="Probe report" placeholder="Paste the probe report here" value={text} onChange={(e) => setText(e.target.value)} />
      {problem && <Trouble problem={problem} />}
      <Links>
        <button type="button" className="go" disabled={!text.trim()} onClick={() => use(text.trim())}>Use this server</button>
        {report && <Link onClick={() => { actions.setReport(""); back(); }}>Stop using it</Link>}
        <Link onClick={() => left("options")}>Back</Link>
      </Links>
    </div>
  );
}

const SIZING = { gridTemplateColumns: "minmax(0,1fr) 76px 92px 92px" };

/** How much hardware a number of people needs. It changes nothing in the question. */
export function Scale({ model, form }: { model: ModelInfo | null; form: Form }) {
  const [need, setNeed] = useState({ needBy: "users" as Form["needBy"], users: form.users || "500", activeShare: form.activeShare || "20", requests: form.requests || "50" });
  const change = (patch: Partial<typeof need>) => setNeed({ ...need, ...patch });
  const { choices } = presets;
  const people = need.needBy === "users";
  const { result, problem } = useMemo(() => {
    if (!model) return { result: null, problem: null };
    try {
      return { result: sizeHardware(model, form, { ...need, users: need.users || "500", activeShare: need.activeShare || "20", requests: need.requests || "50" }), problem: null };
    } catch (e) {
      return { result: null, problem: problemOf(e) };
    }
  }, [model, form, need]);
  return (
    <div className="view">
      <h2>GPUs and servers needed</h2>
      <div className="pairs">
        <Row label="I know the number of">
          <Pick label="Count" value={need.needBy} onPick={(needBy) => change({ needBy })} options={[{ value: "users", label: "people" }, { value: "requests", label: "requests at once" }]} />
        </Row>
        {people ? (
          <>
            <Row label="People"><Combo label="People" value={need.users} usual={500} choices={choices.users} onValue={(users) => change({ users })} /></Row>
            <Row label="Active at the busiest time, %"><Combo label="Active share" value={need.activeShare} usual={20} choices={choices.activeShare} onValue={(activeShare) => change({ activeShare })} /></Row>
          </>
        ) : <Row label="Requests at once"><Combo label="Requests at once" value={need.requests} usual={50} choices={choices.requests} onValue={(requests) => change({ requests })} /></Row>}
      </div>
      {problem && <Trouble problem={problem} />}
      {result && (
        <>
          <div className="rows scroll">
            <div className="tr th" style={SIZING}><span>GPU</span><span>Servers</span><span>GPUs in each</span><span>GPUs in all</span></div>
            {result.options.map(({ gpu, gpusPerServer, servers }) => (
              <div key={gpu} className="tr" style={SIZING} title={`At the very least ${servers!.atLeast} server(s), if everything reaches the hardware's limit`}>
                <span className="font-semibold">{shortGpu(gpu)}</span><span>{servers!.expected}</span><span>{gpusPerServer}</span><span>{servers!.expected * gpusPerServer}</span>
              </div>
            ))}
          </div>
          {result.rejected.length > 0 && <p className="note">Cannot run it: {result.rejected.map((r) => shortGpu(r.gpu)).join(", ")}.</p>}
          <p className="note">Estimates for {model!.id}, fewest GPUs first. Several servers assume that the load is shared evenly. Prices are not considered.</p>
        </>
      )}
      <Links><Link onClick={() => left("options")}>Back</Link></Links>
    </div>
  );
}

type Kind = PromptDesign["kind"];
/** Parts of a prompt in tokens; those marked count are numbers of things. */
const PARTS: Record<Kind, [key: string, label: string, count?: "count"][]> = {
  chat: [["system", "System prompt"], ["question", "Each question"], ["turn", "Turns so far", "count"]],
  rag: [["system", "System prompt"], ["chunks", "Passages", "count"], ["chunkSize", "Each passage"], ["history", "History"], ["question", "Question"]],
  agent: [["system", "System prompt"], ["tools", "Tool descriptions"], ["task", "Task"], ["call", "Each tool call"], ["result", "Each tool result"], ["step", "Steps so far", "count"]],
};

/** Works out the prompt size from how an application is built; parts left empty count as nothing. */
export function PromptSize({ form }: { form: Form }) {
  const [kind, setKind] = useState<Kind>("chat");
  const [unit, setUnit] = useState<"tokens" | "letters">("tokens");
  const [values, setValues] = useState<Record<string, string>>({ reply: form.output || "500", rate: form.rate || "1" });
  const tokens = (text: string | undefined) => (unit === "letters" ? lettersToTokens(Number(text || 0)) : Number(text || 0));
  // The reply was filled in as tokens; it is read in the chosen unit once changed.
  const [replyTyped, setReplyTyped] = useState(false);
  const reply = replyTyped ? tokens(values.reply) : Number(values.reply);
  let input = 0;
  let error = "";
  try {
    const parts = Object.fromEntries(PARTS[kind].map(([key, , count]) => [key, count ? Number(values[key] || 0) : tokens(values[key])]));
    input = promptTokens({ kind, ...parts, ...(kind === "chat" ? { reply } : {}) } as PromptDesign);
  } catch {
    error = "Every part must be a whole number. Leave a part empty if there is none.";
  }
  const ready = !error && input > 0 && Number.isInteger(reply) && reply > 1 && Number(values.rate) > 0;
  const part = (key: string, label: string) => (
    <Field key={key} label={label} inputMode="numeric" width={90} value={values[key] ?? ""} placeholder="0"
      onValue={(value) => { if (key === "reply") setReplyTyped(true); setValues({ ...values, [key]: value }); }} />
  );
  return (
    <div className="view">
      <h2>Build my prompt size</h2>
      <p className="sentence small">
        I am building <Pick label="Application" value={kind} onPick={setKind} options={[{ value: "chat", label: "a chat" }, { value: "rag", label: "a RAG app" }, { value: "agent", label: "an agent" }]} />,
        counted in <Pick label="Sizes in" value={unit} onPick={setUnit} options={[{ value: "tokens", label: "tokens" }, { value: "letters", label: "letters" }]} />.
      </p>
      <div className="pairs">
        {PARTS[kind].map(([key, label]) => part(key, label))}
        {part("reply", "Reply")}
        {part("rate", "Requests a minute, one user")}
      </div>
      {unit === "letters" && <p className="note">Letters are taken as 4 to a token. That suits English; other languages can differ a lot.</p>}
      <p aria-live="polite"><strong className="text-[22px] font-semibold">{ready ? (input + reply).toLocaleString("en") : "—"}</strong> tokens per request{ready && `: ${input} in, ${reply} out`}</p>
      {error && <p role="alert" className="text-warn">{error}</p>}
      <Links>
        <button type="button" className="go" disabled={!ready} onClick={() => { set({ input: String(input), output: String(reply), rate: values.rate! }); back(); }}>Use this size</button>
        <Link onClick={() => left("options")}>Back</Link>
      </Links>
    </div>
  );
}

/** Keeps a plan in this browser, or passes it on. A link holds the plan itself, so nothing is sent to a server. */
export function Share({ inputs, name }: { inputs: PlanInputs; name: string }) {
  const [plans, setPlans] = useState(savedPlans);
  const [said, setSaid] = useState("");
  const [pasted, setPasted] = useState("");
  const [problem, setProblem] = useState<Problem | null>(null);
  const link = planLink(inputs, globalThis.location?.href ?? "");
  const store = (next: typeof plans, words: string) => {
    try {
      keepPlans(next);
      setPlans(next);
      setSaid(words);
    } catch {
      setSaid("This browser did not allow saving. Copy the link instead.");
    }
  };
  const open = (text: string) => {
    try {
      actions.openPlan(readPlan(text));
    } catch (e) {
      setProblem(keep("opening a plan", e));
    }
  };
  return (
    <div className="view">
      <h2>Save or share this plan</h2>
      {!inputs.modelId ? <p>Name a model first; then this plan can be saved or shared.</p> : (
        <>
          <p className="break-words font-semibold">{name}</p>
          <input className="line w-full" readOnly aria-label="Plan link" value={link} onFocus={(e) => e.target.select()} />
          <p className="note">
            It holds your choices{inputs.report && ", your server's report"}{inputs.form.benchmark && ", the benchmark you loaded"}. It never holds an API key or a Hugging Face key.
          </p>
          <Links>
            <button type="button" className="go" onClick={async () => setSaid((await copy(link)) ? "Copied." : "Select the text above to copy it.")}>Copy link</button>
            <Link onClick={() => store([{ name, code: encodePlan(inputs) }, ...plans.filter((p) => p.name !== name)], "Saved.")}>Save here</Link>
            <span aria-live="polite">{said}</span>
          </Links>
        </>
      )}
      <h3 className="font-bold">Saved in this browser</h3>
      {plans.length ? (
        <div className="rows max-h-40 overflow-auto">
          {plans.map((plan) => (
            <div key={plan.name} className="tr" style={{ gridTemplateColumns: "minmax(0,1fr) auto" }}>
              <button type="button" className="truncate text-left hover:text-accent" title={plan.name} onClick={() => open(plan.code)}>{plan.name}</button>
              <Link onClick={() => store(plans.filter((p) => p.name !== plan.name), "Removed.")}>Remove</Link>
            </div>
          ))}
        </div>
      ) : <p className="note">Nothing yet.</p>}
      <form className="flex items-center gap-4" onSubmit={(e) => { e.preventDefault(); open(pasted); }}>
        <input className="line flex-1" aria-label="Open a plan link" placeholder="Paste a plan link to open it" value={pasted} onChange={(e) => setPasted(e.target.value)} />
        <button className="link" disabled={!pasted.trim()}>Open</button>
      </form>
      {problem && <Trouble problem={problem} />}
      <Links><Link onClick={back}>Back to the question</Link></Links>
    </div>
  );
}
