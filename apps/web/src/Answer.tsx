import { explainPlan, explainSteps, LIMIT_WORDS, REQUEST_WORDS, type Answer as Said, type Fix, type MemoryGuide, type ModelInfo, type Plan, type Problem, type Setting, type Verdict } from "@bring-me-model/core";
import { applyFix, CUSTOM_GPU, engineName, gpus, layoutText, memoryParts, shortGpu, type Form, type GpuRow, type versionsFor } from "./logic.js";
import { sizeText } from "./Question.js";
import { actions } from "./state.js";
import { Trouble } from "./Trouble.js";
import { Figures, Link, Links, type Figure } from "./ui.js";

export const WORD: Record<Verdict, string> = { yes: "Yes", tight: "Tight", no: "No" };
export const toneOf = (verdict: Verdict) => (verdict === "yes" ? "var(--accent)" : "var(--warn)");

const { right } = actions;
export const Back = () => <Link onClick={() => right("answer")}>Back to the answer</Link>;

/** True when fewer requests fit once each fills the context. */
const full = ({ fit, guaranteedRequests, expectedRequests }: Plan) =>
  fit.fits && (fit.kind === "text" || fit.kind === "image") && guaranteedRequests.value < expectedRequests.value;
/** How many of the figures answer the question; the others are with the working. */
const shownFirst = (plan: Plan) => (full(plan) ? 3 : 2);

/** The figures behind an answer, each with where it comes from. */
export function figuresOf(plan: Plan, form: Form): Figure[] {
  const { fit, requirement, benchmark } = plan;
  if (!fit.fits) return [];
  const engine = engineName(fit.engine);
  const things = REQUEST_WORDS[fit.kind];
  const measured = plan.speedBasis === "measured";
  const speed = plan.measuredSpeed;
  const text = fit.kind === "text" || fit.kind === "image";
  return [
    {
      value: `about ${plan.expectedRequests.value}${benchmark && !benchmark.higherFailed ? "+" : ""}`,
      text: text ? `at once, ${form.minSpeed || 20}+ tokens/s each` : `${things} at once`,
      from: `${engine}, ${measured ? "measured" : "estimated"}`, tone: measured ? "good" : "warn",
    },
    ...(full(plan) ? [{ value: `or ${plan.guaranteedRequests.value}`, text: `if every request fills ${sizeText(fit.contextLength)}`, from: "calculated from memory" }] : []),
    { value: `at most ${plan.theoreticalRequests.value}`, text: `the hardware limit, set by ${LIMIT_WORDS[plan.limitedBy]}`, from: "not reached in practice" },
    ...(plan.perSecond ? [{ value: `about ${Math.round(plan.perSecond.expected)}`, text: "texts a second", from: "estimated", tone: "warn" as const }] : []),
    ...(requirement?.activeUsers ? [{ value: requirement.requests, text: `${things} your users need`, from: `${requirement.activeUsers} active at once` }] : []),
    ...(text && speed ? [{ value: `about ${speed < 10 ? speed.toFixed(1) : Math.round(speed)}`, text: "tokens/s each at that load", from: "measured", tone: "good" as const }] : []),
  ];
}

const gib = (n: number) => `${n.toLocaleString("en")} GiB`;

/** GPU memory in one line: to load, for the need, and the most that helps. */
function MemoryLine({ guide: { load, need, most, tooSlow, gpus } }: { guide: MemoryGuide }) {
  const parts = [`${gib(load)} to load`, need !== null && `${gib(need)} for your load`, most !== null && `${gib(most)} is the most that helps`].filter(Boolean);
  return (
    <p className="note">
      <b>GPU memory{gpus > 1 ? " on each" : ""}:</b> {parts.join(" · ")}.
      {tooSlow && " Your load also needs more speed."}
    </p>
  );
}

/** The same figures, explained. */
function MemoryMeaning({ guide: { load, need, most, tooSlow, gpus }, plan }: { guide: MemoryGuide; plan: Plan }) {
  const { fit, requirement, targetSpeed } = plan;
  const gpu = shortGpu(plan.gpuNames[0] ?? "GPU");
  const all = (n: number) => (gpus > 1 ? `${gib(n)} on each of ${gpus} GPUs, ${gib(n * gpus)} in all` : gib(n));
  const writes = fit.kind === "text" || fit.kind === "image";
  return (
    <div>
      <dt className="text-[15px] font-bold">GPU memory</dt>
      <dd className="space-y-1 text-mute">
        <p>To load: {all(load)}. This holds the weights, the engine, and one request that fills the context.</p>
        {need !== null && <p>For your load: {all(need)}. This also holds {requirement!.requests} {REQUEST_WORDS[fit.kind]} at once.</p>}
        <p>{most !== null
          ? `Most that helps: ${all(most)}. With more, the speed of the ${gpu} is the limit${writes ? `: every token reads the weights and all running requests from memory, and each request needs ${targetSpeed} tokens a second` : ""}. A faster GPU can use more.`
          : `No amount helps enough: even one request is slower than you want on the ${gpu}.`}</p>
        {tooSlow && most !== null && <p>Your load needs a faster GPU, more GPUs, or a lower speed for each request.</p>}
      </dd>
    </div>
  );
}

/** The answer to "Will it run?", and what would make it a yes. */
export function Answer({ said, plan, form, files, help, guide }: {
  said: Said; plan: Plan; form: Form; guide: MemoryGuide | null;
  /** Whether files can be made for this answer. */
  files: boolean;
  help: Fix[];
}) {
  const { verdict, title, because } = said;
  const rows = figuresOf(plan, form).slice(0, shownFirst(plan));
  const use = ({ change }: Fix) => {
    if (!change) return;
    if ("model" in change) return actions.left("find");
    const { form: patch, report } = applyFix(form, change);
    actions.show(patch, report);
  };
  return (
    <div className="view gap-4">
      <h2 className="verdict" style={{ color: toneOf(verdict) }}>{WORD[verdict]}.</h2>
      <div aria-live="polite" className="flex flex-col gap-1 break-words text-[17px]">
        <p className={verdict === "yes" ? "" : "font-semibold"}>{title}</p>
        {/* The figures below say the rest of a yes. */}
        {verdict !== "yes" && <p>{because}</p>}
      </div>
      {help.length > 0 && (
        <div>
          <p className="note">What you can do</p>
          <ul className="fixes">
            {help.map((fix) => <li key={fix.text}>{fix.change ? <button type="button" className="link" onClick={() => use(fix)}>{fix.text}</button> : fix.text}</li>)}
          </ul>
        </div>
      )}
      {rows.length > 0 && <Figures rows={rows} />}
      {guide && <MemoryLine guide={guide} />}
      {verdict === "no" && <p className="note">No files are written while the answer is No.</p>}
      <Links>
        {files ? <button type="button" className="go" onClick={() => right("files")}>Get the files</button>
          : <button type="button" className="go" onClick={() => actions.ask("compare")}>Compare GPUs</button>}
        <Link onClick={() => right("settings")}>{plan.fit.engine === "llamacpp" ? "Versions" : "Compare settings"}</Link>
        <Link onClick={() => right("calc")}>See the maths</Link>
      </Links>
    </div>
  );
}

/** The versions of a GGUF model, smallest first. */
export function Versions({ model, rows, problem }: { model: ModelInfo; rows: ReturnType<typeof versionsFor>; problem: Problem | null }) {
  const { original, version: now } = model.gguf!;
  return (
    <div className="view">
      <h2>All versions, smallest first</h2>
      {problem ? <Trouble problem={problem} /> : (
        <div className="rows scroll">
          <div className="tr th" style={VERSIONS}><span>Version</span><span>GB</span><span>About</span><span>Answer</span></div>
          {rows.map(({ version: { name, bytes }, setting }) => (
            <button key={name} type="button" className="tr" style={VERSIONS} aria-current={name === now} title={setting?.answer.because ?? "Another model in the same place. Choose it to check it."}
              onClick={() => actions.show({ gguf: name })}>
              <span className={`truncate ${name === now ? "font-bold" : ""}`}>{name}</span><span>{(bytes / 1e9).toFixed(1)}</span><span>{setting ? expectedText(setting) : "—"}</span>
              <strong style={{ color: setting ? toneOf(setting.answer.verdict) : undefined }}>{setting ? WORD[setting.answer.verdict] : "—"}</strong>
            </button>
          ))}
        </div>
      )}
      <p className="note">A smaller version leaves more room for requests, but its answers can be worse. About: what to plan for at once. Choose a row to use it.</p>
      <Links>{original && <Link onClick={() => actions.nameModel(original)}>Use the original, {original}</Link>}<Back /></Links>
    </div>
  );
}
const VERSIONS = { gridTemplateColumns: "minmax(0,1fr) 60px 60px 56px" };

const COMPARE = { gridTemplateColumns: "minmax(0,1fr) 56px 56px 60px 52px" };
export const expectedText = ({ capacity, plan }: Setting): string => (plan.fit.fits ? String(capacity.expectedRequests) : "—");

export function CompareGpus({ rows, problem, form }: { rows: GpuRow[]; problem: Problem | null; form: Form }) {
  const known = (name: string) => gpus.gpus.some((g) => g.name === name);
  return (
    <div className="view">
      <h2>{form.gpuModel === CUSTOM_GPU ? "Listed GPUs and yours" : "All listed GPUs"}, one model</h2>
      {problem ? <Trouble problem={problem} /> : (
        <div className="rows">
          <div className="tr th" style={COMPARE}><span>GPU</span><span>GB</span><span>GB/s</span><span>About</span><span>Answer</span></div>
          {rows.map(({ gpu, memoryGB, bandwidthGBs, setting, reason }) => {
            const verdict = setting?.answer.verdict ?? "no";
            return (
              <button key={gpu} type="button" className="tr" style={COMPARE} title={reason} onClick={() => actions.show({ gpuModel: known(gpu) ? gpu : CUSTOM_GPU, parallel: "auto" }, "")}>
                <span>{known(gpu) ? shortGpu(gpu) : "Another GPU"}</span><span>{memoryGB}</span><span>{bandwidthGBs}</span><span>{setting ? expectedText(setting) : "—"}</span>
                <strong style={{ color: toneOf(verdict) }}>{WORD[verdict]}</strong>
              </button>
            );
          })}
        </div>
      )}
      <p className="note">
        About: what to plan for at once, on {rows.some((r) => r.setting?.engine === "llamacpp") ? "one" : form.gpuCount} of each GPU. Choose a row to see it in full. {rows.some((r) => r.setting?.plan.speedBasis === "measured")
          ? `Measured on ${rows.filter((r) => r.setting?.plan.speedBasis === "measured").map((r) => shortGpu(r.gpu)).join(", ")}; the rest are estimated.` : "All are estimated."}
      </p>
    </div>
  );
}

const SETTINGS = { gridTemplateColumns: "20px 60px minmax(0,1fr) 56px 60px" };

export function AllSettings({ settings, problem, onUse }: { settings: Setting[]; problem: Problem | null; onUse: (s: Setting) => void }) {
  return (
    <div className="view">
      <h2>All settings, best first</h2>
      {problem ? <Trouble problem={problem} /> : !settings.length ? <p>Check a model first.</p> : (
        <div className="rows scroll">
          <div className="tr th" style={SETTINGS}><span>#</span><span>Engine</span><span>Layout</span><span>About</span><span>Limit</span></div>
          {settings.map((s, i) => (
            <button key={`${s.engine} ${s.plan.fit.tpSize} ${s.plan.fit.dpSize}`} type="button" className="tr" style={SETTINGS} title={s.answer.because} onClick={() => onUse(s)}>
              <span>{i + 1}</span><span>{engineName(s.engine)}</span><span>{layoutText(s.plan)}</span><span>{expectedText(s)}</span>
              <span>{s.plan.fit.fits ? s.capacity.theoreticalRequests : "no fit"}</span>
            </button>
          ))}
        </div>
      )}
      <p className="note">What fits at once. Choose a row to use it. A model split over GPUs is held back, because the traffic between them is not in the estimate.</p>
      <Links>{settings[0] && <Link strong onClick={() => onUse(settings[0]!)}>Use the best</Link>}<Back /></Links>
    </div>
  );
}

const PART = ["var(--accent)", "var(--ctl)", "var(--line)"];

export function Calculation({ plan, model, warnings, form, guide }: { guide: MemoryGuide | null; plan: Plan | null; model: ModelInfo | null; warnings: string[]; form: Form }) {
  if (!plan || !model) return <div className="view"><h2>How it was worked out</h2><p>Check a model first; the working appears here with its own figures.</p><Links><Back /></Links></div>;
  const parts = memoryParts(plan);
  const total = parts.reduce((sum, p) => sum + p.gib, 0);
  const more = figuresOf(plan, form).slice(shownFirst(plan));
  const notes = [...new Set([...warnings, ...plan.notes])];
  return (
    <div className="view">
      <h2>How it was worked out</h2>
      <div className="scroll space-y-4 text-sm" tabIndex={0} aria-label="The working">
        {total > 0 && (
          <div>
            <div className="flex h-5">{parts.map((p, i) => <div key={p.label} style={{ width: `${(p.gib / total) * 100}%`, background: PART[i] }} />)}</div>
            <div className="mt-2 flex flex-wrap gap-x-5 text-[13px]">
              {parts.map((p, i) => (
                <span key={p.label} className="flex items-center gap-2"><i className="inline-block size-2.5" style={{ background: PART[i] }} />{p.label} {p.gib < 10 ? p.gib.toFixed(1) : p.gib.toFixed(0)} GB</span>
              ))}
            </div>
          </div>
        )}
        {more.length > 0 && <Figures rows={more} />}
        <dl className="space-y-2.5">
          {guide && <MemoryMeaning guide={guide} plan={plan} />}
          {explainSteps(plan).map(({ title, text }) => <div key={title}><dt className="text-[15px] font-bold">{title}</dt><dd className="text-mute">{text}</dd></div>)}
        </dl>
        {notes.length > 0 && (
          <details><summary>Good to know</summary><ul className="list-disc space-y-1.5 pb-2 pl-4">{notes.map((line) => <li key={line}>{line}</li>)}</ul></details>
        )}
        <details>
          <summary>Show the maths</summary>
          <dl className="space-y-3">
            {explainPlan(plan, model).map((item) => (
              <div key={item.name}>
                <dt className="font-bold">{item.name}: {item.value.toLocaleString("en")} {item.unit}</dt>
                <dd className="text-xs text-mute">
                  <code className="block break-words">{item.formula}</code>
                  {Object.entries(item.inputs).map(([name, value]) => `${name} = ${Number(value.toFixed(3))}`).join(", ")}. {item.source}
                </dd>
              </div>
            ))}
          </dl>
        </details>
      </div>
      <Links><Back /><Link onClick={() => right("figures")}>What the figures mean</Link></Links>
    </div>
  );
}

const MEANINGS = [
  ["About", "What to plan for: how much a real server should hold at once, at the speed you ask for."],
  ["At most", "The hardware limit: the most that memory, memory speed and processing power allow. Servers do not reach it in practice."],
  ["Most that helps", "GPU memory above this serves no more requests, because the GPU's speed is then the limit. It depends on the GPU, so a faster one can use more."],
  ["Measured", "Seen in a benchmark of exactly this setup."],
  ["Estimated", "Each hardware limit, scaled by how far real tests got; the lowest counts: Qwen2.5-7B on one L40S for text and images, one or two models for embeddings."],
  ["Yes", "Your load is within the “about” figure."],
  ["Tight", "Your load is above “about” but not above “at most”. Replies may slow down."],
  ["No", "The model cannot run, or the load is above the “at most” figure."],
  ["Tokens in and out", "The size of a typical request. This decides how many fit. The context is only the longest request allowed, so changing it alone does not change the count."],
];
export const Meanings = () => (
  <div className="view">
    <h2>What the figures mean</h2>
    <dl className="scroll space-y-2 text-sm">{MEANINGS.map(([word, text]) => <div key={word}><dt className="font-bold">{word}</dt><dd className="text-mute">{text}</dd></div>)}</dl>
    <Links><Back /></Links>
  </div>
);
