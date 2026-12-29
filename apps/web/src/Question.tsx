import { contextChoices, PRESET_COUNTS, REQUEST_WORDS, type Fit, type GgufModel, type ModelInfo, type ModelKind } from "@bring-me-model/core";
import type { ReactNode } from "react";
import { CUSTOM_GPU, engineName, gpus, pickContext, pickUseCase, presets, shortGpu, USE_CASES, useCaseOf, usual, type Chosen, type Form, type Question } from "./logic.js";
import { actions } from "./state.js";
import { Combo, Link, Pick, WrongNote } from "./ui.js";

export const sizeText = (tokens: number) => (tokens % 1024 === 0 ? `${tokens / 1024}K` : String(tokens));

export interface AskProps {
  form: Form;
  /** The probe report in use, if any. */
  report: string;
  kind: ModelKind;
}
const { setForm: set } = actions;

/** What fewer bits mean for the model named; null when its weights are used as published. */
export function weightsNote({ model }: Chosen, fit: Fit | undefined): string | null {
  if (!model.quantizeTo) return null;
  return fit?.quantized?.copyMiB
    ? "The full weights do not fit while SGLang loads, so an 8-bit copy of this model is made on your server first, once. Check the answers before you rely on them."
    : fit?.quantized?.byEngine
    ? "The engine makes the 8-bit weights each time it starts, so loading takes longer. Check the answers before you rely on them."
    : "This is a calculation only: the engines cannot make these weights while loading, so there are no files for it.";
}

/** Always two lines high, so a long name never moves what is below it. */
const Model = ({ value }: { value: string }) => (
  <textarea className={`model ${value.length > 64 ? "long" : ""}`} aria-label="Model on Hugging Face" title={value} value={value} rows={value.length > 64 ? 3 : value.length > 32 ? 2 : 1} placeholder="owner/name"
    spellCheck={false} autoCapitalize="off" autoComplete="off" onChange={(e) => actions.nameModel(e.target.value.replace(/\n/g, ""))}
    onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); e.currentTarget.form?.requestSubmit(); } }} />
);

export function BitsPick({ form, chosen }: { form: Form; chosen: Chosen | null }) {
  if (chosen?.model.gguf) return <VersionPick gguf={chosen.model.gguf} />;
  const only = Boolean(chosen && !chosen.others);
  // Without a model yet, or with one that is refused, the word shows what was picked.
  const now = chosen ? (chosen.bits === null ? null : String(chosen.bits)) : form.weights || "16";
  return (
    <Pick label="Weights" value={now} shown={now === null ? "its own format" : undefined}
      options={(["16", "8", "4"] as const).map((bits) => ({
        value: bits as string, label: `${bits}-bit`, disabled: only && now !== bits,
        hint: { 16: "full weights", 8: "half the size", 4: "a quarter" }[bits],
        title: only ? "This model is already quantized, and is used as it is published" : bits === "16" ? undefined : "Serves more requests, but answers can be worse",
      }))}
      onPick={(weights) => set({ weights: weights as Form["weights"] })} />
  );
}

const VersionPick = ({ gguf }: { gguf: GgufModel }) => (
  <Pick label="Version" value={gguf.version} onPick={(version) => set({ gguf: version })}
    options={gguf.versions.map(({ name, bytes }) => ({ value: name, label: name, hint: `${(bytes / 1e9).toFixed(1)} GB` }))} />
);

/** The load: a number, and what it counts. */
function Load({ form, kind }: Pick<AskProps, "form" | "kind">) {
  const { choices } = presets;
  const things = REQUEST_WORDS[kind];
  return (
    <>
      {form.needBy === "users"
        ? <Combo label="Users" value={form.users} choices={choices.users} onValue={(users) => set({ users })} />
        : <Combo label={`${things} at once`} value={form.requests} choices={choices.requests} onValue={(requests) => set({ requests })} />}
      <Pick label="Count by" value={form.needBy} onPick={(needBy) => set({ needBy })}
        options={[{ value: "requests", label: `${things} at once` }, { value: "users", label: "users" }]} />
    </>
  );
}

function UseCase({ form }: { form: Form }) {
  return (
    <Pick label="Use case" value={useCaseOf(form)} shown={useCaseOf(form) ? undefined : "your own"} onPick={(name) => set(pickUseCase(form, name))}
      options={Object.entries(presets.workloads).map(([name, { inputTokens, outputTokens }]) => ({
        value: name, label: USE_CASES[name] ?? name, hint: `${inputTokens} in, ${outputTokens} out`,
      }))} />
  );
}

const Count = ({ form }: { form: Form }) => (
  <Pick label="Number of GPUs" value={form.gpuCount} onPick={(gpuCount) => set({ gpuCount })} options={PRESET_COUNTS.map((n) => ({ value: String(n), label: String(n) }))} />
);

function Machine({ form, report }: Pick<AskProps, "form" | "report">) {
  return (
    <>
      {!report && <><Count form={form} /><span className="text-mute">×</span></>}
      <Pick label="GPU" value={report ? "server" : form.gpuModel}
        options={[
          ...(report ? [{ value: "server", label: "my server", hint: "from its report" }] : []),
          ...gpus.gpus.map((g) => ({ value: g.name, label: shortGpu(g.name), hint: `${g.memoryGB} GB` })),
          { value: CUSTOM_GPU, label: "Another GPU", hint: "your own" },
        ]}
        onPick={(gpuModel) => {
          if (gpuModel === "server") return;
          actions.setReport("");
          set({ gpuModel, ...(gpuModel === CUSTOM_GPU ? { gpuName: form.gpuName || "my GPU", gpuMemory: form.gpuMemory || "48", gpuBandwidth: form.gpuBandwidth || "864" } : {}) });
          // Its memory and speed are asked for there.
          if (gpuModel === CUSTOM_GPU) actions.left("options");
        }} />
    </>
  );
}

/** What is taken as given: a name and a value each. */
export function assumed({ form, report, kind }: AskProps, bits: string, used: number | undefined, gguf = false): [string, string][] {
  const normal = usual(kind);
  const users = form.needBy === "users";
  const context = Number(form.context) || used;
  const input = `${form.input || normal.input} tokens`;
  const images = form.images || String(normal.images);
  return [
    ["Input", kind === "speech" ? `${form.audioSeconds || normal.audioSeconds} seconds` : kind === "image" ? `${images} image${images === "1" ? "" : "s"}, ${input}` : input],
    ...(kind === "text" || kind === "image" ? [["Reply", `${form.output || normal.output} tokens`]] : []),
    ...(users ? [["Per user", `${form.rate || normal.rate} / min`]] : []),
    ...(gguf ? [] : [["Precision", bits]]),
    ["Engine", gguf ? engineName("llamacpp") : form.engine === "best" ? "Best" : engineName(form.engine)],
    ...(context && kind !== "speech" ? [["Context", sizeText(context)]] : []),
    ...(!gguf && (form.fp8 || !users) ? [["Cache", form.fp8 ? "8-bit" : "16-bit"]] : []),
    ...(!report && form.gpuModel === CUSTOM_GPU ? [["Your GPU", `${form.gpuMemory || "?"} GB, ${form.gpuBandwidth || "?"} GB/s`]] : []),
    ...(form.parallel === "auto" || gguf ? [] : [["Several GPUs", form.parallel]]),
  ] as [string, string][];
}

const Line = ({ label, name, tall, children }: { label: string; name?: string; tall?: boolean; children: ReactNode }) => (
  <div className={`ask-row ${tall ? "tall" : ""}`}><span className="k">{label}</span><div className="v">{children}<WrongNote name={name} /></div></div>
);

export function Ask({ question, modelId, chosen, used, note, ...props }: AskProps & {
  question: Question; modelId: string; chosen: Chosen | null;
  /** Context the plan uses. */
  used: number | undefined;
  note: string | null;
}) {
  const { form, kind } = props;
  const gguf = chosen?.model.gguf;
  const bits = gguf ? gguf.version : chosen ? (chosen.bits === null ? "its own format" : `${chosen.bits}-bit`) : `${form.weights || 16}-bit`;
  const run = question === "run";
  const users = form.needBy === "users";
  return (
    <form onSubmit={(e) => {
      e.preventDefault();
      actions.answer();
      // In a narrow window the answer is below the question.
      document.getElementById("answer")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }}>
      <div role="group" aria-label="What do you want to know" className="flex flex-wrap gap-x-5">
        {([["run", "Will it run?"], ["compare", "Compare GPUs"]] as const).map(([key, label]) => (
          <button key={key} type="button" className="tab" aria-pressed={key === question} onClick={() => actions.ask(key)}>{label}</button>
        ))}
      </div>
      <h1 className="sr-only">{run ? "Will it run?" : "Compare GPUs"}</h1>
      <div className={`ask-rows ${[users, !run, gguf].filter(Boolean).length > 1 ? "many" : ""}`}>
        <Line label="Model" tall><Model value={modelId} /></Line>
        {gguf && <Line label="Version"><VersionPick gguf={gguf} /></Line>}
        <Line label="Hardware">{run ? <Machine {...props} /> : <><Count form={form} /> of each GPU</>}</Line>
        <Line label="Load" name="requests users"><Load form={form} kind={kind} /></Line>
        {users && (
          <Line label="Active" name="activeShare">
            <Combo label="Percent of users active at the busiest time" value={form.activeShare} choices={presets.choices.activeShare} max={100} onValue={(activeShare) => set({ activeShare })} />
            % of users
          </Line>
        )}
        {kind === "text" && <Line label="Use case"><UseCase form={form} /></Line>}
        {!run && kind !== "speech" && <Line label="Context" name="context"><ContextPick form={form} model={chosen?.model ?? null} used={used} onPick={(tokens) => set(pickContext(form, tokens))} /></Line>}
      </div>
      <div className="assumed">
        <div className="head"><span>Assumed</span><Link onClick={() => actions.left("options")}>Change</Link></div>
        <dl>
          {assumed(props, bits, used, Boolean(gguf)).filter(([name]) => run || name !== "Context").map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}
        </dl>
      </div>
      <div className="ask-row act">
        <span />
        <div className="v">
          <button className="go">Ask</button>
          <Link onClick={() => actions.left("find")}>Find a model</Link>
        </div>
      </div>
      {note && <p className="note">{note}</p>}
    </form>
  );
}

export function EnginePick({ form, kind, gguf }: Pick<AskProps, "form" | "kind"> & { gguf: boolean }) {
  if (gguf) return <span title="The only engine here that serves GGUF files">{engineName("llamacpp")}</span>;
  const speech = kind === "speech" ? { disabled: true, title: "Its image cannot read audio" } : {};
  return (
    <Pick label="Engine" value={form.engine}
      options={[{ value: "sglang", label: "SGLang" }, { value: "vllm", label: "vLLM", ...speech }, { value: "best", label: "Best", hint: "whichever serves more" }]}
      // An 8-bit cache does not work with SGLang.
      onPick={(engine) => set({ engine, ...(engine === "sglang" ? { fp8: false } : {}) })} />
  );
}

export function ContextPick({ form, model, used, onPick }: { form: Form; model: ModelInfo | null; used: number | undefined; onPick: (tokens: number) => void }) {
  const choices = model ? contextChoices(model, presets) : presets.contextTokens.map((tokens) => ({ tokens, enabled: true }));
  const allowed = choices.filter((c) => c.enabled).map((c) => c.tokens);
  return (
    <Combo label="Context" value={form.context} usual={used ?? 32768} choices={allowed} name={sizeText} max={model ? Math.max(...allowed) : undefined}
      // A length from the list makes room for itself; one being typed is not complete yet.
      onValue={(text) => (allowed.includes(Number(text)) ? onPick(Number(text)) : set({ context: text }))} />
  );
}

