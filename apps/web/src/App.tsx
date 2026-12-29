import { answer, canGenerate, kindOf, Problem, problemOf, REQUEST_WORDS, weightsAlone, worthTelling, type Plan, type Setting } from "@bring-me-model/core";
import { useEffect, useMemo } from "react";
import { AllSettings, Answer, Calculation, CompareGpus, Meanings, Versions } from "./Answer.js";
import flow from "./assets/beam-flow.webp";
import logo from "./assets/logo.png";
import { Blocked, Files, Prove, Run } from "./Files.js";
import { RaiseIssue } from "./Issue.js";
import { KeyPopup } from "./Locked.js";
import { boxOf, compareGpus, engineName, fixesFor, memoryFor, gpuTable, machineSpecs, makeFiles, makePlan, SAMPLE_MODEL, settingsFor, shortGpu, versionsFor } from "./logic.js";
import { Ask, weightsNote } from "./Question.js";
import { FindModel, Options, PromptSize, ReadServer, Scale, Share } from "./Side.js";
import type { PlanInputs } from "./share.js";
import { actions, useApp } from "./state.js";
import { NoAnswer, wordFor } from "./Trouble.js";
import { Link, Links, Wrong } from "./ui.js";

/** The boxes of the question itself; the others are under the options. */
const ASKED = ["requests", "users", "activeShare", "context"];

export function App() {
  const { question, left, right, mode, modelId, form, report, reading, linkError, token, ownKey, newKey } = useApp();
  const chosen = reading.state === "ok" ? reading.chosen : null;
  const model = chosen?.model ?? null;
  const kind = model ? kindOf(model) : "text";
  const inputs: PlanInputs = { modelId: modelId.trim(), report, form };
  useEffect(() => {
    document.documentElement.dataset.mode = mode;
  }, [mode]);

  // Worked out again from the current inputs on every change, so nothing shown is stale.
  const checked = useMemo((): { plan: Plan | null; before: Plan | null; problem: Problem | null } => {
    if (!model) return { plan: null, before: null, problem: null };
    try {
      const plan = makePlan(model, report, form);
      return { plan, before: form.benchmark ? makePlan(model, report, { ...form, benchmark: null }) : plan, problem: null };
    } catch (error) {
      return { plan: null, before: null, problem: problemOf(error) };
    }
  }, [model, report, form]);
  const { plan } = checked;

  const output = useMemo(() => {
    if (!model || !plan || !canGenerate(plan)) return null;
    try {
      const apiKey = { generate: newKey, own: ownKey.trim(), none: undefined }[form.keyMode];
      if (apiKey === "") throw new Problem("INPUT", "Your API key is empty.", { next: "Type one, or choose a new one.", field: "ownKey" });
      return { made: makeFiles(model, report, plan, form, apiKey), problem: null };
    } catch (error) {
      return { made: null, problem: problemOf(error) };
    }
  }, [model, report, plan, form, newKey, ownKey]);
  const made = output?.made ?? null;

  const settings = useMemo(() => {
    if (right !== "settings" || !model) return { list: [], versions: [], problem: null };
    try {
      return model.gguf ? { list: [], versions: versionsFor(model, report, form), problem: null } : { list: settingsFor(model, report, form), versions: [], problem: null };
    } catch (error) {
      return { list: [], versions: [], problem: problemOf(error) };
    }
  }, [right, model, report, form]);

  const compared = useMemo(() => {
    if (question !== "compare" || !model) return { rows: [], problem: null };
    try {
      return { rows: compareGpus(model, form), problem: null };
    } catch (error) {
      return { rows: [], problem: problemOf(error) };
    }
  }, [question, model, form]);

  const said = plan && model ? answer(plan) : null;
  const help = useMemo(() => {
    if (!model || !plan || said?.verdict === "yes") return [];
    try {
      return fixesFor(model, report, form, plan);
    } catch {
      // The answer stands without them.
      return [];
    }
  }, [model, report, form, plan]);
  const guide = useMemo(() => {
    if (!model || !plan) return null;
    try {
      return memoryFor(model, report, form, plan);
    } catch {
      return null;
    }
  }, [model, report, form, plan]);
  const used = plan?.fit.contextLength;
  // A wrong value is pointed at where it was typed, too.
  const fault = checked.problem ?? output?.problem ?? null;
  const box = fault && boxOf(fault);
  const wrong = useMemo(() => (box ? { box, text: [fault!.title, fault!.next].filter(Boolean).join(" ") } : null), [box, fault?.title, fault?.next]);

  let machine = "";
  try {
    const all = machineSpecs(report, form).gpus;
    const used = plan?.fit.gpuIds.length || all.length;
    machine = `${used} × ${shortGpu(all[0]!.name)}`;
  } catch {
    // The check itself says what is wrong with the machine.
  }
  const trouble = reading.state === "failed" ? reading.problem : fault;
  const issueFacts = (): [string, string | undefined][] => [
    ["Engine", engineName(plan?.fit.engine ?? (form.engine === "best" ? "sglang" : form.engine))], ["GPU", machine], ["Context", used ? String(used) : undefined],
    ["Weights", form.weights && `${form.weights}-bit`], ["Load", form.needBy === "users" ? `${form.users} users` : `${form.requests} at once`],
  ];
  const summary = [
    model ? `${model.id}${model.gguf ? ` ${model.gguf.version}` : model.quantizeTo ? ` in ${model.quantizeTo}-bit` : ""}` : modelId.trim() || "no model", machine,
    plan ? engineName(plan.fit.engine) : "", form.needBy === "users" ? `${form.users} users` : form.requests ? `${form.requests} ${REQUEST_WORDS[kind]} at once` : "",
  ].filter(Boolean).join(" · ");
  const useSetting = ({ engine, parallel }: Setting) => actions.show({ engine, parallel, ...(engine === "sglang" ? { fp8: false } : {}) });

  const ask = { form, report, kind };
  const tell = (problem: Problem) => worthTelling(problem) && (
    <Link strong={problem.code === "MODEL-UNSUPPORTED"} onClick={() => actions.left("issue")}>{problem.code === "MODEL-UNSUPPORTED" ? "Ask for this model" : "Raise an issue"}</Link>
  );
  const main = () => {
    if (said && plan) return <Answer said={said} plan={plan} form={form} files={Boolean(output)} help={help} guide={guide} />;
    if (reading.state === "none" || reading.state === "checking") {
      const checking = reading.state === "checking";
      return (
        <div className="view gap-4">
          <h2 className="verdict">{checking ? "Checking…" : "Which model?"}</h2>
          <p role="status" className="break-words text-[17px]">{checking ? "Reading the model from Hugging Face." : "Name a model from Hugging Face to see whether it will run."}</p>
          {!checking && <Links><Link strong onClick={() => actions.nameModel(SAMPLE_MODEL)}>Try the example</Link></Links>}
        </div>
      );
    }
    if (reading.state === "ok") {
      const problem = checked.problem!;
      return (
        <NoAnswer word={wordFor(problem)} problem={problem}>
          {box && !ASKED.includes(box) && left !== "options" && <Link strong onClick={() => actions.left("options")}>Go to it</Link>}
          {tell(problem)}
        </NoAnswer>
      );
    }
    if (!("problem" in reading)) return null;
    const { problem } = reading;
    const partOnly = problem.code === "MODEL-NAME";
    const bytes = reading.state === "failed" ? reading.weightBytes : undefined;
    return (
      <NoAnswer word={bytes ? "Not yet." : wordFor(problem)} problem={problem} extra={bytes ? weightsAlone(bytes, gpuTable(form).gpus) : undefined}>
        {reading.state === "locked" && <Link strong onClick={actions.askForKey}>Enter your key</Link>}
        {problem.code.startsWith("HF-") && <Link strong onClick={actions.retry}>Try again</Link>}
        {problem.code === "MODEL-NOT-FOUND" && !token.trim() && <Link onClick={() => actions.left("options")}>It is private: give a key</Link>}
        {tell(problem)}
        <Link strong={partOnly} onClick={() => actions.left("find")}>{partOnly ? `Search for ${modelId}` : "Find another model"}</Link>
      </NoAnswer>
    );
  };
  return (
    <Wrong value={wrong}>
    <div className="page">
      <div aria-hidden="true" className="bifrost"><div className="falls"><img src={flow} alt="" /></div></div>
      <header className="top">
        <div className="flex items-center gap-3">
          <img src={logo} alt="" width={58} height={58} style={{ filter: mode === "light" ? "brightness(0)" : undefined }} />
          <span className="flex flex-col uppercase leading-none [font-stretch:125%]">
            <span className="text-sm font-semibold leading-none tracking-[.46em]">Bring Me</span>
            <span className="text-[40px] font-extrabold leading-none tracking-[.02em]">Model</span>
          </span>
        </div>
        <div className="flex items-center gap-8">
          <Link onClick={() => actions.left("issue")}>Raise an issue</Link>
          <Link onClick={() => actions.left("share")}>Save or share</Link>
          <Link onClick={actions.switchMode}>{mode === "dark" ? "Light" : "Dark"}</Link>
        </div>
      </header>

      <main className="sides">
        <section aria-label="Your question">
          {linkError && <p role="alert" className="mb-4 text-sm text-warn">{linkError} <Link onClick={actions.closeNotice}>Close</Link></p>}
          {left === "ask" && <Ask {...ask} question={question} modelId={modelId} chosen={chosen} used={used} note={chosen && weightsNote(chosen, plan?.fit)} />}
          {left === "options" && <Options {...ask} chosen={chosen} model={model} used={used} token={token} wrong={wrong?.box ?? (reading.state === "failed" ? "token" : null)} />}
          {left === "size" && <PromptSize form={form} />}
          {left === "server" && <ReadServer report={report} />}
          {left === "find" && <FindModel token={token} start={model ? "" : modelId.split("/").pop()!.replace(/[-_.]gguf$/i, "")} />}
          {left === "scale" && <Scale model={model} form={form} />}
          {left === "issue" && <RaiseIssue problem={trouble} model={modelId.trim()} facts={issueFacts()} />}
          {left === "share" && <Share inputs={inputs} name={summary} />}
        </section>
        <section id="answer" aria-label="Answer">
          {right === "answer" && (question === "compare" && model ? <CompareGpus {...compared} form={form} /> : main())}
          {right === "settings" && (model?.gguf ? <Versions model={model} rows={settings.versions} problem={settings.problem} /> : <AllSettings settings={settings.list} problem={settings.problem} onUse={useSetting} />)}
          {right === "calc" && <Calculation guide={guide} form={form} plan={plan} model={model} warnings={made?.warnings ?? plan?.fit.warnings ?? []} />}
          {right === "figures" && <Meanings />}
          {(right === "files" || right === "run") && !output && <Blocked checking={reading.state === "checking"} />}
          {output && (right === "files" || (right === "run" && !made)) && <Files files={made?.files ?? null} folder={made?.servedName ?? ""} todo={made?.actions ?? []} problem={output.problem} form={form} ownKey={ownKey} kind={kind} model={model} engine={plan?.fit.engine ?? "sglang"} />}
          {right === "run" && made && <Run steps={made.steps} open={form.keyMode === "none"} />}
          {right === "prove" && <Prove model={model} plan={plan} before={checked.before} report={report} form={form} servedName={made?.servedName ?? null} />}
        </section>
      </main>

      <footer className="note relative px-10 pb-1 text-right">
        About is what to plan for; at most is the hardware limit, not reached in practice. <Link onClick={() => actions.right("figures")}>What the figures mean</Link>
      </footer>
      <KeyPopup />
    </div>
    </Wrong>
  );
}
