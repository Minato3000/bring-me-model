import { issueLink, issueOf, problemOf, type Problem, type ProblemCode } from "@bring-me-model/core";
import { Component, useState, type ReactNode } from "react";
import { copy } from "./host.js";
import { appFacts } from "./Issue.js";
import { keep, logText } from "./log.js";
import { actions } from "./state.js";
import { Link, Links } from "./ui.js";

/** The large word above a problem. */
const WORDS: Partial<Record<ProblemCode, string>> = {
  "HF-OFFLINE": "Offline.", "HF-SLOW": "No answer.", "HF-BUSY": "Please wait.", "HF-DOWN": "Not now.", "HF-REPLY": "Unclear.",
  "MODEL-NAME": "Which one?", "MODEL-NOT-FOUND": "Not found.", "MODEL-LOCKED": "Locked.", "MODEL-UNSUPPORTED": "Can't run.", INPUT: "Check this.",
};
export const wordFor = (problem: Problem): string => WORDS[problem.code] ?? "Our mistake.";

/** Technical text behind a link, for those who want it. */
function Details({ problem: { code, details } }: { problem: Problem }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <p className="note">Code {code}{details && <>. <Link onClick={() => setOpen(!open)}>{open ? "Hide details" : "Details"}</Link></>}</p>
      {open && <pre className="code max-h-40" tabIndex={0} aria-label="Technical details">{details}</pre>}
    </>
  );
}

/** A problem inside a view: what is wrong, why, and what to do. */
export function Trouble({ problem, children }: { problem: Problem; children?: ReactNode }) {
  return (
    <div role="alert" className="trouble">
      <p className="font-semibold text-warn">{problem.title}</p>
      {problem.why && <p>{problem.why}</p>}
      {problem.next && <p>{problem.next}</p>}
      {(problem.details || problem.code === "UNEXPECTED") && <Details problem={problem} />}
      {children && <Links>{children}</Links>}
    </div>
  );
}

/** A problem that stands in the place of an answer. */
export function NoAnswer({ word, problem, extra, children }: { word: string; problem: Problem; extra?: string; children?: ReactNode }) {
  return (
    <div className="view gap-4">
      <h2 className="verdict" style={{ color: problem.code === "MODEL-LOCKED" ? "var(--text)" : "var(--warn)" }}>{word}</h2>
      <div role="status" className="flex flex-col gap-2 break-words">
        <p className="text-[17px] font-semibold">{problem.title}</p>
        {(problem.why || extra) && <p>{[problem.why, extra].filter(Boolean).join(" ")}</p>}
        {problem.next && <p>{problem.next}</p>}
      </div>
      {children && <Links>{children}</Links>}
      {problem.details && <Details problem={problem} />}
    </div>
  );
}

/** Keeps a fault in drawing the page from leaving it blank. */
export class Safe extends Component<{ children: ReactNode }, { fault: Problem | null; said: string }> {
  override state = { fault: null as Problem | null, said: "" };
  // Set here already: drawing the same page again would fail again, and leave nothing.
  static getDerivedStateFromError = (error: unknown) => ({ fault: problemOf(error) });
  override componentDidCatch(error: unknown) {
    keep("drawing the page", error);
  }
  override render() {
    const { fault, said } = this.state;
    if (!fault) return this.props.children;
    const again = () => this.setState({ fault: null, said: "" });
    return (
      <main className="mx-auto flex min-h-dvh max-w-xl flex-col justify-center px-10">
        <div className="view gap-4">
          <h1 className="verdict text-warn">Our mistake.</h1>
          <p className="text-[17px]">The page met a fault and could not go on. Your plan is kept in this tab.</p>
          <Links>
            <button type="button" className="go" onClick={again}>Try again</button>
            <Link onClick={() => { actions.reset(); again(); }}>Start a new plan</Link>
            <a className="link" href={issueLink(issueOf("", { ...appFacts(), problem: fault })).url} target="_blank" rel="noreferrer">Raise an issue</a>
            <Link onClick={async () => this.setState({ said: (await copy(logText())) ? "Copied." : "The browser did not allow copying." })}>Copy the details</Link>
          </Links>
          <p role="status" className="note">{said || "If it comes back, start a new plan and raise an issue. It holds no keys."}</p>
        </div>
      </main>
    );
  }
}
