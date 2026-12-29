import { issueLink, issueOf, type IssueFacts, type Problem } from "@bring-me-model/core";
import { useState } from "react";
import { version } from "../package.json";
import { copy } from "./host.js";
import { logText } from "./log.js";
import { actions } from "./state.js";
import { Link, Links } from "./ui.js";

/** This server's own name says nothing to anybody else. */
const hide = () => ({ host: globalThis.location?.hostname });

export const appFacts = (): Pick<IssueFacts, "app"> => ({ app: `Website ${version}` });

/** Writes an issue for GitHub. The person sees all of it, and sends it there. */
export function RaiseIssue({ problem, model, facts }: { problem: Problem | null; model: string; facts: NonNullable<IssueFacts["facts"]> }) {
  const [said, setSaid] = useState("");
  const [log, setLog] = useState(false);
  // What was changed by hand stays until the words above it change.
  const [edited, setEdited] = useState<string | null>(null);
  const [done, setDone] = useState("");
  const wish = problem?.code === "MODEL-UNSUPPORTED";
  const errors = logText();
  const made = issueOf(said, { ...appFacts(), problem: problem ?? undefined, model: model || undefined, facts, log: log ? errors : undefined }, hide());
  const issue = { title: made.title, body: edited ?? made.body };
  const { url, rest } = issueLink(issue, hide());
  return (
    <div className="view">
      <h2>{wish ? "Ask for this model" : "Raise an issue"}</h2>
      <textarea className="line w-full resize-none" rows={2} autoFocus aria-label="What happened" value={said}
        placeholder={wish ? "What would you use it for? (optional)" : "What happened, and what did you expect?"} onChange={(e) => { setSaid(e.target.value); setEdited(null); }} />
      {errors && (
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={log} onChange={(e) => { setLog(e.target.checked); setEdited(null); }} />Add the errors this page has met</label>
      )}
      <p className="break-words font-semibold">{issue.title}</p>
      <textarea className="code max-h-56 w-full resize-y" rows={9} aria-label="The whole text, which you can edit" value={issue.body} onChange={(e) => setEdited(e.target.value)} />
      <p className="note">This is all that is sent. Keys, folders and addresses are taken out. GitHub opens with it, and you press Submit there.{rest && " It is too long for the link, so copy the text and paste it there."}</p>
      <Links>
        <a className="go" href={url} target="_blank" rel="noreferrer">Go to GitHub</a>
        <Link onClick={async () => setDone((await copy(rest || issue.body)) ? "Copied." : "Select the text to copy it.")}>Copy the text</Link>
        <Link onClick={() => actions.left("ask")}>Back to the question</Link>
        <span aria-live="polite">{done}</span>
      </Links>
    </div>
  );
}
