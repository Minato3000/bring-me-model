import { useEffect, useRef, useState } from "react";
import type { IssueText } from "../messages.js";
import { ask } from "./host.js";
import { useTrouble } from "./parts.js";

/** Writes an issue for GitHub. The person sees and can edit all of it, and sends it there. */
export function Issue({ about: first, name }: { about: boolean; name: string }) {
  const [said, setSaid] = useState("");
  const [about, setAbout] = useState(first);
  const [log, setLog] = useState(false);
  const [made, setMade] = useState<IssueText | null>(null);
  const [copied, setCopied] = useState(false);
  const turn = useRef(0);
  const trouble = useTrouble();

  useEffect(() => {
    const mine = ++turn.current;
    const timer = setTimeout(() => void ask("issue", { said, about, name, log }).then((now) => { if (mine === turn.current) setMade(now); }, trouble), made ? 350 : 0);
    return () => clearTimeout(timer);
  }, [said, about, log]);
  // The link always holds what the box shows.
  const edit = (body: string) => {
    if (!made) return;
    const mine = ++turn.current;
    setMade({ ...made, body });
    void ask("issueLink", { title: made.title, body }).then((link) => { if (mine === turn.current) setMade((now) => now && { ...now, ...link }); }, trouble);
  };
  const copy = () => void ask("copy", { text: made!.rest || made!.body }).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); }, trouble);
  return (
    <>
      <main><div className="pad above">
        <h2 className="empty">{made?.wish ? "Ask for this model" : "Raise an issue"}</h2>
        <textarea className="in2" rows={3} autoFocus aria-label="What happened" placeholder={made?.wish ? "What would you use it for? (optional)" : "What happened, and what did you expect?"} value={said} onChange={(e) => setSaid(e.target.value)} />
        {made?.problem && <label className="tick"><input type="checkbox" checked={about} onChange={(e) => setAbout(e.target.checked)} /><span>About this error<span className="sub">{made.problem}</span></span></label>}
        {made?.log && <label className="tick"><input type="checkbox" checked={log} onChange={(e) => setLog(e.target.checked)} /><span>Add the last 30 lines of the log<span className="sub">{made.log}</span></span></label>}
        {made && (
          <>
            <span className="cap">What is sent</span>
            <p><b>{made.title}</b></p>
            <textarea className="in2 above" rows={12} aria-label="The whole text, which you can edit" value={made.body} onChange={(e) => edit(e.target.value)} />
            <p className="sub above">Keys, folders and addresses are taken out. Read it once before you send it.</p>
          </>
        )}
      </div></main>
      <div className="foot">
        {made?.rest && <p className="note">Too long for the link. Copy the text, and paste it on GitHub.</p>}
        <div className="two">
          <button type="button" className="go ghost" disabled={!made} onClick={copy}>{copied ? "Copied" : "Copy text"}</button>
          {/* A link keeps its address exactly as it is; the editor would rewrite one that it is given. */}
          <a className="go" href={made?.url} aria-disabled={!made}>Go to GitHub</a>
        </div>
      </div>
    </>
  );
}
