import { useEffect, useRef } from "react";
import { actions, useApp } from "./state.js";
import { Link } from "./ui.js";

/** A popup that asks for the Hugging Face key of a restricted model. */
export function KeyPopup() {
  const { modelId, token, reading, asking } = useApp();
  const dialog = useRef<HTMLDialogElement>(null);
  const shown = reading.state === "locked" && asking;
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    // Otherwise the first control, Close, gets the focus.
    element?.querySelector("input")?.focus();
    return () => element?.close();
  }, [shown]);
  if (reading.state !== "locked" || !asking) return null;
  const { why, busy } = reading;
  return (
    <dialog ref={dialog} className="popup" aria-labelledby="key-title" onCancel={(e) => { e.preventDefault(); actions.stopAsking(); }}
      onMouseDown={(e) => { if (e.target === dialog.current) actions.stopAsking(); }}>
      <div aria-hidden="true" className="band" />
      <form className="flex flex-col gap-4 px-8 pb-5 pt-6" onSubmit={(e) => { e.preventDefault(); actions.retry(); }}>
        <div className="flex items-baseline justify-between gap-6">
          <h2 id="key-title" className="text-[24px] font-extrabold leading-tight text-warn">This model needs your key.</h2>
          <Link onClick={actions.stopAsking}>Close</Link>
        </div>
        <p>
          Accept the terms of <a className="link break-words" href={`https://huggingface.co/${modelId.trim()}`} target="_blank" rel="noreferrer">{modelId.trim()}</a> on
          Hugging Face, then paste a key with read access.
        </p>
        <input className="line w-full" type="password" aria-label="Hugging Face key" placeholder="starts with hf_" autoComplete="off" value={token}
          onChange={(e) => actions.setToken(e.target.value)} />
        <p role="status" className={`text-sm ${why && !busy ? "text-warn" : "text-mute"}`}>
          {!busy && why ? why : `Not stored, and sent only to huggingface.co. This page is plain HTTP, so use it on a network you trust.`}
        </p>
        <button className="go self-start" disabled={busy || !token.trim()}>{busy ? "Checking…" : "Unlock"}</button>
        <div className="flex flex-wrap items-center gap-x-4 border-t border-line pt-3 text-sm">
          <span className="text-mute">No key?</span>
          <button type="button" className="link" disabled={busy} onClick={() => { actions.stopAsking(); actions.left("find"); }}>Find another model</button>
        </div>
      </form>
    </dialog>
  );
}
