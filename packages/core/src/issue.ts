import { hideSecrets, type Problem } from "./problem.js";

const NEW_ISSUE = "https://github.com/Minato3000/bring-me-model/issues/new";
/** GitHub refuses addresses above about 8,000 characters. */
const LONGEST_LINK = 7000;

/** What the application adds to a person's words. */
export interface IssueFacts {
  /** "Website 1.0.0", "Command line 1.0.0" ... */
  app: string;
  problem?: Pick<Problem, "code" | "title" | "why"> & { details?: string };
  /** What was being done, e.g. "run". */
  during?: string;
  model?: string;
  /** Engine, GPU, driver ... Empty ones are left out. */
  facts?: [name: string, value: string | null | undefined][];
  /** The end of a log, only when the person agreed. */
  log?: string;
}

export interface Issue { title: string; body: string }

/** Names that only mean something on one machine, and could tell whose it is. */
export interface Private { home?: string; user?: string; host?: string }

const word = (text: string) => new RegExp(`(?<![\\w-])${text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\w-])`, "gi");

/** Takes out keys, folders, addresses and the names of the person and the machine. */
export function withoutPrivate(text: string, { home, user, host }: Private = {}): string {
  text = hideSecrets(text);
  if (home && home.length > 1) text = text.replaceAll(home, "~");
  text = text
    .replace(/[\w.+-]+@(?!sha256)[\w-]+(?:\.[\w-]+)+/g, "(address)")
    // The last part of a path often says what is wrong; the folders before it say whose it is.
    .replace(/(?<![\w.:/~-])(?:~|(?:[A-Za-z]:)?[\\/](?!v1\b|metrics\b|health\b)[\w.@+-]+)(?:[\\/][\w.@+-]+)*[\\/]([\w.@+-]+)/g, "(folder)/$1")
    .replace(/\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b)(?:\d{1,3}\.){3}\d{1,3}\b/g, "(address)")
    .replace(/(?<![\w:])(?:[0-9a-f]{1,4}:){4,7}[0-9a-f]{1,4}(?![\w:])|(?<![\w:])[0-9a-f]{1,4}(?::[0-9a-f]{1,4})*::(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4})*)?(?![\w:])/gi, "(address)");
  if (host && host.length > 2 && host !== "localhost") text = text.replace(word(host), "(server)");
  if (user && user.length > 2 && user !== "root") text = text.replace(word(user), "(user)");
  return text;
}

const LOG = "### End of the log";

/** An issue in a person's words, with what is needed to look into it. They see and can edit all of it before it is sent. */
export function issueOf(said: string, { app, problem, during, model, facts = [], log }: IssueFacts, hide: Private = {}): Issue {
  const wish = problem?.code === "MODEL-UNSUPPORTED";
  const clean = (text: string) => withoutPrivate(text, hide).trim();
  const words = clean(said);
  const first = words.split("\n")[0]!.slice(0, 80);
  const title = wish ? `Model request: ${model ?? first}` : problem ? `${problem.code}: ${problem.title}` : first || "A problem or an idea";
  const rows: [string, string | null | undefined][] = [
    ["Application", app], ["Model", model], ["While", during], ["Error", problem && `${problem.code}: ${[problem.title, problem.why].filter(Boolean).join(" ")}`], ...facts,
  ];
  const end = log && clean(log).split("\n").slice(-30).join("\n");
  const body = [
    words || (wish ? "Please support this model." : "(Say here what happened, and what you expected.)"),
    ["### Details", ...rows.filter(([, value]) => value).map(([name, value]) => `- ${name}: ${clean(value!).replace(/\s*\n\s*/g, " ")}`)].join("\n"),
    problem?.details && `### Technical details\n\`\`\`\n${clean(problem.details).slice(-1500)}\n\`\`\``,
    end && `${LOG}\n\`\`\`\n${end}\n\`\`\``,
  ].filter(Boolean).join("\n\n");
  return { title: clean(title), body };
}

/**
 * The address that opens GitHub with the issue filled in; nothing is sent until the person submits it there.
 * `rest` is what did not fit into the address, to be pasted; empty when all of it did.
 */
export function issueLink({ title, body }: Issue, hide: Private = {}, longest = LONGEST_LINK): { url: string; rest: string } {
  [title, body] = [withoutPrivate(title, hide), withoutPrivate(body, hide)];
  const link = (text: string) => `${NEW_ISSUE}?title=${encodeURIComponent(title.slice(0, 200))}&body=${encodeURIComponent(text)}`;
  if (link(body).length <= longest) return { url: link(body), rest: "" };
  const at = body.indexOf(LOG);
  const paste = "(Too long for the link. Paste the rest here.)";
  const short = at > 0 ? `${body.slice(0, at)}${LOG}\n${paste}` : "";
  if (short && link(short).length <= longest) return { url: link(short), rest: body.slice(at + LOG.length).trim() };
  return { url: link(paste), rest: body };
}

/** Whether a problem is worth telling the makers. Something mistyped is not. */
export const worthTelling = ({ code }: Pick<Problem, "code">): boolean =>
  !["INPUT", "MODEL-NAME", "MODEL-NOT-FOUND", "MODEL-LOCKED", "HF-OFFLINE", "FILE-MISSING", "FILE-EXISTS", "DISK-FULL", "STATE", "PORT-USED", "GPU-BUSY", "GPU-MISSING"].includes(code);
