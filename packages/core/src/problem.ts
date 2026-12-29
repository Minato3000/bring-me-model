/** Short names for what can go wrong, the same in every application. */
export type ProblemCode =
  | "HF-OFFLINE" | "HF-SLOW" | "HF-BUSY" | "HF-DOWN" | "HF-REPLY"
  | "MODEL-NAME" | "MODEL-NOT-FOUND" | "MODEL-LOCKED" | "MODEL-UNSUPPORTED"
  /** Something typed, chosen or loaded cannot be used. */
  | "INPUT"
  | "FILE-MISSING" | "FILE-ACCESS" | "FILE-EXISTS" | "DISK-FULL"
  | "TOOL-MISSING" | "TOOL-FAILED" | "DOCKER-ACCESS" | "DOCKER-DOWN"
  | "FOLDER" | "STATE" | "PORT-USED" | "GPU-MISSING" | "GPU-BUSY" | "MODEL-FILES"
  | "SERVER-MEMORY" | "SERVER-CUDA" | "SERVER-GPU" | "SERVER-MODEL" | "SERVER-FILES" | "SERVER-SETTING" | "SERVER-STOPPED" | "SERVER-SLOW" | "SERVER-REPLY"
  /** A fault in the application itself. */
  | "UNEXPECTED";

export interface ProblemParts {
  why?: string;
  /** What the person can do about it. */
  next?: string;
  /** Technical text, shown only on request. */
  details?: string;
  /** The box the problem is about, by its label. */
  field?: string;
}

/** Something went wrong, in words for the person using the application. */
export class Problem extends Error {
  readonly why: string;
  readonly next: string;
  readonly details: string;
  readonly field: string | undefined;
  constructor(readonly code: ProblemCode, readonly title: string, { why = "", next = "", details = "", field }: ProblemParts = {}) {
    super([title, why, next].filter(Boolean).join(" "));
    this.name = "Problem";
    this.why = why;
    this.next = next;
    this.details = hideSecrets(details);
    this.field = field;
  }
}

/** Node's names for trouble with files. */
const FILES: Record<string, (path: string) => [ProblemCode, string, string]> = {
  ENOENT: (path) => ["FILE-MISSING", `${path} does not exist.`, "Check the path."],
  EACCES: (path) => ["FILE-ACCESS", `${path} may not be read or written by you.`, "Check who owns it, or choose another place."],
  EPERM: (path) => ["FILE-ACCESS", `${path} may not be read or written by you.`, "Check who owns it, or choose another place."],
  EEXIST: (path) => ["FILE-EXISTS", `${path} already exists.`, "Choose another name, or use --force to replace it."],
  EISDIR: (path) => ["INPUT", `${path} is a folder, not a file.`, "Name a file."],
  ENOSPC: () => ["DISK-FULL", "The disk is full.", "Free some space, then try again."],
};

/** Any error as a problem. Plain errors were written for people; every other kind is a fault in the application. */
export function problemOf(error: unknown): Problem {
  if (error instanceof Problem) return error;
  if (!(error instanceof Error)) return unexpected(String(error));
  const { code, path } = error as { code?: unknown; path?: unknown };
  const file = typeof code === "string" ? FILES[code] : undefined;
  if (file) {
    const [name, title, next] = file(typeof path === "string" ? path : "The file");
    return new Problem(name, title, { next, details: error.message });
  }
  // The command line's own complaint about an option it does not know.
  if (typeof code === "string" && code.startsWith("ERR_PARSE_ARGS")) {
    return new Problem("INPUT", error.message.split(/\.\s/)[0]!.replace(/\.?$/, "."), { next: "Use --help to see the options." });
  }
  if (error.constructor !== Error || code !== undefined) return unexpected(error.stack ?? `${error.name}: ${error.message}`);
  const [, title, why] = /^(.+?[.!?])\s+(?=[A-Z])([^]*)$/.exec(error.message) ?? [, error.message, ""];
  return new Problem("INPUT", title!, { why });
}

const unexpected = (details: string) =>
  new Problem("UNEXPECTED", "Something went wrong inside Bring Me Model.", {
    why: "This is a fault in the application, not something you did.", next: "Try again. If it comes back, report it with the details.", details,
  });

/** Takes keys out of a text before it is shown or logged: the ones given, and whatever looks like one. */
export function hideSecrets(text: string, ...keys: (string | null | undefined)[]): string {
  for (const key of keys) if (key && key.length >= 6) text = text.replaceAll(key, "(hidden)");
  return text
    .replace(/\bhf_[A-Za-z0-9]{8,}/g, "(hidden)")
    .replace(/\b(Bearer\s+)(?!\(hidden\)|KEY\b|\$)[^\s"',]+/gi, "$1(hidden)")
    .replace(/\b((?:\w+_)?(?:api[_-]?key|token)["']?\s*[=:]\s*["']?)(?!\(hidden\)|None\b|null\b|\$)[\w.-]{8,}/gi, "$1(hidden)");
}
