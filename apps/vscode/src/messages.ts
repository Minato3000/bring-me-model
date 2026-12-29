/** What the panel and the extension say to each other. */

export interface Row {
  name: string;
  /** The model without its organisation. */
  title: string;
  model: string | null;
  state: "running" | "starting" | "stopped" | "failed";
  gpuIds: number[];
  port: number | null;
  memoryGB: number | null;
  /** What it holds now, on the GPU where that is most. */
  usedGB: number | null;
  /** Tokens for one request; null when it is not known. */
  context: number | null;
  engine: string | null;
  /** False for a server that was made without Bring Me Model. */
  ours: boolean;
  /** Likely cause of a failure, and what to do. */
  cause: string;
}

export interface Folders { models: string; files: string }
export interface Stored { id: string; bytes: number; usedBy: string[] }

export interface Settings extends Folders {
  /** Nothing was ever chosen or loaded here. */
  first: boolean;
  modelsFree: number;
  filesFree: number;
  port: number;
  engine: EngineChoice;
  stored: Stored[];
}

export type EngineChoice = "best" | "vllm" | "sglang";

export interface GpuRow { index: number; name: string; freeGB: number; totalGB: number; who: string }
export interface GpuUse { index: number; name: string; usedGB: number; totalGB: number }

/** A model in the search list. */
export interface Found { id: string; what: string; here: boolean }

export interface Form {
  model: string;
  /** Empty: the GPU with the most free memory. */
  gpus: number[];
  split: "data" | "tensor";
  requests: string;
  context: number;
  engine: EngineChoice;
  /** Empty: a free one. */
  port: string;
  unit: "GB" | "%";
  /** Empty: the suggested amount. */
  own: string;
  version: string;
  /** "8" for weights the engine makes smaller; empty for them as published. */
  weights: string;
  /** Empty: after the model. Applications ask for the model by it. */
  name: string;
  /** Empty: a new one, or as it is when a model is changed. One of your own is not kept in the form. */
  keyMode: "" | "generate" | "own" | "none";
  /** Tokens of a typical request; empty: the usual ones. */
  input: string;
  output: string;
  /** "auto", "none" or a parser of the engine. */
  toolParser: string;
  reasoningParser: string;
  deterministic: boolean;
  /** The deployment being changed. */
  editing: string;
}

export interface Checked {
  gpus: GpuRow[];
  /** Those it would use. */
  chosen: number[];
  /** Null until a model is named and could be read. */
  answer: Answer | null;
  /** The model cannot be read without a Hugging Face key. */
  locked: boolean;
  problem: string;
  /** The model is of a type that cannot run yet, so it can be asked for. */
  unsupported: boolean;
}

export interface Answer {
  can: "yes" | "partly" | "small" | "busy" | "no";
  title: string;
  why: string;
  /** How many run at a good speed, alone on the GPU; empty when it does not load. */
  speed: string;
  /** Requests of the usual size, and those that each fill the context. */
  counts: string;
  /** The longest this model takes. */
  longest: number;
  context: number;
  engine: string;
  /** Tokens of a typical request, when nothing is typed. Null for models that write no text. */
  usual: { input: number; output: number } | null;
  /** How replies are read; null where there is nothing to choose. `found` is empty when none is known for the model. */
  parsers: { tool: ParserRow; reasoning: ParserRow; same: boolean } | null;
  /** GGUF models: their versions, and no choice of engine and memory. */
  versions: { name: string; bytes: number }[];
  version: string;
  /** What the engine can make of this model. `ready` are other models, made from it; `already` says that it was quantized by its maker. */
  quantization: { now: string; choices: { value: string; label: string }[]; ready: { id: string; label: string }[]; note: string; already: string };
  port: number;
  portFree: boolean;
  memory: null | { totalGB: number; givenGB: number; suggestedGB: number; suggested: number; parts: [number, number, number] };
  /** A GPU that has room for it, when the chosen one has not. */
  other: number | null;
  download: string;
}

export interface ParserRow { found: string; names: string[] }
export interface MachineCheck { name: string; ok: boolean; text: string; next: string }
export interface FileRow { name: string; about: string; /** Changed by hand since it was made. */ edited: boolean }

/** Files that are written but not used yet, and what they would run. */
export interface Review {
  name: string;
  model: string;
  editing: boolean;
  /** It can be downloaded now, but the GPU has no room to start it. */
  later: boolean;
  files: FileRow[];
  /** Read from the files, with the edits made to them. */
  facts: [label: string, value: string][];
  /** Files of the running deployment that hold edits by hand, which the new ones replace. */
  replaces: string[];
  /** Why they cannot be used as they are. */
  problem: string;
}

export interface Reach { url: string; port: number; model: string; needsKey: boolean; ours: boolean; code: string }
export interface LiveNow { running: number; waiting: number; /** Null while it is not known. */ speed: number | null }

export interface Elsewhere { model: string; gpu: string; count: number; /** A report's file, in place of a GPU from the list. */ report: string; context: number; requests: string }
export interface ElsewhereAnswer { locked: boolean; verdict: "yes" | "tight" | "no"; title: string; why: string; counts: string; setup: string; contexts: number[] }

export interface IssueText {
  title: string;
  body: string;
  url: string;
  /** What did not fit into the link. */
  rest: string;
  /** The last problem, when the issue is about it. */
  problem: string;
  wish: boolean;
  /** The model whose log can be added; empty when there is none. */
  log: string;
}

/** Requests from the panel, with what each gives back. */
export interface Calls {
  settings: { in: undefined; out: Settings };
  /** Whether this machine has what is needed. */
  machine: { in: undefined; out: MachineCheck[] };
  save: { in: Folders & { port?: string; engine?: EngineChoice }; out: Settings };
  browse: { in: { folder: string }; out: string | null };
  deleteModel: { in: { id: string }; out: Settings };
  list: { in: undefined; out: Row[] };
  /** Empty when they cannot be read. */
  gpus: { in: undefined; out: GpuUse[] };
  /** Tells the editor which page is shown, for the title above it. */
  page: { in: { title: string }; out: void };
  search: { in: { text: string }; out: Found[] };
  check: { in: Form; out: Checked };
  form: { in: { name: string }; out: Form };
  key: { in: undefined; out: boolean };
  /** Writes the files for a review; nothing is started. */
  prepare: { in: Form & { ownKey?: string; later?: boolean }; out: Review };
  discard: { in: undefined; out: void };
  /** Starts what was reviewed, or only downloads it. Null when cancelled; a problem when it is set up but does not run. */
  start: { in: { downloadOnly: boolean } | undefined; out: { name: string; problem: string } | null };
  cancel: { in: undefined; out: void };
  act: { in: { name: string; action: "up" | "stop" | "restart" }; out: boolean };
  /** The downloaded weights a model runs from, and the other models that need them. Null when they are not in the models folder. */
  weights: { in: { name: string }; out: { bytes: number; others: string[] } | null };
  remove: { in: { name: string; weights: boolean }; out: void };
  follow: { in: { name: string }; out: void };
  unfollow: { in: undefined; out: void };
  try: { in: { name: string; prompt: string }; out: string };
  /** How an app reaches it. The key itself stays in the extension until it is asked for. */
  access: { in: { name: string }; out: Reach };
  showKey: { in: { name: string }; out: string };
  copyAccess: { in: { name: string; what: "url" | "port" | "model" | "key" | "code" | "all" }; out: void };
  /** An empty key means a new one. False when declined. */
  changeKey: { in: { name: string; key: string }; out: boolean };
  live: { in: { name: string }; out: LiveNow };
  /** GPUs that another machine can be planned with. */
  otherGpus: { in: undefined; out: { name: string; memoryGB: number }[] };
  /** Whether a machine that is not this one could run a model. Nothing is asked of that machine. */
  elsewhere: { in: Elsewhere; out: ElsewhereAnswer };
  openReport: { in: undefined; out: string | null };
  /** The text of an issue: about the last problem, or about anything. */
  issue: { in: { said: string; about: boolean; name: string; log: boolean }; out: IssueText };
  issueLink: { in: { title: string; body: string }; out: { url: string; rest: string } };
  copy: { in: { text: string }; out: void };
  files: { in: { name: string }; out: FileRow[] };
  /** An empty name means the files under review. */
  openFile: { in: { name: string; file: string }; out: void };
  openLog: { in: undefined; out: void };
  benchmark: { in: { name: string }; out: void };
}

export type Call = { [K in keyof Calls]: { id: number; call: K; in: Calls[K]["in"] } }[keyof Calls];

export type Event =
  /** `tell` when the problem is worth an issue. */
  | { event: "answer"; id: number; out?: unknown; problem?: string; tell?: boolean }
  | { event: "list"; rows: Row[]; gpus: GpuUse[] }
  | { event: "progress"; text: string; part: number }
  | { event: "review"; review: Review }
  | { event: "log"; text: string }
  | { event: "reply"; text: string }
  | { event: "go"; page: "models" | "load" | "settings" | "issue" }
  | { event: "open"; name: string };
