import { parserChoices, type ParserKind } from "@bring-me-model/core";
import { deploymentNames, openStore, storedModels } from "@bring-me-model/runner";
import { OPTIONS, presets } from "./common.js";
import { KEPT } from "./manage.js";

/** Every command, with what follows it. */
const COMMANDS: Record<string, (string[] | "name" | "model" | "stored")[]> = {
  run: ["model"], list: [], try: ["name"], connect: ["name"], stats: ["name"], issue: [], status: ["name"], logs: ["name"], stop: ["name"], up: ["name"], restart: ["name"], down: ["name"],
  download: ["name"], benchmark: ["name"], change: ["name"], switch: ["name", "model"], remove: ["name"], models: [["remove"], "stored"],
  gpus: [], doctor: [], config: [["folder", "models", "files", "port", "engine"]], completion: [["bash", "zsh", "fish"]],
  plan: ["model"], settings: ["model"], size: ["model"], compare: ["model"], together: [], contexts: ["model"], quantized: ["model"],
  generate: ["model"], search: [], benchmarks: [["add", "list"]], "prompt-size": [["chat", "rag", "agent"]], probe: [],
};

const RUNS = [...KEPT, "api-key", "dry-run", "yes"];
/** The options of commands that take few. The others are offered all of them. */
const FEW: Record<string, string[]> = {
  run: [...RUNS, "name", "no-start"], change: RUNS, switch: RUNS,
  list: ["json"], status: ["json"], models: ["json", "yes"], doctor: ["json"], config: ["json"], gpus: ["json", "watch"], logs: ["follow"],
  up: ["yes"], stop: ["yes"], restart: ["yes"], down: ["yes"], download: ["yes"], remove: ["yes"], try: ["model"], connect: ["show-key", "json", "model"], stats: ["watch", "json", "model"], issue: ["log"],
  contexts: [], quantized: [], completion: [], probe: ["out", "force"], search: ["kind", "specs", "gpu", "gpu-count"],
};

const parserNames = (kind: ParserKind) => ["auto", "none", ...parserChoices("sglang", kind), ...parserChoices("vllm", kind)];

const VALUES: Record<string, () => string[]> = {
  engine: () => ["sglang", "vllm", "llamacpp", "best"],
  parallel: () => ["auto", "tensor", "data", "both"],
  weights: () => ["16", "8", "4"],
  "tool-parser": () => parserNames("tool"),
  "reasoning-parser": () => parserNames("reasoning"),
  workload: () => Object.keys(presets.workloads),
  "api-key": () => ["generate", "none", "env"],
  kind: () => ["text", "image", "embedding", "speech"],
  context: () => presets.contextTokens.map((n) => `${n / 1024}k`),
  "gpu-count": () => ["1", "2", "4", "8"],
};

/** What could stand in the place of the last word. Reads only local files, so that Tab is quick. */
export function complete(words: string[], env: Record<string, string | undefined>): string[] {
  const current = words.at(-1) ?? "";
  const before = words.slice(0, -1);
  if (before.includes("--")) return [];
  const takesValue = (word = "") => word.startsWith("--") && (OPTIONS as Record<string, { type: string }>)[word.slice(2)]?.type === "string";
  const only = (choices: string[]) => [...new Set(choices)].filter((c) => c.toLowerCase().startsWith(current.toLowerCase()));
  const last = before.at(-1);
  const models = () => storedModels(openStore(env)).map((m) => m.id);
  if (takesValue(last)) return last === "--model" ? only(models()) : last === "--log" ? only(deploymentNames(openStore(env))) : only(VALUES[last!.slice(2)]?.() ?? []);

  const placed = before.filter((word, i) => !word.startsWith("-") && !takesValue(before[i - 1]));
  const command = placed[0] ?? (before.includes("--model") ? "run" : undefined);
  if (current.startsWith("-")) return only((command ? FEW[command] ?? Object.keys(OPTIONS) : ["help", "model", "version"]).map((name) => `--${name}`));
  if (command === undefined) return only(Object.keys(COMMANDS));
  if (!placed.length) return [];
  if (command === "config" && placed[1] === "engine" && placed.length === 2) return only(["sglang", "vllm", "best", "default"]);
  const next = COMMANDS[command]?.[placed.length - 1];
  if (next === undefined) return [];
  if (next === "name") return only(deploymentNames(openStore(env)));
  if (next === "model" || next === "stored") return only(models());
  return only(next);
}

/** Where nothing is offered, each shell completes file names as usual. */
const SCRIPTS: Record<string, string> = {
  bash: `_bring_me_model() {
  local IFS=$'\\n'
  COMPREPLY=($(bring-me-model __complete "\${COMP_WORDS[@]:1:COMP_CWORD}" 2>/dev/null))
}
complete -o default -F _bring_me_model bring-me-model`,
  zsh: `_bring_me_model() {
  local -a found
  found=("\${(@f)$(bring-me-model __complete "\${(@)words[2,CURRENT]}" 2>/dev/null)}")
  found=(\${found:#})
  if (( \${#found} )); then compadd -a found; else _files; fi
}
(( $+functions[compdef] )) || { autoload -Uz compinit && compinit; }
compdef _bring_me_model bring-me-model`,
  fish: `function __bring_me_model
  set -l words (commandline -opc) (commandline -ct)
  bring-me-model __complete $words[2..-1] 2>/dev/null
end
complete -c bring-me-model -a '(__bring_me_model)'`,
};

export function completionScript(shell: string | undefined): string {
  const script = Object.hasOwn(SCRIPTS, shell ?? "") && SCRIPTS[shell!];
  if (!script) throw new Error("Use: completion bash, completion zsh or completion fish.");
  return script;
}
