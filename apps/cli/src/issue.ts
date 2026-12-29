import { chmodSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir, hostname, userInfo } from "node:os";
import { dirname, join } from "node:path";
import { hideSecrets, issueLink, issueOf, parseSpecs, problemOf, worthTelling, type IssueFacts, type MachineSpecs, type Private, type ProblemCode } from "@bring-me-model/core";
import { actOnServer, deploymentNames, findServer, loadDeployment, logOf, openStore, readRequest, realSystem, type Store, type System } from "@bring-me-model/runner";
import { probe, type Io, type Values } from "./common.js";
import { version } from "./opening.js";

/** The last error, kept so that it can be told in a command of its own. Holds no key. */
interface LastError { at: string; during?: string; subject?: string; code: ProblemCode; title: string; why: string; details: string }
/** What was being done: the command, and the model or deployment it was about. */
export interface About { during?: string; subject?: string }

const fileOf = (env: Io["env"]) => join(dirname(openStore(env).configFile), "last-error.json");

/** Keeps an error for `issue`. Returns whether it is worth telling. */
export function remember(error: unknown, io: Io, { during, subject }: About): boolean {
  const { code, title, why, details } = problemOf(error);
  if (!worthTelling({ code }) || !(io.env.HOME || io.env.XDG_CONFIG_HOME)) return false;
  const hide = (text: string) => hideSecrets(text, io.env.HF_TOKEN, io.env.BMM_API_KEY);
  try {
    const file = fileOf(io.env);
    mkdirSync(dirname(file), { recursive: true });
    const last: LastError = { at: new Date().toISOString(), during, subject, code, title: hide(title), why: hide(why), details: hide(details) };
    writeFileSync(file, JSON.stringify(last), { mode: 0o600 });
    chmodSync(file, 0o600);
  } catch {
    // The error itself is what matters now.
  }
  return true;
}

function lastError(io: Io): LastError | null {
  try {
    return JSON.parse(readFileSync(fileOf(io.env), "utf8"));
  } catch {
    return null;
  }
}

/** Names that are taken out of what is sent. */
export const privateNames = (env: Io["env"]): Private => {
  let user = env.USER;
  try { user ??= userInfo().username; } catch { /* A user without a name. */ }
  return { home: env.HOME || homedir(), user, host: hostname().split(".")[0] };
};

export const machineFacts = (specs: MachineSpecs): NonNullable<IssueFacts["facts"]> => [
  ["GPU", specs.gpus.map((g) => g.name).join(", ") || "none found"], ["Driver", specs.gpus[0]?.driverVersion], ["System", [specs.os, specs.arch].filter(Boolean).join(" ")],
  ["Docker", specs.dockerVersion], ["Docker Compose", specs.composeVersion],
];

/** How a deployment was asked for. */
export function deploymentFacts(store: Store, name: string): { model?: string; facts: NonNullable<IssueFacts["facts"]> } {
  try {
    const { model, options, engineOptions } = readRequest(join(store.deployments, name));
    return { model, facts: [["Settings", [...Object.entries(options).map(([key, value]) => `${key} ${value}`), ...engineOptions].join(", ")]] };
  } catch {
    return { facts: [] };
  }
}

/** The last lines of a server's log, without keys; empty when there are none. */
export async function endOfLog(store: Store, name: string, system: System): Promise<string> {
  const server = await findServer(store, name, system);
  if (!server) return logOf(await loadDeployment(join(store.deployments, name), system), system, 30);
  const lines: string[] = [];
  await actOnServer("logs", server, { system, confirm: async () => false, log: (line) => lines.push(line) });
  return lines[0] ?? "";
}

/** Writes an issue for GitHub. Nothing is sent from here: the person submits it on GitHub's own page. */
export async function issueCommand(said: string, values: Values, io: Io): Promise<number> {
  const { prompts: ask } = io;
  const system = io.system ?? realSystem;
  const store = openStore(io.env);
  const names = deploymentNames(store);
  let last = lastError(io);
  if (last && ask) {
    const about = await ask.pick(`Is it about the last error? ${last.title}`, [{ value: "yes", name: "Yes", hint: last.at.slice(0, 16).replace("T", " ") }, { value: "no", name: "No, about something else" }]);
    if (!about) return 1;
    if (about === "no") last = null;
  }
  let words = said;
  if (!words && ask) {
    const typed = await ask.type(last?.code === "MODEL-UNSUPPORTED" ? "What would you use this model for? (Enter alone to skip)" : "What happened, and what did you expect?");
    if (typed === undefined) return 1;
    words = typed;
  }
  const subject = values.log ?? last?.subject;
  const name = subject !== undefined && names.includes(subject) ? subject : undefined;
  let log = values.log ? await endOfLog(store, values.log, system) : undefined;
  if (!log && name && ask && (await ask.pick(`Add the last 30 lines of ${name}'s log? Keys, folders and addresses are taken out.`, [{ value: "no", name: "No" }, { value: "yes", name: "Yes" }])) === "yes") {
    log = await endOfLog(store, name, system);
  }
  let machine: NonNullable<IssueFacts["facts"]> = [];
  try {
    machine = machineFacts(parseSpecs(io.probe?.() ?? probe()));
  } catch { /* The issue may be about just that. */ }
  const known = name ? deploymentFacts(store, name) : { facts: [] };
  const hide = privateNames(io.env);
  const make = () => issueOf(words, {
    app: `Command line ${version()}`, problem: last ?? undefined, during: last?.during, model: known.model ?? (last?.subject?.includes("/") ? last.subject : undefined), facts: [...known.facts, ...machine], log,
  }, hide);
  for (;;) {
    const issue = make();
    io.out(`\n${issue.title}\n\n${issue.body}\n`);
    if (ask) {
      const next = await ask.pick("This is everything that is sent, and you can still edit it on GitHub.", [{ value: "go", name: "Go to GitHub with it" }, { value: "words", name: "Change my words" }, { value: "no", name: "Cancel" }]);
      if (next === "words") {
        words = (await ask.type("What happened, and what did you expect?", { start: words })) ?? words;
        continue;
      }
      if (next !== "go") {
        io.out("Cancelled. Nothing was sent.");
        return 1;
      }
    }
    // Terminals cut very long links.
    const { url, rest } = issueLink(issue, hide, 3000);
    const opened = Boolean(ask && (io.env.DISPLAY || io.env.WAYLAND_DISPLAY)) && (await system.capture("xdg-open", [url]).then(() => true, () => false));
    io.out(opened ? "GitHub is open in your browser. Press Submit there to send it." : `Open this address, then press Submit on GitHub to send it:\n\n${url}`);
    if (rest) io.out(`\nIt was too long for the address. Paste the part above that is missing${issue.body.endsWith(rest) && log ? ", the end of the log" : ""}.`);
    return 0;
  }
}
