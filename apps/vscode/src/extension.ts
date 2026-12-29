import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { delimiter, dirname, join } from "node:path";
import * as vscode from "vscode";
import { DEFAULT_TARGETS, hideSecrets, Problem, problemOf } from "@bring-me-model/core";
import { loadDeployment, modelOf, realSystem, runBenchmark, runServiceBenchmark, runShown, type Context, type System } from "@bring-me-model/runner";
import presets from "../../../data/presets.json";
import { makeHost } from "./host.js";
import type { Call, Event } from "./messages.js";
import { webviewHtml } from "./page.js";
import { ROOT } from "./root.js";

const VIEW = "bringMeModel.panel";
/** How often the list is read while the panel is in sight. */
const EVERY_MS = 5000;
/** Out of sight, only every this many times, and only the models loaded here. */
const HIDDEN = 6;

/** `hf` is often installed in ~/.local/bin, which the editor's process may not search. */
const PATH = `${process.env.PATH}${delimiter}${join(homedir(), ".local/bin")}`;

const confirm: Context["confirm"] = async (message) => {
  const [title, ...detail] = message.split("\n");
  return (await vscode.window.showWarningMessage(title!, { modal: true, detail: detail.join("\n") }, "Proceed")) === "Proceed";
};

const openFile = async (path: string): Promise<void> => { await vscode.window.showTextDocument(vscode.Uri.file(path), { preview: false }); };

async function saveFiles(folder: string): Promise<void> {
  for (const document of vscode.workspace.textDocuments) {
    if (document.isDirty && dirname(document.uri.fsPath) === folder && !(await document.save())) throw new Problem("FILE-MISSING", `${document.uri.fsPath} could not be saved.`, { next: "Save it yourself, then try again." });
  }
}

async function closeFiles(folder: string): Promise<void> {
  const open = vscode.window.tabGroups.all.flatMap((group) => group.tabs).filter(({ input }) => input instanceof vscode.TabInputText && dirname(input.uri.fsPath) === folder);
  if (open.length) await vscode.window.tabGroups.close(open);
}

async function benchmark(folder: string, context: Context, log: vscode.LogOutputChannel): Promise<void> {
  const { kind } = modelOf(await loadDeployment(folder, context.system)).manifest;
  let file: string;
  let test: (context: Context) => Promise<object | null>;
  const pick = <T extends vscode.QuickPickItem>(items: T[]) => vscode.window.showQuickPick(items, { title: `Benchmark: what is a typical ${kind === "embedding" ? "text" : "request"}?` });
  if (kind === "speech") {
    const recording = (await vscode.window.showOpenDialog({ title: "Benchmark: a typical recording", openLabel: "Use this recording" }))?.[0]?.fsPath;
    if (!recording) return;
    file = join(folder, "benchmark-speech.json");
    test = (context) => runServiceBenchmark(folder, { recording }, context);
  } else if (kind === "embedding") {
    const chosen = await pick(presets.choices.embeddingTokens.map((inputTokens) => ({ label: `${inputTokens.toLocaleString("en")} tokens`, inputTokens })));
    if (!chosen) return;
    file = join(folder, `benchmark-${chosen.inputTokens}.json`);
    test = (context) => runServiceBenchmark(folder, chosen, context);
  } else {
    const chosen = await pick(Object.entries(presets.workloads).map(([label, { inputTokens, outputTokens }]) => ({ label, inputTokens, outputTokens, description: `${inputTokens} + ${outputTokens} tokens` })));
    if (!chosen) return;
    const { inputTokens, outputTokens } = chosen;
    file = join(folder, `benchmark-${inputTokens}-${outputTokens}.json`);
    test = (context) => runBenchmark(folder, { inputTokens, outputTokens, targets: DEFAULT_TARGETS, onProgress: (partial) => writeFileSync(file, JSON.stringify(partial, null, 2)) }, context);
  }
  if (existsSync(file) && !(await confirm(`Overwrite the earlier result?\n${file}`))) return;
  const done = await vscode.window.withProgress({ location: vscode.ProgressLocation.Notification, title: "Benchmarking" }, (progress) =>
    test({ ...context, log: (line) => { log.info(line); progress.report({ message: line.trim().split("\n").at(-1)!.slice(0, 120) }); } }));
  if (!done) return;
  writeFileSync(file, JSON.stringify(done, null, 2));
  void vscode.window.showInformationMessage(`Benchmark saved in ${file}.`, "Open").then((pressed) => pressed && vscode.window.showTextDocument(vscode.Uri.file(file)));
}

class Panel implements vscode.WebviewViewProvider {
  private view: vscode.WebviewView | undefined;
  /** A page asked for before the panel was there. */
  private wanted: Extract<Event, { event: "go" }>["page"] | null = null;

  constructor(private readonly extension: vscode.ExtensionContext, private readonly output: vscode.LogOutputChannel) {}

  async show(page: "models" | "load" | "settings" | "issue"): Promise<void> {
    this.wanted = page;
    await vscode.commands.executeCommand(`${VIEW}.focus`);
    if (this.view) this.go();
  }

  async open(name: string): Promise<void> {
    await vscode.commands.executeCommand(`${VIEW}.focus`);
    void this.view?.webview.postMessage({ event: "open", name } satisfies Event);
  }

  private go(): void {
    if (this.wanted) void this.view?.webview.postMessage({ event: "go", page: this.wanted } satisfies Event);
    this.wanted = null;
  }

  resolveWebviewView(view: vscode.WebviewView): void {
    this.view = view;
    const { output } = this;
    const { webview } = view;
    const root = vscode.Uri.joinPath(this.extension.extensionUri, "media", "panel");
    webview.options = { enableScripts: true, localResourceRoots: [root] };
    const env: Record<string, string | undefined> = { ...process.env, PATH };
    const system: System = {
      ...realSystem,
      stream: (program, args, cwd, options) => {
        output.info(`$ ${[program, ...args].join(" ")}`);
        return runShown(program, args, options?.show ?? ((text) => { if (text.trim()) output.info(text.trimEnd()); }), { ...options, cwd, env: env as NodeJS.ProcessEnv });
      },
    };
    const here = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? homedir();
    const host = makeHost({
      system, env, here, confirm, openFile, saveFiles, closeFiles, openLog: () => output.show(),
      send: (event) => void webview.postMessage(event),
      log: (line) => output.info(hideSecrets(line, env.HF_TOKEN)),
      probe: () => realSystem.capture("sh", [join(ROOT, "probe/probe.sh"), here]),
      askKey: async () => vscode.window.showInputBox({ title: "Hugging Face key", prompt: "From huggingface.co/settings/tokens. It is kept only until the editor closes.", password: true, ignoreFocusOut: true }),
      browse: async (folder) => (await vscode.window.showOpenDialog({ canSelectFolders: true, canSelectFiles: false, openLabel: "Use this folder", defaultUri: vscode.Uri.file(existsSync(folder) ? folder : here) }))?.[0]?.fsPath,
      copy: async (text) => vscode.env.clipboard.writeText(text),
      benchmark: (folder, context) => benchmark(folder, context, output),
      pickFile: async () => (await vscode.window.showOpenDialog({ title: "A report made with: bring-me-model probe --out report.json", openLabel: "Use this report", filters: { Report: ["json"] } }))?.[0]?.fsPath,
      version: String(this.extension.extension.packageJSON.version),
      alert: (text, name) => {
        output.warn(text);
        void vscode.window.showWarningMessage(text, "Show it").then((pressed) => pressed && this.open(name));
      },
      page: (title) => {
        view.title = title;
        void vscode.commands.executeCommand("setContext", "bringMeModel.page", title);
      },
    });

    let reading = false;
    let last = "";
    let turn = 0;
    const read = async () => {
      if (reading || (!view.visible && ++turn % HIDDEN)) return;
      reading = true;
      try {
        if (!view.visible) return await host.watch();
        const [rows, gpus] = await Promise.all([host.list(undefined), host.gpus(undefined)]);
        const text = JSON.stringify([rows, gpus]);
        if (text !== last) void webview.postMessage({ event: "list", rows, gpus } satisfies Event);
        last = text;
      } catch (error) {
        // The page shows it when the person asks for something; the same line every few seconds helps nobody.
        if (last !== "failed") output.warn(`Reading the list: ${problemOf(error).message}`);
        last = "failed";
      } finally {
        reading = false;
      }
    };
    const timer = setInterval(() => void read(), EVERY_MS);
    webview.onDidReceiveMessage(async ({ id, call, in: input }: Call) => {
      const act = Object.hasOwn(host, call) && !["dispose", "saved", "watch", "note"].includes(call) ? (host[call] as (input: unknown) => Promise<unknown>) : null;
      if (!act) return;
      try {
        const out = await act(input);
        await webview.postMessage({ event: "answer", id, out } satisfies Event);
        if (call === "settings") this.go();
      } catch (error) {
        const { code, title, why, next, details, message } = problemOf(error);
        output.error([`${call}: ${code}: ${message}`, details].filter(Boolean).map((text) => hideSecrets(text, env.HF_TOKEN)).join("\n"));
        await webview.postMessage({ event: "answer", id, problem: hideSecrets([title, why, next].filter(Boolean).join(" "), env.HF_TOKEN), tell: host.note(error, call, input) } satisfies Event);
      }
    });
    view.onDidChangeVisibility(() => void read());
    const saves = vscode.workspace.onDidSaveTextDocument((document) => void host.saved(document.uri.fsPath));
    view.onDidDispose(() => { clearInterval(timer); saves.dispose(); host.dispose(); this.view = undefined; });
    webview.html = webviewHtml(readFileSync(join(root.fsPath, "panel.html"), "utf8"), String(webview.asWebviewUri(root)), webview.cspSource);
  }
}

export function activate(extension: vscode.ExtensionContext): void {
  const output = vscode.window.createOutputChannel("Bring Me Model", { log: true });
  const panel = new Panel(extension, output);
  extension.subscriptions.push(
    output,
    // Kept while hidden, so that a long load or a half-filled form is still there.
    vscode.window.registerWebviewViewProvider(VIEW, panel, { webviewOptions: { retainContextWhenHidden: true } }),
    vscode.commands.registerCommand("bringMeModel.open", () => panel.show("models")),
    vscode.commands.registerCommand("bringMeModel.load", () => panel.show("load")),
    vscode.commands.registerCommand("bringMeModel.settings", () => panel.show("settings")),
    vscode.commands.registerCommand("bringMeModel.showLog", () => output.show()),
    vscode.commands.registerCommand("bringMeModel.issue", () => panel.show("issue")),
  );
}
