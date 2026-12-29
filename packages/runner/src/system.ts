import { execFile, spawn } from "node:child_process";
import { createServer } from "node:net";
import { hideSecrets } from "@bring-me-model/core";
import { failedTool, missingTool } from "./diagnose.js";

export interface StreamOptions {
  /** Keys to take out of what is shown. */
  hide?: (string | null)[];
  /** Ends the program; that is not a failure. */
  signal?: AbortSignal;
  /** Takes what the program writes, instead of where it usually goes. */
  show?: (text: string) => void;
}

/** Everything the runner does to the machine, so that tests can replace it. */
export interface System {
  /** Runs a program without a shell and returns its output, with what it wrote as errors when `all` is set. */
  capture(program: string, args: string[], cwd?: string, all?: boolean): Promise<string>;
  /** Runs a program without a shell, showing its output to the user. */
  stream(program: string, args: string[], cwd?: string, options?: StreamOptions): Promise<void>;
  portFree(port: number): Promise<boolean>;
  /** Whether a server on this machine says that it is ready. */
  healthy(host: string, port: number): Promise<boolean>;
  wait(ms: number): Promise<void>;
}

/** Passes text on in whole lines without keys, and keeps the end of it. */
export function lineByLine(show: (text: string) => void, hide: StreamOptions["hide"] = []) {
  let rest = "";
  let tail = "";
  const pass = (text: string) => { tail = (tail + text).slice(-8000); show(hideSecrets(text, ...hide)); };
  return {
    add(chunk: string) {
      rest += chunk;
      // Progress bars end their lines with a carriage return.
      const end = Math.max(rest.lastIndexOf("\n"), rest.lastIndexOf("\r")) + 1;
      if (end) pass(rest.slice(0, end));
      rest = rest.slice(end);
    },
    end() { if (rest) pass(rest); rest = ""; return tail; },
  };
}

/** Runs a program and shows its output through `show`, without keys. */
export function runShown(program: string, args: string[], show: (text: string) => void, { cwd, env, hide, signal }: StreamOptions & { cwd?: string; env?: NodeJS.ProcessEnv } = {}): Promise<void> {
  return new Promise((resolve, reject) => {
    const child = spawn(program, args, { cwd, env, stdio: ["inherit", "pipe", "pipe"], signal });
    // Each has its own lines, and characters of several bytes can arrive in two parts.
    const outputs = [child.stdout, child.stderr].map((stream) => {
      const lines = lineByLine(show, hide);
      stream.setEncoding("utf8").on("data", (text: string) => lines.add(text));
      return lines;
    });
    child.on("error", (error) => (signal?.aborted ? resolve() : reject(missingTool(program, error))));
    child.on("close", (code) => {
      const text = outputs.map((o) => o.end()).join("\n");
      if (code === 0 || signal?.aborted) resolve();
      else reject(failedTool(program, code, hideSecrets(text, ...(hide ?? [])), true));
    });
  });
}

export const realSystem: System = {
  capture: (program, args, cwd, all) =>
    new Promise((resolve, reject) => {
      execFile(program, args, { cwd, encoding: "utf8", maxBuffer: 64 * 1024 * 1024 }, (error, stdout, stderr) => {
        if (!error) return resolve(all ? stdout + stderr : stdout);
        reject(typeof error.code === "string" ? missingTool(program, error) : failedTool(program, error.code ?? null, stderr || stdout || error.message));
      });
    }),
  stream: (program, args, cwd, options = {}) =>
    // The download tool draws its progress only on a real terminal.
    program !== "hf" ? runShown(program, args, options.show ?? ((text) => process.stdout.write(text)), { cwd, ...options }) : new Promise((resolve, reject) => {
      const child = spawn(program, args, { cwd, stdio: "inherit" });
      child.on("error", (error) => reject(missingTool(program, error)));
      child.on("close", (code) => (code === 0 ? resolve() : reject(failedTool(program, code, "", true))));
    }),
  portFree: (port) =>
    new Promise((resolve) => {
      const server = createServer();
      server.once("error", () => resolve(false));
      server.listen(port, "0.0.0.0", () => server.close(() => resolve(true)));
    }),
  healthy: async (host, port) => {
    try {
      const response = await fetch(`http://${host}:${port}/health`, { signal: AbortSignal.timeout(3000) });
      // One that wants the key even here is up as well.
      return response.ok || response.status === 401;
    } catch {
      return false;
    }
  },
  wait: (ms) => new Promise((done) => setTimeout(done, ms)),
};
