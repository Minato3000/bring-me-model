#!/usr/bin/env node
import { run } from "./cli.js";
import { closing } from "./opening.js";
import { terminalPrompts } from "./prompts.js";

// A reader such as `head` may close the pipe early; that is not a failure.
process.stdout.on("error", (error: NodeJS.ErrnoException) => {
  if (error.code !== "EPIPE") throw error;
  process.exit(0);
});

const argv = process.argv.slice(2);
const screen = process.stdout.isTTY ? { columns: process.stdout.columns || 80, depth: process.stdout.getColorDepth() } : undefined;

process.exitCode = await run(argv, {
  out: (line) => console.log(line),
  err: (line) => console.error(line),
  env: process.env,
  screen,
  // As the command `clear` does: the screen, and what was scrolled away.
  clear: process.stdout.isTTY && process.env.TERM !== "dumb" ? () => { process.stdout.write("\x1b[H\x1b[2J\x1b[3J"); } : undefined,
  prompts: process.stdin.isTTY && process.stdout.isTTY ? terminalPrompts : undefined,
});

const line = closing(argv, process.exitCode, screen);
if (line) console.log(line);
