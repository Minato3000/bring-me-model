import { readFileSync } from "node:fs";

export const version = (): string => JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")).version;

/** What the terminal can show: its width, and 1, 4, 8 or 24 bits of colour. */
export interface Screen {
  columns: number;
  depth: number;
}

const BEAM = [[60, 100, 235], [40, 205, 215], [190, 255, 230], [165, 105, 245], [245, 160, 90]] as const;
const TAGLINE = "Know if a model will run, and how well, before you deploy it.";

function beam({ columns, depth }: Screen): string {
  const width = Math.max(1, Math.min(TAGLINE.length, columns - 1));
  if (depth < 8) return "━".repeat(width);
  let line = "";
  for (let i = 0; i < width; i++) {
    const at = (i / Math.max(1, width - 1)) * (BEAM.length - 1);
    const from = Math.min(Math.floor(at), BEAM.length - 2);
    const [r, g, b] = BEAM[from]!.map((c, k) => Math.round(c + (BEAM[from + 1]![k]! - c) * (at - from))) as [number, number, number];
    // With 256 colours, the nearest in their 6 x 6 x 6 cube.
    const six = (c: number) => Math.round((c / 255) * 5);
    line += `\x1b[38;${depth >= 24 ? `2;${r};${g};${b}` : `5;${16 + 36 * six(r) + 6 * six(g) + six(b)}`}m━`;
  }
  return `${line}\x1b[39m`;
}

/** The name and what it is for. The coloured line is only for a person at a terminal. */
export const opening = (screen?: Screen): string =>
  [`BRING ME MODEL  ${version()}`, ...(screen ? [beam(screen)] : []), TAGLINE, "Load, run and manage models on your own GPUs."].join("\n");

/** Starts one step of the guided mode, so that it stands apart from the step before. */
export function heading(title: string, screen?: Screen): string {
  const line = "─".repeat(Math.max(3, Math.min(72, (screen?.columns ?? 80) - 1) - title.length - 4));
  return screen && screen.depth > 1 ? `\x1b[2m──\x1b[22m \x1b[1m${title}\x1b[22m \x1b[2m${line}\x1b[22m` : `── ${title} ${line}`;
}

export const quiet = (text: string, screen?: Screen): string => (screen && screen.depth > 1 ? `\x1b[2m${text}\x1b[22m` : text);

/** How a step of the guided mode ended. */
export type Ending = "done" | "failed" | "attention" | "cancelled";
const ENDINGS = { done: ["✔ Done", 32], failed: ["✖ Failed", 31], attention: ["! Needs attention", 33], cancelled: ["– Cancelled", 33] } as const;

/** A line across, heavier than a heading's, in the colour of how it ended. */
function across(how: Ending, screen?: Screen): string {
  const line = "━".repeat(Math.max(3, Math.min(72, (screen?.columns ?? 80) - 1)));
  return screen && screen.depth > 1 ? `\x1b[${ENDINGS[how][1]}m${line}\x1b[39m` : line;
}

/** Closes a step: whether it worked, and a line across before what comes next. */
export function ending(how: Ending, title: string, screen?: Screen): string {
  const [mark, colour] = ENDINGS[how];
  return `${screen && screen.depth > 1 ? `\x1b[1;${colour}m${mark}\x1b[22;39m` : mark}  ${title}\n${across(how, screen)}`;
}

/** The line after a direct command. None without a terminal, after the guided mode, or after output meant for programs. */
export function closing(argv: string[], code: number, screen?: Screen): string | undefined {
  const cut = argv.indexOf("--");
  const own = cut < 0 ? argv : argv.slice(0, cut);
  if (!screen || !argv.length || ["__complete", "completion", "probe"].includes(own[0]!) || own.includes("--json") || own.includes("--version")) return undefined;
  // 2 is an answer of No, and 130 is Ctrl+C.
  return across(code === 0 ? "done" : code === 130 ? "cancelled" : code === 2 || own[0] === "doctor" ? "attention" : "failed", screen);
}
