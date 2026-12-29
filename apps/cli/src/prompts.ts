export interface Choice<T extends string = string> {
  value: T;
  name: string;
  /** A few words after the name. */
  hint?: string;
  /** Why it cannot be chosen. */
  disabled?: string;
}

/** Questions to a person at the terminal. Each gives undefined when they go back with Esc. */
export interface Prompts {
  /** With `leaveNoTrace` the question is wiped once it is answered. */
  pick<T extends string>(message: string, choices: Choice<T>[], start?: string, leaveNoTrace?: boolean): Promise<T | undefined>;
  /** Suggests while typing. */
  find(message: string, source: (text: string, signal: AbortSignal) => Promise<Choice[]>): Promise<string | undefined>;
  type(message: string, options?: { start?: string; check?: (text: string) => true | string }): Promise<string | undefined>;
  /** Shows stars for what is typed. */
  secret(message: string): Promise<string | undefined>;
}

/** Ctrl+C at a question. */
export const isLeaving = (error: unknown): boolean => error instanceof Error && error.name === "ExitPromptError";

const shown = ({ value, name, hint, disabled }: Choice) => ({
  value, short: name, name: hint && !disabled ? `${name}  ${hint}` : name, disabled: disabled ? `(${disabled})` : false,
});
const theme = { style: { keysHelpTip: (keys: [string, string][]) => [...keys, ["Esc", "back"]].map(([key, does]) => `${key} ${does}`).join("  ") } };

async function ask<T>(question: (context: { signal: AbortSignal }) => Promise<T>): Promise<T | undefined> {
  const back = new AbortController();
  const onKey = (_: unknown, key?: { name?: string }) => { if (key?.name === "escape") back.abort(); };
  process.stdin.on("keypress", onKey);
  try {
    return await question({ signal: back.signal });
  } catch (error) {
    if (back.signal.aborted) return undefined;
    throw error;
  } finally {
    process.stdin.off("keypress", onKey);
  }
}

// Loaded when first needed: most commands ask nothing, and Tab completion must be quick.
const library = () => import("@inquirer/prompts");

export const terminalPrompts: Prompts = {
  async pick<T extends string>(message: string, choices: Choice<T>[], start?: string, leaveNoTrace = false) {
    const { select } = await library();
    const first = choices.find((c) => c.value === start && !c.disabled) ?? choices.find((c) => !c.disabled);
    return (await ask<string>((context) => select<string>({ message, choices: choices.map(shown), default: first?.value, pageSize: 12, loop: false, theme }, { ...context, clearPromptOnDone: leaveNoTrace }))) as T | undefined;
  },
  async find(message, source) {
    const { search } = await library();
    return ask((context) => search<string>({ message, pageSize: 12, theme, source: async (text, { signal }) => (await source(text ?? "", signal)).map(shown) }, context));
  },
  async type(message, { start, check } = {}) {
    const { input } = await library();
    return ask(async (context) => (await input({ message, default: start, validate: (text) => check?.(text.trim()) ?? true }, context)).trim());
  },
  async secret(message) {
    const { password } = await library();
    return ask(async (context) => (await password({ message, mask: "*" }, context)).trim());
  },
};
