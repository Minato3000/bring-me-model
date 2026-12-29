/** Prompt size from an application's design. All values are token counts. */
export type PromptDesign =
  | { kind: "chat"; system: number; question: number; reply: number; turn: number }
  | { kind: "rag"; system: number; chunks: number; chunkSize: number; history: number; question: number }
  | { kind: "agent"; system: number; tools: number; task: number; call: number; result: number; step: number };

export function promptTokens(design: PromptDesign): number {
  for (const [name, value] of Object.entries(design)) {
    if (name !== "kind" && !(Number.isInteger(value) && (value as number) >= 0)) {
      throw new Error(`Prompt design value "${name}" must be a whole number of at least 0.`);
    }
  }
  switch (design.kind) {
    case "chat":
      return design.system + Math.max(0, design.turn - 1) * (design.question + design.reply) + design.question;
    case "rag":
      return design.system + design.chunks * design.chunkSize + design.history + design.question;
    case "agent":
      return design.system + design.tools + design.task + Math.max(0, design.step - 1) * (design.call + design.result);
  }
}
