import { Problem } from "./problem.js";
import { ENGINE_NAMES, type Engine, type Fit, type ModelInfo, type ParserNames, type Parsers } from "./types.js";

export type ParserKind = "tool" | "reasoning";

/** What the tested images know: SGLang v0.5.16 and vLLM v0.32.0. */
const NAMES: Record<"sglang" | "vllm", Record<ParserKind, string[]>> = {
  sglang: {
    tool: "apertus2509 cohere_command4 deepseekv3 deepseekv31 deepseekv32 deepseekv4 gemma4 gigachat3 glm45 glm47 gpt-oss hermes hunyuan inkling interns1 kimi_k2 lfm2 llama3 mimo minicpm5 minimax-m2 minimax-m3 mistral poolside_v1 pythonic qwen qwen3_coder step3 step3p5 trinity".split(" "),
    reasoning: "apertus2509 cohere_command4 deepseek-r1 deepseek-v3 deepseek-v4 gemma4 glm45 gpt-oss hunyuan inkling interns1 kimi kimi_k2 mimo minimax minimax-append-think minimax-m3 mistral nemotron_3 poolside_v1 qwen3 qwen3-thinking step3 step3p5".split(" "),
  },
  vllm: {
    tool: "apertus cohere_command3 cohere_command4 deepseek_v3 deepseek_v31 deepseek_v32 deepseek_v4 deepseek_v41 dots ernie45 functiongemma gemma4 gigachat3 glm45 glm47 granite granite-20b-fc granite4 hermes hunyuan_a13b hy_v3 hy_v4 inkling internlm jamba k2_horizon kimi_k2 kimi_k3 lfm2 ling3 llama3_json llama4_json llama4_pythonic longcat mimo minicpm5 minimax_m2 minimax_m3 mistral muse_glimmer olmo3 openai phi4_mini_json plamo3 poolside_v1 pythonic qwen3_coder qwen3_json qwen3_xml seed_oss step3 step3p5 xlam".split(" "),
    reasoning: "cohere_command3 cohere_command4 deepseek_r1 deepseek_v3 deepseek_v4 deepseek_v41 ernie45 gemma4 glm45 glm47 granite granite_thinking_parser holo2 hunyuan_a13b hy_v3 hy_v4 inkling k2_horizon kimi_k2 kimi_k3 ling3 mimo minicpmv minimax_m2 minimax_m2_append_think minimax_m3 mistral muse_glimmer nemotron_v3 olmo3 openai_gptoss plamo3 poolside_v1 qwen3 seed_oss step3 step3p5".split(" "),
  },
};

/** The parsers an engine offers; none for llama.cpp, which does this by itself. */
export const parserChoices = (engine: Engine, kind: ParserKind): string[] => (engine === "llamacpp" ? [] : NAMES[engine][kind]);

interface Template {
  /** Whether a text stands in the chat template. */
  has: (text: string) => boolean;
  like: (pattern: RegExp) => boolean;
  /** Whether it is a token of its own. */
  token: (text: string) => boolean;
  /** The switch for thinking, and whether it is on by itself. */
  thinking: "on" | "off" | null;
}

type Rule = [test: (t: Template) => boolean, sglang: string | null, vllm: string | null];

const glm = (t: Template) => t.has("[gMASK]<sop>") && t.token("<tool_call>") && t.thinking === "on";
const xmlCalls = (t: Template) => t.has("<function=") && t.has("<parameter=");

// The order and the tests follow SGLang v0.5.16 (parser/template_detection.py), the first match wins. Rules
// marked "ours" are for models it does not recognise. vLLM recognises none, so its names stand beside them.
const TOOL_RULES: Rule[] = [
  [(t) => t.has("<|channel>"), "gemma4", "gemma4"],
  [(t) => t.has("<|channel|>"), "gpt-oss", "openai"],
  [(t) => t.token("<|tool_calls_section_begin|>"), "kimi_k2", "kimi_k2"],
  [(t) => t.has("<mm:think>") || t.has("]<]minimax[>["), "minimax-m3", "minimax_m3"],
  [(t) => t.has("<minimax:tool_call>"), "minimax-m2", "minimax_m2"],
  // Ours: it only knows the ones that think.
  [(t) => t.has("[TOOL_CALLS]"), "mistral", "mistral"],
  [(t) => t.has("<｜DSML｜tool_calls>"), "deepseekv4", "deepseek_v4"],
  [(t) => t.has("<｜DSML｜function_calls>"), "deepseekv32", "deepseek_v32"],
  [(t) => t.has("<｜tool▁calls▁begin｜>") && t.has("```json"), "deepseekv3", "deepseek_v3"],
  [(t) => t.has("<｜tool▁calls▁begin｜>") && t.has("<｜tool▁sep｜>"), "deepseekv31", "deepseek_v31"],
  [(t) => t.has("<|tool_call_start|>") || t.token("<|tool_call_start|>"), "lfm2", "lfm2"],
  [(t) => glm(t) && t.like(/\{\{[-\s]*['"]<tool_call>['"]\s*\+\s*tc\.name/), "glm47", "glm47"],
  [(t) => glm(t) || (t.token("<arg_key>") && t.token("<arg_value>")), "glm45", "glm45"],
  [(t) => t.like(/Step-?3(?:\.|p)?[57]/i) || (t.has("reasoning_effort") && t.has("Reasoning: ") && xmlCalls(t)), "step3p5", "step3p5"],
  [(t) => t.has("<steptml:invoke"), "step3", "step3"],
  [xmlCalls, "qwen3_coder", "qwen3_coder"],
  // Ours: Qwen2.5 and Hermes write calls like Qwen3, but have no switch for thinking.
  [(t) => t.has("<tool_call>") && t.has('"arguments"'), "qwen", "hermes"],
  // Ours.
  [(t) => t.has("Environment: ipython") && t.has('"parameters"'), "llama3", "llama3_json"],
  [(t) => t.has("<|tool|>") && t.has("<|/tool|>"), null, "phi4_mini_json"],
];

const REASONING_RULES: Rule[] = [
  [(t) => t.has("<|channel>"), "gemma4", "gemma4"],
  [(t) => t.has("◁think▷"), "kimi", null],
  [(t) => t.has("reasoning_effort") && t.has("[THINK]"), "mistral", "mistral"],
  [(t) => t.has("<|channel|>"), "gpt-oss", "openai_gptoss"],
  [(t) => t.token("<|tool_calls_section_begin|>") && t.has("<think>"), "kimi_k2", "kimi_k2"],
  [(t) => t.has("truncate_history_thinking") && t.thinking === "on", "nemotron_3", "nemotron_v3"],
  [glm, "glm45", "glm45"],
  [(t) => t.has("<mm:think>"), "minimax-m3", "minimax_m3"],
  [(t) => t.has("<minimax:tool_call>"), "minimax", "minimax_m2"],
  [(t) => t.like(/Step-?3(?:\.|p)?[57]/i), "step3p5", "step3p5"],
  [(t) => t.has("enable_thinking") && t.has("<think>"), "qwen3", "qwen3"],
  [(t) => t.has("<｜DSML｜tool_calls>"), "deepseek-v4", "deepseek_v4"],
  [(t) => t.has("<｜Assistant｜>") && t.like(/\bthinking\b/) && t.has("</think>"), "deepseek-v3", "deepseek_v3"],
  [(t) => t.has("<｜Assistant｜>") && t.has("</think>"), "deepseek-r1", "deepseek_r1"],
  // Ours is stricter: these take everything for thoughts until they end, so a model that does not think would
  // seem to say nothing. Only where a reply begins with a thought.
  [(t) => t.like(/(assistant(\\n)?|<｜Assistant｜>)[^{}]{0,12}<think>/i), "deepseek-r1", "deepseek_r1"],
];

const pick = (rules: Rule[], template: Template): ParserNames => {
  const [, sglang, vllm] = rules.find(([test]) => test(template)) ?? [];
  return { ...(sglang ? { sglang } : {}), ...(vllm ? { vllm } : {}) };
};

/** Which parsers a model needs, from how its chat template writes tool calls and thoughts. Nothing is guessed: empty when it is not known. */
export function detectParsers(template: string, tokens: string[] = []): Parsers {
  const known = new Set(tokens);
  const like = (pattern: RegExp) => pattern.test(template);
  const thinking = !template.includes("enable_thinking") ? null
    : like(/if\s+not\s+enable_thinking\s+is\s+defined\s*-?%\}[^]*?set\s+enable_thinking\s*=\s*false/i) || like(/enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+true/) ? "off" : "on";
  const seen: Template = { has: (text) => template.includes(text), like, token: (text) => known.has(text), thinking };
  return { tool: pick(TOOL_RULES, seen), reasoning: pick(REASONING_RULES, seen) };
}

/** Reads the files that hold the template. `chat` is chat_template.jinja, `tokenizer` the contents of tokenizer_config.json. */
export function parsersOf(chat: string | null, tokenizer: Record<string, any> | null): Parsers {
  const inside = tokenizer?.chat_template;
  const template = chat ?? (Array.isArray(inside) ? inside.find((t) => t?.name === "default")?.template : inside);
  const tokens = Object.values(tokenizer?.added_tokens_decoder ?? {}).map((t: any) => String(t?.content));
  return typeof template === "string" ? detectParsers(template, tokens) : { tool: {}, reasoning: {} };
}

/** "auto" takes the one found for the model, "none" leaves it out, and a name is used as it is. */
export function parserFor(model: Pick<ModelInfo, "parsers">, engine: Engine, kind: ParserKind, choice = "auto", ownImage = false): string | null {
  if (engine === "llamacpp" || choice === "none") return null;
  if (choice === "auto") return model.parsers?.[kind][engine] ?? null;
  const field = kind === "tool" ? "Tool calls" : "Thinking";
  if (!/^[\w.-]+$/.test(choice) || (!ownImage && !NAMES[engine][kind].includes(choice))) {
    throw new Problem("INPUT", `${ENGINE_NAMES[engine]} has no ${kind === "tool" ? "tool" : "reasoning"} parser named "${choice}".`, { next: `Use auto, none, or one of: ${NAMES[engine][kind].join(", ")}.`, field });
  }
  return choice;
}

/** A choice that another engine does not know goes back to the one found for the model. */
export const parserChoice = (engine: Engine, kind: ParserKind, choice: string): string =>
  choice === "none" || parserChoices(engine, kind).includes(choice) ? choice : "auto";

/** How replies are read, from the files as made; empty where it does not apply. */
export function parserText(compose: string, { fit }: { fit: Pick<Fit, "engine" | "kind"> }): string {
  if (fit.kind !== "text" && fit.kind !== "image") return "";
  if (fit.engine === "llamacpp") return "llama.cpp reads tool calls and thoughts by itself";
  const name = (flag: string) => new RegExp(`${flag}[=\\s"-]+([\\w.-]+)`).exec(compose)?.[1];
  const [tool, thoughts] = [name("--tool-call-parser"), name("--reasoning-parser")];
  return `${tool ? `tool calls read as ${tool}` : "tool calls stay plain text"}, ${thoughts ? `thoughts kept apart as ${thoughts}` : "no separate thoughts"}${compose.includes("--enable-deterministic-inference") ? ", same answer every time" : ""}`;
}
