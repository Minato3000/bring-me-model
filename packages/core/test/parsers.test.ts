import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { checkFit, fetchModel, generate, parserFor, presetSpecs, type Engine, type GpuTable } from "../src/index.js";
import { detectParsers, parsersOf } from "../src/parsers.js";

const file = (name: string) => readFileSync(new URL(`../../../${name}`, import.meta.url), "utf8");
const specs = presetSpecs(JSON.parse(file("data/gpus.json")) as GpuTable, "L40S", 1);
const CALL = '<tool_call>{"name": <name>, "arguments": <args>}</tool_call>';

// Pieces of the real templates. What they lead to was compared with SGLang v0.5.16 for 39 models.
describe("parsers from a chat template", () => {
  it.each([
    ["Qwen2.5", CALL, [], "qwen", "hermes", undefined],
    ["Qwen3", `${CALL}{%- if enable_thinking is defined and enable_thinking is false %}<think>\\n\\n</think>`, [], "qwen", "hermes", "qwen3"],
    ["Qwen3 Coder", "<tool_call><function=x><parameter=y>", [], "qwen3_coder", "qwen3_coder", undefined],
    ["QwQ", `${CALL}{{ '<|im_start|>assistant\\n<think>\\n' }}`, [], "qwen", "hermes", "deepseek-r1"],
    ["Gemma 4", "<|channel>thought", [], "gemma4", "gemma4", "gemma4"],
    ["gpt-oss", "<|channel|>analysis", [], "gpt-oss", "openai", "gpt-oss"],
    ["Llama 3.1", 'Environment: ipython {"name": x, "parameters": y}', [], "llama3", "llama3_json", undefined],
    ["Mistral", "[TOOL_CALLS] [", [], "mistral", "mistral", undefined],
    ["DeepSeek R1 0528", "<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁sep｜>```json {% content.split('</think>') %}", [], "deepseekv3", "deepseek_v3", "deepseek-r1"],
    ["Kimi K2, which does not think", "<|im_middle|>", ["<|tool_calls_section_begin|>"], "kimi_k2", "kimi_k2", undefined],
    // It can think when asked to: taking all for thoughts would hide its plain answers.
    ["Granite", "{% if thinking %}Write thoughts between <think></think>{% endif %}", [], undefined, undefined, undefined],
    ["Gemma 3", "<start_of_turn>model", [], undefined, undefined, undefined],
  ])("%s", (_, template, tokens, sglang, vllm, reasoning) => {
    const found = detectParsers(template, tokens);
    expect([found.tool.sglang, found.tool.vllm, found.reasoning.sglang]).toEqual([sglang, vllm, reasoning]);
  });

  it("reads the template from either file, and the usual one of several", () => {
    expect(parsersOf(CALL, null).tool.sglang).toBe("qwen");
    expect(parsersOf(null, { chat_template: [{ name: "tool_use", template: "x" }, { name: "default", template: CALL }] }).tool.sglang).toBe("qwen");
    expect(parsersOf(null, {})).toEqual({ tool: {}, reasoning: {} });
  });
});

describe("parsers in the files", async () => {
  const config = { architectures: ["Qwen2ForCausalLM"], num_hidden_layers: 28, num_attention_heads: 28, num_key_value_heads: 4, hidden_size: 3584, vocab_size: 152064, max_position_embeddings: 32768 };
  const hub = (broken: boolean) => (async (url: string) => url.includes("/api/") ? Response.json({
    sha: "a".repeat(40), safetensors: { parameters: { BF16: 7615616512 }, totalFileSize: 15231299640 }, siblings: ["config.json", "tokenizer_config.json", "model.safetensors"].map((rfilename) => ({ rfilename })),
  }) : url.endsWith("/tokenizer_config.json") ? (broken ? new Response("", { status: 500 }) : Response.json({ chat_template: CALL })) : Response.json(config)) as typeof fetch;
  const model = await fetchModel("o/Q-7B", { fetch: hub(false) });
  const command = (engine: Engine, options = {}) => generate(file(`model-compose-standards/${engine === "vllm" ? "compose.vllm" : "compose"}.yaml`), model, checkFit(model, specs, { engine }), options).compose;

  it("names the parser of each engine, and determinism only when asked for", () => {
    expect(command("sglang")).toMatch(/--tool-call-parser=qwen\n/);
    expect(command("sglang")).not.toMatch(/reasoning-parser|auto-tool-choice|deterministic/);
    expect(command("sglang", { deterministic: true })).toMatch(/--enable-deterministic-inference/);
    expect(command("vllm", { deterministic: true })).toMatch(/--tool-call-parser=hermes\n[^]*--enable-auto-tool-choice/);
    expect(command("vllm", { deterministic: true })).not.toMatch(/deterministic/);
    expect(command("vllm", { toolParser: "none" })).not.toMatch(/tool/);
  });

  it("leaves one given as an engine option alone", () => {
    expect(command("sglang", { engineOptions: ["--tool-call-parser", "hermes"] }).match(/tool-call-parser/g)).toHaveLength(1);
  });

  it("refuses a name the engine does not know, unless the image is one's own", () => {
    expect(() => parserFor(model, "sglang", "tool", "llama3_json")).toThrow(/SGLang has no tool parser named/);
    expect(parserFor(model, "sglang", "tool", "brand_new", true)).toBe("brand_new");
    expect(() => parserFor(model, "sglang", "tool", "x y", true)).toThrow();
  });

  it("plans a model whose template cannot be read", async () => {
    const plain = await fetchModel("o/Q-7B", { fetch: hub(true) });
    expect(plain.parsers).toBeUndefined();
    expect(checkFit(plain, specs).fits).toBe(true);
  });
});
