/**
 * Brings the lists of known model types in src/known.ts up to date with the engine images in use.
 *   npm run refresh-models             shows what would change
 *   npm run refresh-models -- --write  changes src/known.ts
 * Run it after the image tags in model-compose-standards/ and src/generate.ts were changed. It needs Docker and the images, but no GPU.
 */
import { execFile } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { defaultImage } from "./dist/index.js";

const FILE = new URL("src/known.ts", import.meta.url);
const ASK = `
import json, sys, logging, warnings
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
if sys.argv[1] == "sglang":
    from sglang.srt.models.registry import ModelRegistry
else:
    from vllm.model_executor.models.registry import ModelRegistry
from transformers.models.auto import modeling_auto as auto
names = set()
for mapping in ("MODEL_FOR_CAUSAL_LM_MAPPING_NAMES", "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES", "MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES"):
    for value in getattr(auto, mapping, {}).values():
        names.update([value] if isinstance(value, str) else value)
print("\\n@@" + json.dumps({"native": list(ModelRegistry.get_supported_archs()), "library": list(names)}))
`;
/** Types of llama.cpp that serve no text here: encoders, speech, helpers for another model, and those that keep no cache. */
const NOT_TEXT = `(unknown) arwkv7 bert clef clef-omni clef2 clip cohere_asr_v2 deepseek2-ocr dflash dream eagle3 eurobert gemma-embedding gemma-embedding2
  gemma4-assistant hrm_text jina-bert-v2 jina-bert-v3 kokoro limite llada llada-moe llama-embed mamba mamba2 modern-bert moshi neo-bert nomic-bert
  nomic-bert-moe paddleocr pockettts qwen3tts rnd1 rwkv6 rwkv6qwen2 rwkv7 sensenova_u1 t5 t5encoder tiny-voca vllm-decision2 wavtokenizer-dec zonos3`.split(/\s+/);

const inImage = (engine) => new Promise((done, failed) => {
  const image = defaultImage(engine);
  const run = execFile("docker", ["run", "--rm", "-i", "--pull", "never", "--network", "none", "--entrypoint", "python3", image, "-", engine], { maxBuffer: 1e8 }, (error, out, err) => {
    const line = out.split("\n").find((text) => text.startsWith("@@"));
    if (line) return done(JSON.parse(line.slice(2)));
    failed(new Error(/No such image/i.test(err) ? `${image} is not on this machine. Get it with: docker pull ${image}` : `${image} could not be asked. ${(err || String(error)).trim().slice(-400)}`));
  });
  run.stdin.end(ASK);
});

async function llamacpp() {
  const build = /b\d+$/.exec(defaultImage("llamacpp"))[0];
  const response = await fetch(`https://raw.githubusercontent.com/ggml-org/llama.cpp/${build}/src/llama-arch.cpp`);
  if (!response.ok) throw new Error(`The source of llama.cpp ${build} could not be read (${response.status}).`);
  const [names] = (await response.text()).split("LLM_ARCH_NAMES")[1].split("};");
  return [...names.matchAll(/\{\s*LLM_ARCH_\w+,\s*"([^"]+)"/g)].map((m) => m[1]).filter((name) => !NOT_TEXT.includes(name));
}

let text = readFileSync(FILE, "utf8");
const lists = [...text.matchAll(/words\(`([^`]*)`\)/g)].map((m) => m[1]);
const wrap = (names, indent) => names.reduce((lines, name) => {
  if (`${lines.at(-1)} ${name}`.length > 128) lines.push(indent + name);
  else lines[lines.length - 1] += lines.at(-1).trim() ? ` ${name}` : name;
  return lines;
}, [indent]).join("\n");

/** Puts a list in the place of the one at `at`, and tells what is different. */
function put(title, at, names, sort) {
  const before = lists[at].trim().split(/\s+/);
  const [come, gone] = [names.filter((n) => !before.includes(n)), before.filter((n) => !names.includes(n))];
  console.log(`${title}: ${names.length} types${come.length ? `\n  new: ${come.join(" ")}` : ""}${gone.length ? `\n  gone: ${gone.join(" ")}` : ""}${come.length + gone.length ? "" : ", nothing changed"}`);
  if (!(come.length + gone.length)) return;
  const [, indent, end] = /^\n( *)[^]*?\n( *)$/.exec(lists[at]);
  text = text.replace(lists[at], () => `\n${wrap(sort ? [...names].sort() : [...before.filter((n) => names.includes(n)), ...come], indent)}\n${end}`);
}

const jobs = [
  ...["sglang", "vllm"].map((engine, i) => [engine, inImage(engine).then(({ native, library }) => () => {
    put(`${engine}, own code`, 2 * i, [...new Set(native)], true);
    put(`${engine}, through Transformers`, 2 * i + 1, library.filter((n) => !native.includes(n)), true);
  })]),
  ["llama.cpp", llamacpp().then((names) => () => put("llama.cpp", 4, names, false))],
];
const results = await Promise.allSettled(jobs.map(([, job]) => job));
results.forEach((result, i) => {
  if (result.status === "fulfilled") result.value();
  else {
    console.error(`${jobs[i][0]}: left as it was. ${result.reason.message}`);
    process.exitCode = 1;
  }
});
if (process.argv.includes("--write")) {
  const [sglang, vllm] = ["sglang", "vllm"].map(defaultImage);
  // The date is only true when every list was read.
  if (!process.exitCode) text = text.replace(/ \* \S+sglang:\S+ and \S+vllm\S*:\S+ on \d{4}-\d\d-\d\d/, ` * ${sglang} and ${vllm} on ${new Date().toISOString().slice(0, 10)}`).replace(/build b\d+/, `build ${/b\d+$/.exec(defaultImage("llamacpp"))[0]}`);
  writeFileSync(FILE, text);
  console.log("Wrote src/known.ts. Look at new types of llama.cpp: those that are no text models belong in NOT_TEXT.");
} else console.log("Nothing was written. Add -- --write to change src/known.ts.");
