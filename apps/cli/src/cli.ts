import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import {
  answer,
  benchmarkCapacity,
  benchmarkCommand,
  benchmarkName,
  canGenerate,
  compareHardware,
  contextChoices,
  DEFAULT_TARGETS,
  deploymentFiles,
  findQuantized,
  quantizations,
  weightBits,
  fetchModel,
  lacksMemory,
  parserText,
  filesTogether,
  Problem,
  problemOf,
  planCapacity,
  planTogether,
  REQUEST_WORDS,
  promptTokens,
  rankSettings,
  readBenchmark,
  searchModels,
  spareSlots,
  type BenchmarkResult,
  type GpuTable,
  type HardwareOption,
  type ModelKind,
  type Parallel,
  type PromptDesign,
  type Setting,
} from "@bring-me-model/core";
import { actOnServer, findFolder, findServer, openStore, readManifests, loadDeployment, modelOf, overviews, promisedMiB, realSystem, runAction, runBenchmark, runServiceBenchmark, type Action } from "@bring-me-model/runner";
import {
  answering,
  type Io,
  OPTIONS,
  type Values,
  number,
  probe,
  data,
  presets,
  isCustomGpu,
  gpuTable,
  machine,
  engineOf,
  ADDED,
  storedBenchmarks,
  sizeOf,
  needs,
  rankOptions,
  hub,
  readModel,
  makePlan,
  explain,
  fail,
  report,
  askKey,
  askOnTerminal,
  apiKeyOf,
  writeFolder,
  baselineOf,
} from "./common.js";
import { changeCommand, configCommand, connectCommand, doctorCommand, gpusCommand, listCommand, modelsCommand, removeCommand, runCommand, statsCommand, statusJson, tryCommand } from "./manage.js";
import { complete, completionScript } from "./completion.js";
import { guided } from "./guided.js";
import { issueCommand, type About } from "./issue.js";
import { opening, version } from "./opening.js";
import { isLeaving } from "./prompts.js";

export const USAGE = `Load a model and manage it, on this machine:
  bring-me-model                                  asks what you want, step by step
  bring-me-model run <model>                      check it, show the plan, ask, then download and start it
  bring-me-model --model <model> --port 8000      the same
  bring-me-model list                             every model server here, and how it is doing
  bring-me-model try <name> "Hello"               send one prompt
  bring-me-model connect <name> [--show-key]      address, port, model name, key and code for your own app
  bring-me-model stats <name> [--watch]           requests running and waiting, and tokens per second
  bring-me-model status|logs|stop|up|restart|down <name>
  bring-me-model change <name> --context 16k      other settings for the same model
  bring-me-model change <name> --api-key generate another API key, and nothing else (env: your own, in BMM_API_KEY)
  bring-me-model switch <name> <model>            another model with the same name, port and key
  bring-me-model remove <name>                    delete a deployment; its model stays
  bring-me-model models [remove <model>]          downloaded models
  bring-me-model gpus [--watch]                   GPU memory, and what uses it
  bring-me-model doctor                           is this machine ready?
  bring-me-model issue ["what happened"] [--log NAME]  tell us about a problem, or ask for a model, on GitHub
  bring-me-model config [folder|models|files|port|engine VALUE]  where files are kept, and your defaults

  list, status, logs, try, connect, stats, up, stop and restart also work with SGLang, vLLM and llama.cpp servers in Docker
  that were made without bring-me-model. Those are never changed or deleted.

  <model> is a full name such as Qwen/Qwen3-8B, or words to choose from a list.
  run, change and switch take the options below that describe the model, the need and the server, and:
    --name NAME         what to call it (default: from the model), e.g. chat
    --gpu-id LIST       GPUs to use, numbered as in gpus, e.g. 1 or 0,1 (default: free ones)
    --memory AMOUNT     GiB or percent of each GPU, e.g. 26 or 55% (default: all that is free). Others can
                        then use the rest, and a GPU in use is taken when it has that much free
    --dry-run           show the plan and change nothing
    --no-start          run only: write the files, and download and start nothing
    --yes, -y           do not ask; for scripts, with every command that asks
    -- OPTIONS          passed to the engine as they are, last on the line; not part of the estimate
  change also takes a setting back with the value default, or --no- before a switch, as in --no-fp8-kv.
  completion bash, zsh or fish prints what makes Tab complete commands, names and options. Put it in your shell's file:
    ~/.bashrc    eval "$(bring-me-model completion bash)"
    ~/.zshrc     eval "$(bring-me-model completion zsh)"
    ~/.config/fish/config.fish    bring-me-model completion fish | source
  --json works with list, status, connect, stats, gpus, models, doctor and config.

Which question do you have?
  I have a GPU and a model: what can it do?          plan <model>
  I have a GPU, a model and a need: which settings?  settings <model> --users 50
  I have a model and a need: what hardware?          size <model> --users 500
  I have a model: how do GPUs compare?               compare <model>
  I have several models: can they share my GPUs?     together <model> <model>

A need is --requests (at the same moment) or --users (people, see --active-share).

Usage:
  bring-me-model probe [--out FILE]
  bring-me-model plan <organisation/model> [options]
  bring-me-model settings <organisation/model> [options]
  bring-me-model size <organisation/model> (--requests N | --users N) [options]
  bring-me-model compare <organisation/model> [--gpus NAMES] [--gpu-count N] [options]
  bring-me-model contexts <organisation/model>
  bring-me-model quantized <organisation/model>
  bring-me-model generate <organisation/model> [options]
  bring-me-model together <model,need> <model,need> ... [--out DIR] [options]
  bring-me-model download|up|stop|restart|down|status <name or folder>
  bring-me-model logs <name or folder> [--follow]
  bring-me-model benchmark <name or folder> [--input N --output N] [options]
  bring-me-model benchmark <folder> --command (sizes as above) [--requests N]
  bring-me-model benchmarks add <file> [--folder DIR]
  bring-me-model benchmarks list
  bring-me-model prompt-size chat|rag|agent [sizes]
  bring-me-model search <words> [--kind KIND] [--specs FILE | --gpu NAME]

download, up, stop, restart, down and benchmark show what they will do and ask first.
They act only on what run, generate or together made. up and restart wait until the server is ready, and say why
if it is not. logs ends with the likely cause of a failure. Keys are never shown.

Any command: --verbose adds the technical details to an error.

Models that take text, images and text, or speech, and embedding models are recognised by themselves.
A model that is not plain text has its own typical request: see --images and --audio-seconds.

Machine and model:
  --specs FILE          machine report from probe (default: probe this machine); preferred
  --gpu NAME            GPU preset instead of a report, e.g. L40S: assumes empty GPUs, probes nothing
  --gpu-count N         GPUs in the preset: 1 (default), 2, 4 or 8, e.g. 4
  --gpu-memory GB       with --gpu-bandwidth GB/s: a GPU that is not listed, from its data sheet,
  --gpu-bandwidth GB/s  named by --gpu, e.g. --gpu "Next GPU" --gpu-memory 192 --gpu-bandwidth 6000
  --gpus NAMES          size and compare: only these GPUs, e.g. L40S,H200 (default: all listed)
  --engine NAME         sglang, vllm or best, e.g. vllm. plan and generate use sglang unless told;
                        best also picks the parallel mode. The other commands try both.
                        GGUF models always use llama.cpp, on one GPU
  --context N           context length, e.g. 8k, 32k or 32768 (default 32k); see contexts
  --parallel MODE       auto (default: split only as far as needed), tensor (one copy split
                        over the GPUs), data (a copy on each GPU) or both, e.g. data
  --tp N                GPUs one copy is split across (default: from the mode), e.g. 2
  --dp N                copies of the model (default: from the mode), e.g. 2
  --weights N           bits per weight of the model you named: 16, 8 or 4. The engine makes 8-bit weights
                        while loading; 4-bit is only calculated. Ready-made versions are models of
                        their own: see quantized, and name the one you want
  --gguf NAME           which version of a GGUF model, e.g. Q4_K_M (default); see quantized
  --fp8-kv              FP8 KV cache: half the KV memory, check output quality (vLLM)

Requirements:
  --requests N          requests that must run at the same time, e.g. 12
  --users N             people to serve, instead of --requests, e.g. 50
  --active-share P      percent of them active at the busiest time (default 100), e.g. 20
  --input N             typical prompt tokens (default 4000)
  --output N            typical reply tokens (default 500)
  --images N            image models: images in each request, at 1024 x 1024 (default 1)
  --audio-seconds N     speech models: length of a recording (default 30)
  --workload NAME       sample sizes instead of those: chat, rag or coding
  --input-letters N     instead of --input: letters, at about 4 per token in English, e.g. 16000
  --output-letters N    instead of --output, e.g. 2000
  --min-speed N         slowest acceptable tokens/s per request (default 20)
  --rate N              requests per minute from one active user (default 1)
  --measured-speed N    tokens/s per request from your own benchmark, e.g. 35
  --measured-requests N requests running during that benchmark, e.g. 8
  --benchmark FILE      a result from the benchmark command, e.g. qwen/benchmark-4000-500.json
  --first-token N       longest acceptable seconds to the first token (default 3), e.g. 2
  --image NAME          engine image, if not the baseline's, e.g. vllm/vllm-openai:v0.32.0-cu129
  --explain             show how the figures were worked out, in words and then formulas

plan, settings, size and compare:
  --json                print the full result as JSON

generate only:
  --out DIR             output folder (default: ./<model-name>), e.g. deploy/qwen
  --port N              host port (default 11502), e.g. 11510
  --environment NAME    used in the project name (default prod), e.g. staging
  --served-name NAME    model name clients use, e.g. qwen
  --model-path PATH     folder that will hold the models (default ./models), e.g. /data/models
  --max-running N       running-request limit, per copy, e.g. 16
  --api-key MODE        generate (default: a new random key), none, or env to use BMM_API_KEY
  --max-queued N        refuse requests beyond this many waiting (SGLang; default: all wait), e.g. 64
  --trust-remote-code   allow code shipped with the model, after reviewing it
  --tool-parser NAME    how tool calls are read, for agents and coding tools: auto (default: the one
                        for the model), none, or a name the engine knows, e.g. qwen
  --reasoning-parser NAME  how thoughts are kept apart from the answer: auto (default), none or a name
  --deterministic       same prompt, same answer more often, but slower (SGLang; default: off)
  --force               overwrite existing files

together only: a model and its own need, joined by commas without spaces, e.g.
  together Qwen/Qwen2.5-7B-Instruct,users=50 BAAI/bge-m3,requests=20,engine=vllm --gpu L40S
  Keys: requests, users, active-share, input, output, images, audio-seconds, context, engine, weights,
  served-name. Options given with -- apply to every model. Files are written only with --out; each model
  gets its own port (from --port up) and its own API key (--api-key env reads BMM_API_KEY_1, _2 ...).

search only:
  --kind KIND           only text, image, embedding or speech (default: every kind)

benchmark only:
  --model NAME          which model, in a folder made by together
  --min-speed N         target tokens/s per request (default 20)
  --first-token N       target seconds to the first token (default 3)
  --max-concurrency N   highest load to try, e.g. 64
  --recording FILE      a speech model: what to transcribe. An embedding model takes --input, and no targets
  --command             print a command that uses the engine's own benchmark tool, and run nothing;
                        random prompts, up to --requests at once (default: the running-request limit)
  --out FILE            result file (default: inside the folder), e.g. result.json

benchmarks: results for exactly the same model, engine, GPUs and sizes are used by every question.
  add FILE              check a result and keep it with the others, or in --out DIR
  --folder DIR          the deployment it ran on; needed for a file from the --command tool

prompt-size sizes, in tokens:
  chat   --system --question --reply --turn
  rag    --system --chunks --chunk-size --history --question
  agent  --system --tools --task --call --result --step

A model that needs permission asks for your Hugging Face key; in a script, put it in HF_TOKEN. It is not stored.`;

async function quantizedCommand(id: string, io: Io): Promise<number> {
  const model = await readModel(id, io);
  if (model.gguf) {
    io.out(`${id} holds these GGUF versions, for llama.cpp. Choose one with --gguf NAME; ${model.gguf.version} is used unless told.`);
    for (const { name, bytes } of model.gguf.versions) io.out(`  ${name.padEnd(18)} ${(bytes / 2 ** 30).toFixed(1)} GiB`);
    return 0;
  }
  const current = weightBits(model.config);
  io.out(`${id} is published ${current === null ? "quantized" : `at ${current} bits per weight`}.`);
  const ways = await quantizations(model, hub(io));
  if (ways.some((q) => !q.id)) io.out(`\nWith --weights 8 the engine makes FP8 weights of ${id} while loading.`);
  if (current === 16) io.out("\nReady-made versions are models of their own. To use one, name it instead.");
  for (const bits of [8, 4] as const) {
    const hits = await findQuantized(id, bits, hub(io));
    io.out(`\nReady-made ${bits}-bit versions${hits.length ? ":" : ": none found."}`);
    for (const hit of hits.slice(0, 5)) io.out(`  ${hit.id}  (${hit.downloads} downloads, licence ${hit.licence ?? "unknown"})`);
  }
  return 0;
}

const ACTIONS: Record<string, Action> = {
  download: "download", up: "up", stop: "stop", restart: "restart", down: "down", status: "ps", logs: "logs",
};

function promptSize(kind: string | undefined, values: Values): number {
  const need = (name: keyof Values): number => {
    const text = values[name] as string | undefined;
    if (text === "0") return 0;
    const value = number(text, name);
    if (value === undefined) throw new Error(`prompt-size ${kind} needs --${name}.`);
    return value;
  };
  let design: PromptDesign;
  if (kind === "chat") {
    design = { kind, system: need("system"), question: need("question"), reply: need("reply"), turn: need("turn") };
  } else if (kind === "rag") {
    design = {
      kind, system: need("system"), chunks: need("chunks"), chunkSize: need("chunk-size"),
      history: need("history"), question: need("question"),
    };
  } else if (kind === "agent") {
    design = {
      kind, system: need("system"), tools: need("tools"), task: need("task"),
      call: need("call"), result: need("result"), step: need("step"),
    };
  } else {
    throw new Error("prompt-size needs chat, rag or agent.");
  }
  return promptTokens(design);
}

async function loadTestCommand(folder: string, values: Values, io: Io): Promise<number> {
  const { manifest } = modelOf(await loadDeployment(folder, io.system ?? realSystem), values.model);
  if (manifest.kind === "embedding" || manifest.kind === "speech") return await serviceTestCommand(folder, manifest.kind, values, io);
  const preset = values.workload ? presets.workloads[values.workload] : presets.defaults;
  if (!preset) throw new Error(`Unknown workload "${values.workload}".`);
  const inputTokens = sizeOf(values, "input") ?? preset.inputTokens;
  const outputTokens = sizeOf(values, "output") ?? preset.outputTokens;
  if (values.command) return await printBenchmarkCommand(folder, inputTokens, outputTokens, values, io);
  const file = values.out ?? join(folder, `benchmark-${inputTokens}-${outputTokens}.json`);
  if (existsSync(file) && !values.force) throw new Error(`${file} already exists. Use --force to overwrite.`);
  const result = await runBenchmark(
    folder,
    {
      inputTokens,
      outputTokens,
      model: values.model,
      targets: {
        minTokensPerSecond: number(values["min-speed"], "min-speed", false) ?? DEFAULT_TARGETS.minTokensPerSecond,
        maxFirstTokenSeconds: number(values["first-token"], "first-token", false) ?? DEFAULT_TARGETS.maxFirstTokenSeconds,
      },
      maxConcurrency: number(values["max-concurrency"], "max-concurrency"),
      fetch: io.fetch,
      onProgress: (partial) => writeFileSync(file, JSON.stringify(partial, null, 2)),
    },
    { system: io.system ?? realSystem, confirm: io.confirm ?? askOnTerminal, log: io.out },
  );
  if (!result) return 1;
  writeFileSync(file, JSON.stringify(result, null, 2));
  io.out(`Saved ${file}. Use it with: bring-me-model plan ${result.model} --benchmark ${file}`);
  return 0;
}

/** For models that answer all at once. */
async function serviceTestCommand(folder: string, kind: "embedding" | "speech", values: Values, io: Io): Promise<number> {
  if (values.command) throw new Error("The engines' own tools are used for models that write text only. Leave out --command to test this one.");
  const inputTokens = kind === "embedding" ? sizeOf(values, "input") ?? presets.kinds.embedding.inputTokens : undefined;
  let recording = values.recording;
  if (kind === "speech" && !recording) {
    recording = await io.prompts?.type("A recording to test with, such as speech.wav:");
    if (!recording) throw new Problem("INPUT", "A speech model is tested with a recording of yours.", { next: "Add --recording FILE, with a typical length." });
  }
  const file = values.out ?? join(folder, `benchmark-${kind === "embedding" ? inputTokens : "speech"}.json`);
  if (existsSync(file) && !values.force) throw new Error(`${file} already exists. Use --force to overwrite.`);
  const result = await runServiceBenchmark(folder, { inputTokens, recording, model: values.model, maxConcurrency: number(values["max-concurrency"], "max-concurrency"), fetch: io.fetch },
    { system: io.system ?? realSystem, confirm: io.confirm ?? askOnTerminal, log: io.out });
  if (!result) return 1;
  writeFileSync(file, JSON.stringify(result, null, 2));
  io.out(`Saved ${file}. It is for you to read: estimates do not use it.`);
  return 0;
}

async function printBenchmarkCommand(folder: string, inputTokens: number, outputTokens: number, values: Values, io: Io): Promise<number> {
  const deployment = await loadDeployment(folder, io.system ?? realSystem);
  const served = modelOf(deployment, values.model);
  const { manifest, contextLength, maxRunning, dpSize, service } = served;
  const keyName = deployment.models.length > 1 ? `API_KEY_${deployment.models.indexOf(served) + 1}` : undefined;
  if (inputTokens + outputTokens > contextLength) throw new Error(`Input plus output is above the context length of ${contextLength}.`);
  const limit = maxRunning === null ? null : Math.max(1, (maxRunning - spareSlots(manifest.engine)) * dpSize);
  const requests = number(values.requests, "requests") ?? limit ?? 16;
  io.out(`# Run in ${deployment.folder} while the server is running. It keeps the GPU busy for some minutes.`);
  if (limit !== null && requests > limit) io.out(`# This server runs ${limit} at once; the rest of ${requests} would only wait in its queue.`);
  io.out(benchmarkCommand({ engine: manifest.engine, model: manifest.model, servedName: manifest.servedName, service, keyName, inputTokens, outputTokens, requests }));
  return 0;
}

const benchmarkText = (b: BenchmarkResult): string => {
  const best = benchmarkCapacity(b.steps, DEFAULT_TARGETS);
  const gpus = `${b.gpuNames.length} x ${b.gpuNames[0] ?? "unknown GPU"}`;
  return (
    `${b.model}, ${b.engine}, ${gpus}, context ${b.contextLength}, ${b.inputTokens} + ${b.outputTokens} tokens: ` +
    (best ? `${best.concurrency} at once at ${best.tokensPerSecondMean.toFixed(1)} tokens/s` : "no tested load met the targets")
  );
};

async function benchmarksCommand([action, file, ...more]: string[], values: Values, io: Io): Promise<number> {
  if (action === "list" && !file) {
    const stored = storedBenchmarks();
    if (values.json) io.out(JSON.stringify(stored, null, 2));
    else {
      io.out(`Largest load at ${DEFAULT_TARGETS.minTokensPerSecond} tokens/s or more, first token within ${DEFAULT_TARGETS.maxFirstTokenSeconds} s:`);
      for (const b of stored) io.out(`  ${benchmarkText(b)}${b.origin === "community" ? "  (provided by a user)" : ""}`);
    }
    return 0;
  }
  if (action !== "add" || !file || more.length) throw new Error("Use: benchmarks list, or benchmarks add <file> [--folder DIR].");
  let setup = null;
  if (values.folder) {
    const { manifest: m, image, contextLength, tpSize, dpSize } = modelOf(await loadDeployment(values.folder, io.system ?? realSystem), values.model);
    setup = {
      model: m.model, revision: m.revision, engine: m.engine, image, kvCacheDtype: m.kvCacheDtype, ...(m.quantization ? { quantization: m.quantization } : {}),
      contextLength, gpuNames: m.gpuNames, tpSize, dpSize,
    };
  }
  const result = readBenchmark(readFileSync(file, "utf8"), setup);
  const folder = values.out ?? ADDED;
  const target = join(folder, benchmarkName(result));
  if (existsSync(target) && !values.force) throw new Error(`${target} already exists. Use --force to replace it.`);
  mkdirSync(folder, { recursive: true });
  writeFileSync(target, `${JSON.stringify(result, null, 2)}\n`);
  io.out(benchmarkText(result));
  io.out(`Saved ${target}.${values.out ? "" : " Plans for this exact setup now use it. To share it, add the file to data/benchmarks/community with a pull request: https://github.com/Minato3000/bring-me-model"}`);
  return 0;
}

async function search(query: string, values: Values, io: Io): Promise<number> {
  const token = io.env.HF_TOKEN || undefined;
  const kind = values.kind as ModelKind | undefined;
  if (kind && !["text", "image", "embedding", "speech"].includes(kind)) throw new Error("--kind must be text, image, embedding or speech.");
  const hits = await searchModels(query, { token, fetch: io.fetch, kind, limit: 10 });
  if (!hits.length) {
    io.out("No models found.");
    return 0;
  }
  const table = gpuTable(values);
  const specs = machine(values, table);
  io.out("Search results are unreviewed; models that can run here come first. Downloads say nothing about quality.");
  for (const hit of hits) {
    let verdict: string;
    if (hit.use !== "yes") verdict = "cannot run on the engines used here";
    else try {
      const model = await fetchModel(hit.id, { token, fetch: io.fetch });
      const plan = planCapacity(model, specs, table, presets, {
        engine: model.gguf ? undefined : engineOf(values) ?? "sglang",
        contextLength: number(values.context, "context"),
        parallel: values.parallel as Parallel | undefined,
        tpSize: number(values.tp, "tp"),
        dpSize: number(values.dp, "dp"),
      });
      verdict = plan.fit.fits
        ? `fits, about ${plan.expectedRequests.value} ${REQUEST_WORDS[plan.fit.kind]} at once on ${plan.fit.gpuIds.length} GPU(s)` +
          (plan.fit.unverified ? " (rough: its memory use is not confirmed)" : "")
        : lacksMemory(plan.fit) ? "does not fit" : "cannot run on the engine versions used here";
    } catch (error) {
      verdict = `not checked: ${problemOf(error).title}`;
    }
    io.out(`\n${hit.id}  (${hit.what}, licence ${hit.licence ?? "unknown"}, ${hit.downloads} downloads${hit.gated ? ", gated" : ""})`);
    io.out(`  ${verdict}`);
  }
  return 0;
}

const settingText = ({ engine, plan: { fit } }: Setting): string =>
  `--engine ${engine} --tp ${fit.tpSize} --dp ${fit.dpSize}, ${fit.gpuIds.length || 1} GPU(s)`;

function capacityText({ capacity, plan }: Setting): string {
  const { expectedRequests, theoreticalRequests, expectedUsers } = capacity;
  return `Expect ${expectedRequests} requests at once (${plan.speedBasis}), hardware limit ${theoreticalRequests}; about ${expectedUsers} active users`;
}

const SPLIT = "Splits a copy over GPUs: traffic between them is not in the estimate, so expect less.";

const ESTIMATE =
  "Estimates scale one benchmark (Qwen2.5-7B on an L40S) to this model and GPU. Benchmark before relying on them.";

async function settingsCommand(id: string, values: Values, io: Io): Promise<number> {
  const table = gpuTable(values);
  const specs = machine(values, table);
  const settings = rankSettings(await readModel(id, io, values), specs, table, presets, rankOptions(values));
  const code = settings[0]!.answer.verdict === "no" ? 2 : 0;
  if (values.json) {
    io.out(JSON.stringify(settings, null, 2));
    return code;
  }
  io.out(settings[0]!.answer.headline);
  io.out(settings[0]!.answer.because);
  io.out("\nSettings, best first:");
  settings.forEach((s, i) => {
    io.out(`\n${i + 1}. ${settingText(s)}: ${s.answer.verdict}`);
    io.out(`   ${s.plan.fit.fits ? capacityText(s) : s.plan.fit.errors.join(" ")}`);
    if (s.plan.fit.fits && s.plan.fit.tpSize > 1) io.out(`   ${SPLIT}`);
  });
  io.out(`\n${ESTIMATE}`);
  return code;
}

/** size: hardware for a need. compare: what each GPU does, without one. */
async function hardwareCommand(command: "size" | "compare", id: string, values: Values, io: Io): Promise<number> {
  if (values.specs) throw new Error(`${command} is for choosing hardware, so it takes no --specs. Use settings for this machine.`);
  if (values.gpu !== undefined && !isCustomGpu(values)) throw new Error("Use --gpus to choose which GPUs to consider.");
  const needed = values.requests !== undefined || values.users !== undefined;
  if (command === "size" && !needed) throw new Error("size needs --requests or --users.");
  if (command === "compare" && needed) throw new Error("compare takes no need; use size with --requests or --users.");
  const table = gpuTable(values);
  const count = number(values["gpu-count"], "gpu-count");
  const { options, rejected } = compareHardware(await readModel(id, io, values), table, presets, {
    ...rankOptions(values),
    gpus: values.gpus?.split(",").map((name) => name.trim()).filter(Boolean),
    count: count ?? (command === "compare" ? 1 : undefined),
  });
  if (values.json) {
    io.out(JSON.stringify({ options, rejected }, null, 2));
    return options.length ? 0 : 2;
  }
  const best = options[0];
  if (command === "size") {
    const { requests, users, activeShare = 1 } = needs(values);
    io.out(`Need: ${users === undefined ? `${requests} requests at once` : `${Math.ceil(users * activeShare)} active users`}`);
  }
  if (!best) io.out(`No. None of these GPUs can run ${id} as asked.`);
  else {
    io.out(
      command === "size"
        ? `Fewest GPUs: ${hardwareText(best)}`
        : `Most requests at once: ${best.gpusPerServer} x ${best.gpu}.`,
    );
  }
  options.forEach((o, i) => {
    io.out(`\n${i + 1}. ${command === "size" ? hardwareText(o) : `${o.gpusPerServer} x ${o.gpu}`}`);
    io.out(`   Each server: ${settingText(o.setting)}. ${capacityText(o.setting)}`);
    if (o.setting.plan.fit.tpSize > 1) io.out(`   ${SPLIT}`);
  });
  if (rejected.length) io.out("\nCannot run it:");
  for (const r of rejected) io.out(`  ${r.gpu}: ${r.reason}`);
  if (best) io.out(`\n${ESTIMATE} Prices are not considered. Several servers assume an evenly shared load.`);
  return best ? 0 : 2;
}

function hardwareText({ gpu, gpusPerServer, servers }: HardwareOption): string {
  const { atLeast, expected } = servers!;
  return `${expected} server(s) of ${gpusPerServer} x ${gpu}${expected === atLeast ? "" : ` (at the very least ${atLeast})`}`;
}

async function contextsCommand(id: string, io: Io): Promise<number> {
  const choices = contextChoices(await readModel(id, io), presets);
  io.out(`Context lengths for ${id}:`);
  for (const { tokens, enabled } of choices) {
    const size = tokens % 1024 === 0 ? `${tokens / 1024}k` : String(tokens);
    io.out(`  --context ${size.padEnd(7)} ${tokens} tokens${enabled ? "" : "  (above this model's maximum)"}`);
  }
  return 0;
}

const OWN = ["requests", "users", "active-share", "input", "output", "images", "audio-seconds", "context", "engine", "weights", "served-name"];

/** Several models on the same GPUs, each written as model,key=value,... */
async function togetherCommand(list: string[], values: Values, io: Io): Promise<number> {
  if (values.engine === "best") throw new Error("Name an engine for each model; together does not choose one.");
  if (values["served-name"]) throw new Error("Give served-name to one model, as in org/model,served-name=chat.");
  if (values.parallel || values.tp || values.dp) throw new Error("Each model stays on one GPU here, so --parallel, --tp and --dp do not apply.");
  const each = list.map((text): { id: string; own: Values } => {
    const [id, ...pairs] = text.split(",") as [string, ...string[]];
    const own: Record<string, unknown> = { ...values };
    // A need of its own replaces one given for all.
    if (pairs.some((p) => /^(requests|users)=/.test(p))) for (const key of ["requests", "users", "active-share"]) delete own[key];
    for (const pair of pairs) {
      const [key, value] = pair.split("=") as [string, string?];
      if (!OWN.includes(key) || !value) throw new Error(`"${pair}" is not understood. Use key=value with one of: ${OWN.join(", ")}.`);
      own[key] = value;
    }
    return { id, own: own as Values };
  });
  const table = gpuTable(values);
  const specs = machine(values, table, io.probe);
  if (!values.specs && !values.gpu) {
    // What running models were given is not free, also when they do not hold it yet.
    const running = await overviews(openStore(io.env), io.system ?? realSystem);
    for (const gpu of specs.gpus) gpu.memoryFreeMiB = Math.max(0, gpu.memoryFreeMiB - promisedMiB(running, gpu.index));
  }
  const models = await Promise.all(each.map(({ id, own }) => readModel(id, io, own)));
  const together = planTogether(models.map((model, i) => ({ model, options: { ...needs(each[i]!.own), engine: engineOf(each[i]!.own) } })), specs, table, presets);
  const code = together.placed.length && together.verdict !== "no" ? 0 : 2;
  if (values.json) io.out(JSON.stringify(together, null, 2));
  else {
    io.out({ yes: "Yes. These models can run together.", tight: "Tight. They fit together, but may slow down.", no: "No. These models cannot run together as asked." }[together.verdict]);
    if (together.because) io.out(together.because);
    for (const p of together.placed) {
      io.out(`\n${p.model.id}: GPU ${p.gpu}, ${Math.round(p.share * 100)}% of it, ${p.plan.fit.engine}`);
      io.out(`  ${p.answer.headline} ${p.answer.because}`);
      for (const note of p.plan.fit.warnings.filter((w) => !w.startsWith("Assumes "))) io.out(`  Note: ${note}`);
    }
    if (together.placed.length) io.out("\nShares are planned as if every model were busy at once.");
  }
  if (!values.out) return code;
  if (code) {
    io.err("No files were written.");
    return code;
  }
  const port = number(values.port, "port") ?? 11502;
  const made = filesTogether(together, specs, together.placed.map((p, i) => ({
    baseline: baselineOf(p.plan.fit.engine),
    options: {
      port: port + i,
      servedModelName: each[i]!.own["served-name"],
      modelPath: values["model-path"],
      trustRemoteCode: values["trust-remote-code"],
      ...answering(values),
      apiKey: apiKeyOf(values, io, `_${i + 1}`),
    },
  })), values.environment);
  writeFolder(values.out, made.files, values.force);
  for (const action of made.actions) io.err(`Before you start: ${action}`);
  io.err(`Wrote ${Object.keys(made.files).join(", ")} in ${values.out}. Each model has its own port, from ${port}${values["api-key"] === "none" ? ". No API keys: anyone who can reach the ports can use the servers." : ", and its own API key in .env."}`);
  return 0;
}

const MODEL_COMMANDS = ["plan", "generate", "settings", "size", "compare", "contexts", "quantized"];

/** Exit codes: 0 done, 1 error or declined, 2 does not fit or the requirement is not met. */
export async function run(argv: string[], io: Io): Promise<number> {
  const about: About = {};
  try {
    if (argv[0] === "__complete") {
      io.out(complete(argv.slice(1), io.env).join("\n"));
      return 0;
    }
    const cut = argv.indexOf("--");
    if (cut >= 0) io = { ...io, engineOptions: argv.slice(cut + 1) };
    const { values, positionals } = parseArgs({ args: cut < 0 ? argv : argv.slice(0, cut), options: OPTIONS, allowPositionals: true, allowNegative: true });
    // A script, or a program that reads the result, is asked nothing.
    if (values.yes || values.json) io = { ...io, prompts: undefined };
    if (values.yes) io = { ...io, confirm: async (message) => (io.out(message), true) };
    // --model alone is the short way to run one.
    if (!positionals.length && values.model) positionals.push("run");
    const [command, id] = positionals;
    Object.assign(about, { during: command, subject: id ?? values.model });
    if (cut >= 0 && !["run", "change", "switch", "generate"].includes(command ?? "")) throw new Error("Engine options after -- are for run, change, switch and generate.");
    if (!argv.length && io.prompts) return await guided(io, run);
    if (values.version) {
      io.out(version());
      return 0;
    }
    if (values.help || !command) {
      io.out(`${opening(io.screen)}\n\n${USAGE}`);
      return values.help ? 0 : 1;
    }
    if (command === "run") {
      const model = id ?? values.model;
      if (!model || positionals.length > 2 || (id && values.model)) throw new Error("run needs exactly one model, for example: bring-me-model run Qwen/Qwen3-8B");
      return await runCommand(model, values, io);
    }
    if (command === "change" || command === "switch") {
      const wanted = command === "change" ? 2 : 3;
      if (positionals.length !== wanted) throw new Error(command === "change" ? "change needs one name, then options, for example: bring-me-model change chat --context 16k" : "switch needs a name and a model, for example: bring-me-model switch chat Qwen/Qwen3-8B");
      return await changeCommand(command, id!, positionals[2], values, io);
    }
    if (command === "try") {
      if (positionals.length < 3) throw new Error('try needs a name and a prompt, for example: bring-me-model try chat "Hello"');
      return await tryCommand(id!, positionals.slice(2).join(" "), values, io);
    }
    if (command === "connect" || command === "stats") {
      if (!id || positionals.length > 2) throw new Error(`${command} needs exactly one name.`);
      return await { connect: connectCommand, stats: statsCommand }[command](id, values, io);
    }
    if (command === "issue") return await issueCommand(positionals.slice(1).join(" "), values, io);
    if (command === "remove") {
      if (!id || positionals.length > 2) throw new Error("remove needs exactly one name.");
      return await removeCommand(id, io);
    }
    if (command === "completion") {
      io.out(completionScript(id));
      return 0;
    }
    if (command === "models") return await modelsCommand(positionals.slice(1), values, io);
    if (command === "config") return configCommand(positionals.slice(1), values, io);
    if (command === "list" || command === "gpus" || command === "doctor") {
      if (id) throw new Error(`${command} takes no name.`);
      return await { list: listCommand, gpus: gpusCommand, doctor: doctorCommand }[command](values, io);
    }
    if (command === "probe") {
      const report = probe();
      if (values.out) writeFileSync(values.out, report, { flag: values.force ? "w" : "wx" });
      else io.out(report.trimEnd());
      return 0;
    }
    if (command === "search") {
      if (positionals.length < 2) throw new Error("Name something to search for, for example: bring-me-model search qwen3");
      return await search(positionals.slice(1).join(" "), values, io);
    }
    if (command === "together") {
      if (positionals.length < 3) throw new Error("together needs at least two models.");
      return await togetherCommand(positionals.slice(1), values, io);
    }
    if (command === "benchmarks") return await benchmarksCommand(positionals.slice(1), values, io);
    if (command === "prompt-size") {
      io.out(`${promptSize(id, values)} input tokens (from the sizes given)`);
      return 0;
    }
    if (ACTIONS[command] || command === "benchmark") {
      if (!id || positionals.length > 2) throw new Error(`${command} needs exactly one deployment, by its name or folder.`);
      if (command === "status" && values.json) return await statusJson(id, io);
      const store = openStore(io.env);
      const context = { system: io.system ?? realSystem, confirm: io.confirm ?? askOnTerminal, log: io.out };
      const action = command === "logs" && values.follow ? "follow" : ACTIONS[command]!;
      const other = await findServer(store, id, context.system);
      if (other) {
        if (command === "benchmark") throw new Problem("STATE", `${id} was not made by Bring Me Model, so it is not benchmarked.`, { why: "A result needs the exact model, version and settings, which are not known here.", next: "Send one prompt with try to see its speed for a single request." });
        return (await actOnServer(action, other, context)) ? 0 : 1;
      }
      const folder = findFolder(store, id);
      if (command === "benchmark") return await loadTestCommand(folder, values, io);
      if (action === "download" && io.prompts && !io.env.HF_TOKEN && readManifests(folder).some((m) => m.gated)) {
        io.out("This model needs your permission from Hugging Face. If you ran `hf auth login` before, press Enter alone.");
        const key = await askKey(io.prompts);
        if (key) io.env.HF_TOKEN = key;
      }
      return (await runAction(action, folder, context)) ? 0 : 1;
    }
    if (!MODEL_COMMANDS.includes(command)) throw new Error(`There is no command "${command}". Use --help to see them.`);
    if (!id || positionals.length > 2) throw new Error(`${command} needs exactly one model, as organisation/model.`);

    if (command === "contexts") return await contextsCommand(id, io);
    if (command === "quantized") return await quantizedCommand(id, io);
    if (command === "settings") return await settingsCommand(id, values, io);
    if (command === "size" || command === "compare") return await hardwareCommand(command, id, values, io);
    const { model, plan, specs } = await makePlan(id, values, io);
    // A calculated version has an answer, but nothing to deploy.
    const answered = command === "plan" && plan.fit.fits && plan.requirement?.met !== false;
    const code = answered || canGenerate(plan) ? 0 : 2;
    if (command === "plan") {
      if (values.json) io.out(JSON.stringify(plan, null, 2));
      else {
        report(plan, model, specs, values, io);
        if (values.explain) explain(plan, model, io);
      }
      return code;
    }
    if (code !== 0) {
      report(plan, model, specs, values, io);
      io.err("No files were written, because the answer is No.");
      return code;
    }

    const baseline = baselineOf(plan.fit.engine);
    const apiKey = apiKeyOf(values, io);
    const { files: outputs, warnings, actions } = deploymentFiles(baseline, model, plan, specs, {
      port: number(values.port, "port"),
      environment: values.environment,
      servedModelName: values["served-name"],
      modelPath: values["model-path"],
      engineImage: values.image,
      maxRunningRequests: number(values["max-running"], "max-running"),
      maxQueuedRequests: number(values["max-queued"], "max-queued"),
      trustRemoteCode: values["trust-remote-code"],
      apiKey,
      engineOptions: io.engineOptions,
      ...answering(values),
    });
    const folder = values.out ?? id.split("/")[1]!;
    writeFolder(folder, outputs, values.force);

    report(plan, model, specs, values, io);
    if (values.explain) explain(plan, model, io);
    const limit = number(values["max-running"], "max-running");
    if (limit !== undefined && plan.settings.maxRunningRequests !== undefined && limit !== plan.settings.maxRunningRequests) {
      io.out(`Note: --max-running ${limit} differs from the ${plan.settings.maxRunningRequests} the figures above assume.`);
    }
    const replies = parserText(outputs["compose.yaml"]!, plan);
    if (replies) io.out(`Replies: ${replies}`);
    for (const action of actions) io.out(`Before you start: ${action}`);
    if (apiKey) io.out("Clients need the API key in .env. Send it as: Authorization: Bearer KEY");
    else io.out("No API key: anyone who can reach the port can use the server.");
    for (const warning of warnings.filter((w) => !plan.fit.warnings.includes(w))) io.out(`Note: ${warning}`);
    io.out(`Wrote ${Object.keys(outputs).join(", ")} in ${folder}. Review them, then follow commands.txt.`);
    return 0;
  } catch (error) {
    if (isLeaving(error)) return 130;
    fail(error, io, argv.includes("--verbose"), about);
    return 1;
  }
}
