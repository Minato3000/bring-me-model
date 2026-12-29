import { Problem } from "./problem.js";
import { isScalar, isSeq, parse, parseDocument, Scalar, visit, YAMLSeq } from "yaml";
import { COPY_FILE, COPY_SCRIPT, copyArguments, copyName } from "./copy.js";
import { gb, SHARED_PREFILL } from "./fit.js";
import { isEncoder, isWhisper } from "./kind.js";
import { assertModelId } from "./model.js";
import { parserFor } from "./parsers.js";
import type { Plan } from "./plan.js";
import { ENGINE_NAMES, type Engine, type Fit, type MachineSpecs, type ModelInfo, type ModelKind } from "./types.js";

export interface GenerateOptions {
  port?: number;
  environment?: string;
  servedModelName?: string;
  modelPath?: string;
  engineImage?: string;
  maxRunningRequests?: number;
  /** SGLang only: refuse requests beyond this many waiting. Without it they all wait. */
  maxQueuedRequests?: number;
  /** Runs code shipped with the model; only for code the user has reviewed. */
  trustRemoteCode?: boolean;
  /** Clients must send this key; without one the server is open to anyone who can reach it. */
  apiKey?: string;
  /** "auto" (the default) takes the parser found for the model; "none", or a name the engine knows. */
  toolParser?: string;
  reasoningParser?: string;
  /** SGLang only: the same prompt gives the same answer more often, at the cost of speed. */
  deterministic?: boolean;
  /** Added to the engine's command as they are. The fit check knows nothing about them. */
  engineOptions?: string[];
}

const DEFAULT_RUNNING_REQUESTS = 16;

const ENGINES = {
  sglang: {
    tpFlag: "--tp-size",
    // Built into the server; no separate router is needed.
    dpFlag: "--dp-size",
    fractionVariable: "MEM_FRACTION_STATIC",
    // SGLang v0.5.16 ran one request fewer than its limit when prompts were long (measured:
    // limits 13, 14 and 16 with 32K requests; cause not identified), so allow one spare slot.
    spareSlots: 1,
    image: "lmsysorg/sglang:v0.5.16-cu129",
  },
  vllm: {
    tpFlag: "--tensor-parallel-size",
    dpFlag: "--data-parallel-size",
    fractionVariable: "GPU_MEMORY_UTILIZATION",
    spareSlots: 0,
    image: "vllm/vllm-openai:v0.32.0-cu129",
  },
  llamacpp: {
    // One copy on one GPU, so these are never used.
    tpFlag: "",
    dpFlag: "",
    fractionVariable: "TOTAL_CONTEXT",
    spareSlots: 0,
    image: "ghcr.io/ggml-org/llama.cpp:server-cuda-b13681",
  },
} as const;

/** Extra running-request slots the engine needs beyond the requests wanted. */
export const spareSlots = (engine: Engine): number => ENGINES[engine].spareSlots;
export const defaultImage = (engine: Engine): string => ENGINES[engine].image;

/** Set through variables or left out on purpose, so not to be seen in the command. */
const OWN_FLAGS = /^(--(api-key|api-key-file|host|port|model|model-path|alias|ctx-size|parallel|n-gpu-layers|gpu-layers)|-(m|a|c|np|ngl))$/;

/** Minimum NVIDIA driver for the CUDA major version named in an image tag. */
const MIN_DRIVER: Record<string, number> = { "12": 525, "13": 580 };

/** One stage of running a deployment. Lines that start with # explain the command below them. */
export interface RunStep {
  title: string;
  about: string;
  commands: string[];
  /** Its line in commands.txt; a step without one is not in that file. */
  brief?: string;
}

/** What made the weights smaller than published, or the version of a GGUF model; results of one do not hold for another. */
export const madeOf = (model: ModelInfo, fit: Fit): string | undefined => model.gguf?.version ?? (fit.quantized ? "fp8" : undefined);

export interface GeneratedFiles {
  compose: string;
  env: string;
  steps: RunStep[];
  /** What the user must do or know before starting; usually nothing. */
  actions: string[];
  /** Everything else worth knowing about the figures. */
  warnings: string[];
  /** What was generated, for tools that later act on these files. */
  record: { project: string; servedName: string; exclude: string[] };
}

function driverWarning(image: string, driver: string | null): string | null {
  if (driver === null) return null;
  // llama.cpp's tags say "cuda" for version 12 and "cuda13" for 13.
  const cuda = /cu(\d{2})\d/.exec(image)?.[1] ?? (/llama\.cpp:.*cuda/.test(image) ? (/cuda(\d{2})/.exec(image)?.[1] ?? "12") : undefined);
  const needed = cuda ? MIN_DRIVER[cuda] : undefined;
  if (needed === undefined) return `Cannot tell which NVIDIA driver image ${image} needs.`;
  return parseInt(driver, 10) < needed
    ? `Image ${image} needs NVIDIA driver ${needed} or newer; found ${driver}.`
    : null;
}

function check(value: string, pattern: RegExp, name: string): string {
  if (!pattern.test(value)) throw new Problem("INPUT", `The ${name} "${value}" cannot be used.`, { next: "Use letters, digits, dots and dashes, without spaces.", field: name });
  return value;
}

function whole(value: number, max: number, name: string): number {
  if (!Number.isInteger(value) || value < 1 || value > max) throw new Problem("INPUT", `The ${name} cannot be ${value}.`, { next: `Use a whole number from 1 to ${max}.`, field: name });
  return value;
}

/**
 * Builds the deployment files from the baseline of the fit's engine (model-compose-standards/).
 * The baseline is filled in, so its hardening settings carry over; its comments and variables do not.
 */
export function generate(
  baseline: string,
  model: ModelInfo,
  fit: Fit,
  options: GenerateOptions = {},
): GeneratedFiles {
  if (!fit.fits) throw new Error(`No files can be made. ${fit.errors.join(" ")}`);
  assertModelId(model.id);
  check(model.revision, /^[0-9a-f]{40}$/, "revision");

  const engine = ENGINES[fit.engine];
  const shortName = model.id.split("/")[1]!;
  const slug = shortName.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  const environment = check(options.environment ?? "prod", /^[a-z0-9-]+$/, "environment");
  const project = environment === "prod" || environment === slug ? slug : `${slug}-${environment}`;
  const served = check(options.servedModelName ?? slug, /^[\w.-]+$/, "served model name");
  const modelPath = check(options.modelPath ?? "./models", /^[\w./-]+$/, "model path");
  const image = options.engineImage && check(options.engineImage, /^[\w./:@-]+$/, "engine image");
  const port = whole(options.port ?? 11502, 65535, "port");

  const { apiKey } = options;
  // The key itself stays out of the message, which may be shown or logged.
  if (apiKey !== undefined && !/^[\w.-]{8,200}$/.test(apiKey)) throw new Problem("INPUT", "That API key cannot be used.", { next: "Use 8 to 200 letters, digits, dots, dashes or underscores.", field: "Your API key" });

  const doc = parseDocument(baseline);
  const command = doc.getIn(["services", "inference", "command"]);
  const ports = doc.getIn(["services", "inference", "ports"]);
  const devices = doc.getIn(["services", "inference", "deploy", "resources", "reservations", "devices", 0]);
  if (doc.errors.length || !isSeq(command) || !isSeq(ports) || !devices) {
    throw new Error("The baseline compose.yaml no longer has the expected structure.");
  }

  const quoted = (value: string) => Object.assign(new Scalar(value), { type: Scalar.QUOTE_DOUBLE });
  doc.set("name", project);
  ports.set(0, quoted(`${port}:8000`));
  const ids = doc.createNode(fit.gpuIds.map((id) => quoted(String(id))), { flow: true });
  doc.setIn(["services", "inference", "deploy", "resources", "reservations", "devices", 0, "device_ids"], ids);

  if (!baseline.includes(engine.fractionVariable)) {
    throw new Error(`The baseline is not a ${fit.engine} one: it does not use ${engine.fractionVariable}.`);
  }
  if (fit.tpSize > 1) {
    command.add(`${engine.tpFlag}=${fit.tpSize}`);
    // Where GPUs cannot reach each other directly, vLLM hangs at startup unless told to test for it.
    if (fit.engine === "vllm") doc.setIn(["services", "inference", "environment", "VLLM_SKIP_P2P_CHECK"], quoted("0"));
  }

  // Carry the fit's warnings, so an unverified estimate is never silently turned into files.
  const warnings: string[] = [...fit.warnings];
  if (fit.dpSize > 1) command.add(`${engine.dpFlag}=${fit.dpSize}`);
  // Per channel is the recipe of most published FP8 versions; SGLang uses it too.
  const copyMiB = fit.quantized?.copyMiB;
  // A copy says itself how it was made.
  if (fit.quantized && !copyMiB) command.add(`--quantization=${fit.engine === "vllm" ? "fp8_per_channel" : "fp8"}`);
  if (fit.kvCacheDtype === "fp8") command.add("--kv-cache-dtype=fp8_e4m3");
  const writes = fit.kind === "text" || fit.kind === "image";
  if (writes) {
    for (const [kind, choice] of [["tool", options.toolParser], ["reasoning", options.reasoningParser]] as const) {
      const flag = kind === "tool" ? "--tool-call-parser" : "--reasoning-parser";
      // One given as an engine option takes the place of the one found.
      if (choice === undefined && options.engineOptions?.some((text) => text.split("=")[0] === flag)) continue;
      const parser = parserFor(model, fit.engine, kind, choice, Boolean(image));
      if (!parser) continue;
      command.add(`${flag}=${parser}`);
      if (kind === "tool" && fit.engine === "vllm") command.add("--enable-auto-tool-choice");
    }
  }
  if (fit.engine === "sglang") {
    const encoder = isEncoder(model);
    const whisper = isWhisper(model);
    // Repeatable sampling has no meaning for a vector, and Whisper needs another attention backend than it selects.
    if (options.deterministic && writes) command.add("--enable-deterministic-inference");
    if (fit.kind === "embedding") command.add("--is-embedding");
    // Encoders read each text whole and in both directions.
    if (encoder) for (const flag of ["--attention-backend=triton", "--disable-radix-cache", "--chunked-prefill-size=-1"]) command.add(flag);
    // A recording cannot be split: SGLang stops with an error when it tries (seen with 3 recordings at once).
    if (whisper) command.add("--chunked-prefill-size=-1");
    if (fit.kind === "image") command.add("--enable-multimodal");
    if (fit.gpuShare < 1 || fit.memoryMiB !== null) {
      // Holds the cache to this model's share, whatever is free when it starts.
      command.add(`--max-total-tokens=${fit.kvCapacityTokens}`);
      if (!encoder && !whisper) command.add(`--chunked-prefill-size=${SHARED_PREFILL}`);
    }
    if (fit.local) command.add(`--swa-full-tokens-ratio=${fit.local.ratio}`);
    if (options.maxQueuedRequests !== undefined) {
      command.add(`--max-queued-requests=${whole(options.maxQueuedRequests, 100000, "queued requests")}`);
    }
  } else if (fit.kind === "embedding") command.add("--runner=pooling");
  const actions: string[] = [];
  if (apiKey) {
    // With ":?" Docker refuses to start without the key, instead of leaving the server open.
    const value = quoted("${API_KEY:?}");
    const own = { vllm: "VLLM_API_KEY", llamacpp: "LLAMA_API_KEY", sglang: null }[fit.engine];
    if (own) doc.setIn(["services", "inference", "environment", own], value);
    else command.add("--api-key=${API_KEY:?}");
  }
  if (model.mistralFormat) for (const what of ["config-format", "load-format", "tokenizer-mode"]) command.add(`--${what}=mistral`);
  // Engine limits are per copy.
  const perCopy = fit.guaranteedRequests / fit.dpSize;
  const copy = fit.dpSize > 1 ? " per copy" : "";
  const limit = perCopy + engine.spareSlots;
  const running = whole(
    options.maxRunningRequests ?? Math.min(DEFAULT_RUNNING_REQUESTS, limit),
    100000,
    "running requests",
  );
  if (options.maxRunningRequests === undefined && running < DEFAULT_RUNNING_REQUESTS) {
    warnings.push(
      `Running-request limit${copy} lowered from ${DEFAULT_RUNNING_REQUESTS} to ${running}: ` +
        `${perCopy} requests fit at the full context of ${fit.contextLength} tokens` +
        (engine.spareSlots ? ", plus one spare slot." : "."),
    );
  } else if (model.gguf && running > limit) {
    throw new Error(`Only ${limit} requests of ${fit.contextLength} tokens fit, and llama.cpp needs the memory for all ${running} when it starts.`);
  } else if (options.maxRunningRequests !== undefined && running > limit) {
    warnings.push(
      `${running} running requests${copy} exceed the ${perCopy} that fit at full context; ` +
        "longer requests will be queued or paused.",
    );
  }

  if (model.config.auto_map) {
    if (options.trustRemoteCode) command.add("--trust-remote-code");
    else actions.push("This model ships custom code. It may not start without trusting it; review the code first.");
  }

  if (options.engineOptions?.length) {
    const flag = (text: unknown) => String(text).split("=")[0]!;
    const present = new Set(command.items.map(flag));
    if (!/^-/.test(options.engineOptions[0]!)) throw new Problem("INPUT", `"${options.engineOptions[0]}" is not an engine option.`, { next: "Engine options start with a dash, as in: -- --some-option 5" });
    for (const text of options.engineOptions) {
      if (/[\0-\x1f]/.test(text)) throw new Problem("INPUT", "An engine option holds a character that cannot be used.");
      // -1 is a value, not an option.
      if (/^-+[a-z]/i.test(text) && (present.has(flag(text)) || OWN_FLAGS.test(flag(text)))) {
        throw new Problem("INPUT", `${flag(text)} is already set by Bring Me Model.`, { why: "Setting it twice would make the figures and the later commands wrong.", next: "Use the matching option before the two dashes; --help lists them." });
      }
      // Compose replaces $ with variables unless it is doubled.
      command.add(quoted(text.replaceAll("$", "$$$$")));
    }
    warnings.push(`Not part of the estimate, because you added them yourself: ${options.engineOptions.join(" ")}`);
  }

  const driver = driverWarning(image || engine.image, fit.driverVersion);
  if (driver) actions.push(driver);
  if (fit.engine !== "sglang" && options.maxQueuedRequests !== undefined) {
    warnings.push(`${ENGINE_NAMES[fit.engine]} has no queued-request limit here; the value was ignored.`);
  }
  if (options.deterministic && (fit.engine !== "sglang" || !writes)) warnings.push("Same answer every time is only for models that write text, on SGLang; it was left out.");

  const values: Record<string, string> = {
    ENGINE_IMAGE: image || engine.image,
    MODEL_PATH: modelPath,
    MODEL_DIR: copyMiB ? copyName(model.id) : model.id,
    SERVED_MODEL_NAME: served,
    MAX_RUNNING_REQUESTS: String(running),
    ...(model.gguf
      // One context for all requests, which share it equally.
      ? { MODEL_FILE: model.gguf.files[0]!, TOTAL_CONTEXT: String(fit.contextLength * running) }
      : { [engine.fractionVariable]: (fit.startFraction ?? fit.memFraction).toFixed(3), CONTEXT_LENGTH: String(fit.contextLength) }),
  };
  visit(doc, {
    Node(_, node) {
      node.commentBefore = node.comment = null;
      // "$$" is a dollar sign of the person's own.
      if (isScalar(node) && typeof node.value === "string") node.value = node.value.replace(/(?<!\$)\$\{([A-Z_]+)[^}]*\}/g, (all, name: string) => values[name] ?? all);
    },
  });
  for (const name of ["ports", "volumes"]) {
    const list = doc.getIn(["services", "inference", name]) as YAMLSeq;
    list.flow = true;
    list.set(0, quoted(String(list.get(0))));
  }
  const env = apiKey ? `API_KEY=${apiKey}\n` : "# No API key: anyone who can reach the port can use the server.\n";

  // Some repositories repeat the weights in their original format; skip those copies.
  const excluded = !model.gguf && model.files.some((file) => /^(model.*\.safetensors|pytorch_model.*\.bin)$/.test(file))
    ? ["original/", "consolidated", "onnx/", "openvino/", "flax_model", "tf_model", "model.fp32", "pytorch_model"]
        .filter((prefix) => prefix !== "pytorch_model" || model.files.some((file) => /^model.*\.safetensors$/.test(file)))
        .filter((prefix) => model.files.some((file) => file.startsWith(prefix)))
        .map((prefix) => `${prefix}*`)
    : [];
  const exclude = excluded.map((pattern) => ` --exclude "${pattern}"`).join("");

  const gib = Math.ceil((model.gguf?.bytes ?? model.fileBytes ?? 0) / 1024 ** 3);
  const gpus = fit.gpuIds.join(", ");
  const base = `http://localhost:${port}`;
  const readKey = apiKey ? ["# Reads your API key from .env into this terminal.", "API_KEY=$(sed -n 's/^API_KEY=//p' .env)"] : [];
  const auth = apiKey ? '-H "Authorization: Bearer $API_KEY" ' : "";
  const steps: RunStep[] = [
    {
      title: "Prepare",
      about: "Check that the server has what this needs. Nothing is changed yet.",
      commands: [
        fit.memoryMiB === null ? `# GPU ${gpus} must be listed, with almost no memory in use.` : `# GPU ${gpus} must be listed, with at least ${gb(fit.memoryMiB)} GiB free.`,
        "nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv",
        "# Docker must answer with version 2 or newer.",
        "docker compose version",
        `# ${gib ? `The model takes ${gib} GiB here, and the` : "The"} engine's image several GB where Docker keeps its data.`,
        "df -h .",
        `# Port ${port} is free when only the heading is shown.`,
        `ss -ltn "sport = :${port}"`,
        "# The download tool. If it is missing: pip install -U huggingface_hub",
        "hf version",
      ],
    },
    {
      title: "Download",
      brief: `Download the model${gib ? ` (${gib} GiB)` : ""}`,
      about: "Fetch the exact version that was checked. If it stops, run it again: it goes on where it was.",
      commands: [
        ...(model.gated ? ["# This model needs your Hugging Face account, after you accept its terms there.", "hf auth login"] : []),
        `hf download ${model.id}${(model.gguf?.files ?? []).map((file) => ` ${file}`).join("")} --revision ${model.revision} --local-dir ${modelPath}/${model.id}${exclude}`,
      ],
    },
    ...(copyMiB ? [{
      title: "Make the 8-bit copy",
      brief: `Make an 8-bit copy of it, once (${gb(copyMiB)} GiB more)`,
      about: "SGLang needs it because the full weights do not fit on the GPU while loading. It uses the processor, not the GPU, and takes some minutes. The original stays.",
      commands: [`docker ${copyArguments({
        image: image || engine.image, models: `"${/^\//.test(modelPath) ? modelPath : `$PWD/${modelPath.replace(/^\.\//, "")}`}"`, script: `"$PWD"/${COPY_FILE}`, user: '"$(id -u):$(id -g)"', model: model.id, revision: model.revision,
      }).join(" ")}`],
    }] : []),
    {
      title: "Start",
      brief: "Start it, and follow the log until it is ready (Ctrl+C only leaves the log)",
      about: "The first start also downloads the engine. Loading the model can take some minutes.",
      commands: ["docker compose up -d", "# Follow the log until it is ready. Ctrl+C ends the view, not the server.", "docker compose logs -f --tail 50 inference"],
    },
    {
      title: "Check",
      about: "It is ready when the last command names your model.",
      commands: [
        "# The state should be running, not restarting.",
        "docker compose ps",
        ...readKey,
        `curl ${auth}${base}/v1/models`,
      ],
    },
    {
      title: "Use it",
      brief: `Try it. Applications use ${base}/v1 and the model name ${served}`,
      about: `Applications use ${base}/v1 (OpenAI-compatible) and the model name ${served}.`,
      commands: [...readKey, tryIt(fit.kind, served, base, auth)],
    },
    {
      title: "Stop or remove",
      brief: "Stop it, start it again, or remove it. The model files stay",
      about: "The model files stay in every case.",
      commands: [
        "# Stop it for now.",
        "docker compose stop",
        "# Start it again, with any change you made in compose.yaml.",
        "docker compose up -d",
        "# Remove the container.",
        "docker compose down",
      ],
    },
  ];

  return {
    compose: doc.toString({ lineWidth: 0, flowCollectionPadding: false }),
    env,
    steps,
    actions,
    warnings,
    record: { project, servedName: served, exclude: excluded },
  };
}

/** A first request for each kind of model. */
function tryIt(kind: ModelKind, served: string, base: string, auth: string): string {
  if (kind === "speech") return `curl ${auth}-F model=${served} -F file=@sample.wav ${base}/v1/audio/transcriptions`;
  const [path, body] = kind === "embedding"
    ? ["embeddings", { model: served, input: "hello" }]
    : ["chat/completions", { model: served, messages: [{ role: "user", content: "Say hello in one sentence." }], max_tokens: 200 }];
  return `curl ${auth}-H "Content-Type: application/json" -d '${JSON.stringify(body)}' ${base}/v1/${path}`;
}

/** The text of commands.txt: the steps one needs, in order, without the explanations the pages give. */
export function instructions(steps: RunStep[], title: string): string {
  return [
    `# ${title}. Run these in this folder, one at a time.`,
    ...steps.filter((step) => step.brief).flatMap(({ brief, commands }) => ["", `# ${brief}`, ...commands.filter((line) => !line.startsWith("#"))]),
    "",
  ].join("\n");
}

/** Holds what later commands need, beside compose.yaml. */
export const RECORD_FILE = "bring-me-model.json";
/** Where compose.yaml held it before. */
const RECORD_FIELD = "x-bring-me-model";

/** What was planned. It marks a folder as one the app created. */
export interface DeploymentRecord {
  model: string;
  revision: string;
  gated: boolean;
  engine: Engine;
  kvCacheDtype: string;
  /** "fp8" when the engine makes the weights smaller while loading them; the version of a GGUF model. */
  quantization?: string;
  /** An 8-bit copy of the model is what runs; it is made after the download. */
  copy?: true;
  /** GGUF models: the files of that version, which are all that is downloaded. */
  files?: string[];
  contextLength: number;
  tpSize: number;
  dpSize: number;
  gpuNames: string[];
  /** Memory it may take on each GPU; absent when it takes all that is free. */
  memoryMiB?: number;
  project: string;
  servedName: string;
  /** Repository files that repeat the weights and are not downloaded. */
  exclude: string[];
  /** What the model does; absent in older files, which are all for text. */
  kind?: ModelKind;
  /** Its service in compose.yaml; absent when it is the only one, named "inference". */
  service?: string;
}

export const recordText = (models: DeploymentRecord[]): string => `${JSON.stringify({ models }, null, 2)}\n`;

/**
 * Reads the records back, one for each model, from bring-me-model.json or an older compose.yaml.
 * Throws when there is none or one is not valid: their values reach commands and paths.
 */
export function readRecords(text: string): DeploymentRecord[] {
  // JSON is YAML too.
  const all = parse(text);
  const found = (all?.[RECORD_FIELD] ?? (Array.isArray(all?.models) ? all.models : undefined)) as DeploymentRecord | DeploymentRecord[] | undefined;
  const records = Array.isArray(found) ? found : found ? [found] : [];
  if (!records.length) throw new Error("not created by bring-me-model");
  records.forEach(assertRecord);
  if (records.some((r) => r.project !== records[0]!.project)) throw new Error("its bring-me-model record is not valid");
  return records;
}

export const readRecord = (text: string): DeploymentRecord => readRecords(text)[0]!;

function assertRecord(record: DeploymentRecord): void {
  const valid =
    /^[0-9a-f]{40}$/.test(record.revision) &&
    /^[a-z0-9][a-z0-9_-]*$/.test(record.project) &&
    Array.isArray(record.exclude) &&
    record.exclude.every((pattern) => /^[\w./]+\*$/.test(pattern) && !pattern.includes("..")) &&
    (record.memoryMiB === undefined || record.memoryMiB > 0) &&
    (record.files ?? []).every((file) => /^[\w.-]+(\/[\w.-]+)*\.gguf$/i.test(file) && !file.includes("..")) &&
    /^[a-z0-9][a-z0-9-]*$/.test(record.service ?? "inference");
  if (!valid) throw new Error("its bring-me-model record is not valid");
  assertModelId(record.model);
}

/** Files are made only when the model fits, its weights exist or the engine can make them, and the requirement is not ruled out. */
export const canGenerate = (plan: Plan): boolean => plan.fit.fits && plan.fit.quantized?.byEngine !== false && plan.requirement?.met !== false;

/** What to test: the plan's own request size, and its need or what to expect. */
export function benchmarkDefaults(plan: Plan): { inputTokens: number; outputTokens: number; requests: number } {
  const { inputTokens, outputTokens } = plan.workings;
  return { inputTokens, outputTokens, requests: plan.requirement?.requests ?? Math.max(1, plan.expectedRequests.value) };
}

/** The engines' benchmark tools and the planner's targets are for models that write text. */
export const canBenchmark = (plan: Plan): boolean => plan.fit.kind === "text" || plan.fit.kind === "image";

export interface Deployable {
  files: Record<string, string>;
  servedName: string;
  steps: RunStep[];
  actions: string[];
  warnings: string[];
}

/** Everything a deployment folder holds, by file name. `baseline` must be the one for the plan's engine. */
export function deploymentFiles(
  baseline: string,
  model: ModelInfo,
  plan: Plan,
  specs: MachineSpecs,
  options: GenerateOptions = {},
): Deployable {
  if (plan.fit.quantized?.byEngine === false) {
    throw new Error(`No files can be made. A ${plan.fit.quantized.bits}-bit version must be made first, because no engine makes one while loading.`);
  }
  if (!canGenerate(plan)) throw new Error("No files can be made. The model does not fit, or cannot serve the load asked for.");
  const made = generate(baseline, model, plan.fit, {
    ...options,
    maxRunningRequests: options.maxRunningRequests ?? plan.settings.maxRunningRequests,
  });
  const { fit } = plan;
  const record: DeploymentRecord = {
    model: model.id,
    revision: model.revision,
    gated: model.gated,
    engine: fit.engine,
    kind: fit.kind,
    kvCacheDtype: fit.kvCacheDtype,
    ...(madeOf(model, fit) ? { quantization: madeOf(model, fit) } : {}),
    ...(fit.quantized?.copyMiB ? { copy: true as const } : {}),
    ...(model.gguf ? { files: model.gguf.files } : {}),
    contextLength: fit.contextLength,
    tpSize: fit.tpSize,
    dpSize: fit.dpSize,
    ...(fit.memoryMiB === null ? {} : { memoryMiB: fit.memoryMiB }),
    gpuNames: specs.gpus.filter((g) => fit.gpuIds.includes(g.index)).map((g) => g.name),
    ...made.record,
  };
  const title = `${model.id}${model.gguf ? ` (${model.gguf.version})` : ""} on GPU ${fit.gpuIds.join(", ")}${specs.preset ? " (assumed empty)" : ""}, port ${options.port ?? 11502}`;
  return {
    servedName: made.record.servedName,
    steps: made.steps,
    actions: made.actions,
    warnings: made.warnings,
    files: {
      "compose.yaml": made.compose,
      ".env": made.env,
      "commands.txt": instructions(made.steps, title),
      ...(record.copy ? { [COPY_FILE]: COPY_SCRIPT } : {}),
      [RECORD_FILE]: recordText([record]),
    },
  };
}

/** A new random API key. */
export function newApiKey(): string {
  const bytes = globalThis.crypto.getRandomValues(new Uint8Array(24));
  return `bmm-${Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("")}`;
}
