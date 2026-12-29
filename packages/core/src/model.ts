import { cacheOf, notText, readGguf, usualVersion } from "./gguf.js";
import { readHeader } from "./gguf-header.js";
import { askHub, HUB, type HubAccess } from "./hub.js";
import { Problem, type ProblemCode, type ProblemParts } from "./problem.js";
import { kindOf, unsupportedKind } from "./kind.js";
import { parsersOf } from "./parsers.js";
import { mistralConfig, mistralMissing } from "./mistral.js";
import { weightBits } from "./search.js";
import type { ModelInfo } from "./types.js";

const MODEL_ID = /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/;

/** Model IDs end up in shell commands and paths, so only Hub-safe names are accepted. */
export function assertModelId(id: string): void {
  if (!MODEL_ID.test(id) || id.includes("..")) {
    throw new Problem("MODEL-NAME", `"${id}" is not a full model name.`, { why: "Models are named owner/name on Hugging Face, for example Qwen/Qwen3-8B.", next: "Write the whole name, or search for it." });
  }
}

/** Why a model could not be read. Hugging Face hides private models, so "not-found" covers those too. `weightBytes` is known for a model too new for the engines. */
export class ModelError extends Problem {
  constructor(readonly reason: "not-found" | "gated" | "unsupported", title: string, parts: ProblemParts = {}, readonly weightBytes?: number) {
    super(({ "not-found": "MODEL-NOT-FOUND", gated: "MODEL-LOCKED", unsupported: "MODEL-UNSUPPORTED" } satisfies Record<string, ProblemCode>)[reason], title, parts);
  }
}

export interface FetchModelOptions extends HubAccess {
  /** Which version of a GGUF repository, e.g. "Q4_K_M"; the usual one when omitted. */
  version?: string;
}

/** Bytes read from the start of a GGUF file; its settings took under 64 KB in every file tried. */
const PIECES = [1 << 16, 1 << 20, 1 << 23];

export async function fetchModel(id: string, options: FetchModelOptions = {}): Promise<ModelInfo> {
  assertModelId(id);
  const { token } = options;
  /** The page of a model that is private or does not exist is refused in the same way. */
  const refused = (reason: "not-found" | "gated") => (status: number) =>
    reason === "gated" && status !== 404
      ? new ModelError("gated", `${id} is locked.`, token
        ? { why: "Hugging Face did not accept your key for this model.", next: "Check that you accepted the model's terms there, and that the key can read it." }
        : { why: "Its publisher wants its terms accepted first.", next: `Accept them at huggingface.co/${id}, then give your Hugging Face key.` })
      : new ModelError("not-found", `There is no public model named ${id}.`, {
        why: token ? "Your key gives no access to a private one by that name either." : "It may be misspelt, or private.", next: `Check the spelling, or search for it.${token ? "" : " For a private model, give your Hugging Face key."}`,
      });
  const getJson = (url: string, reason: "not-found" | "gated"): Promise<any> => askHub(url, options, (response) => response.json(), refused(reason));

  const info = await getJson(`${HUB}/api/models/${id}`, "not-found");
  if (!/^[0-9a-f]{40}$/.test(info.sha)) throw new Problem("HF-REPLY", "The answer from Hugging Face could not be read.", { why: `It names no version of ${id}.`, next: "Try again." });
  const names: string[] = (info.siblings ?? []).map((file: { rfilename: string }) => file.rfilename);
  const has = (pattern: RegExp) => names.some((name) => pattern.test(name));
  const stop = (title: string, why = "", next = "Choose another model.", bytes?: number) => new ModelError("unsupported", title, { why, next }, bytes);
  const ggufModel = async (): Promise<ModelInfo> => {
    const sized = await getJson(`${HUB}/api/models/${id}/revision/${info.sha}?blobs=true`, "not-found");
    const repo = readGguf({ ...info, siblings: sized.siblings });
    const { version } = options;
    const chosen = version ? repo.versions.find((v) => v.name.toLowerCase() === version.toLowerCase()) : usualVersion(repo.versions);
    if (!chosen) {
      throw version ? stop(`${id} has no version ${version}.`, `It has ${repo.versions.map((v) => v.name).join(", ")}.`, "Choose one of those.") : stop(`${id} is not a model by itself.`, "It holds only helper files for other models.");
    }
    // File names end up in shell commands and paths too.
    if (!chosen.files.every((file) => /^[\w.-]+(\/[\w.-]+)*$/.test(file) && !file.includes(".."))) throw stop(`${id} cannot be used safely.`, "Its file names hold characters that are not safe in commands.");
    let values = {};
    for (const size of PIECES) {
      const header = await askHub(`${HUB}/${id}/resolve/${info.sha}/${chosen.files[0]}`, options, async (piece) => {
        // Never the whole file, which can be many gigabytes.
        if (piece.status !== 206) throw new Problem("HF-REPLY", "The start of the model file could not be read.", { why: "Hugging Face did not send that part alone.", next: "Try again." });
        const bytes = await piece.arrayBuffer();
        try {
          return readHeader(bytes);
        } catch (error) {
          throw stop(`The file of ${id} could not be read.`, error instanceof Error ? error.message : "");
        }
      }, refused("gated"), { Range: `bytes=0-${size - 1}` });
      values = header.values;
      if (header.complete) break;
    }
    const other = notText(values);
    if (other) throw stop(other[0], other[1], other[2]);
    const cache = cacheOf(values);
    if (!cache) throw stop(`${id} cannot be checked.`, "Its file does not say enough about its size. It may not be a model that writes text.");
    const setting = (name: string) => (values as Record<string, unknown>)[`${cache.architecture}.${name}`];
    return {
      id,
      revision: info.sha,
      gated: Boolean(info.gated),
      parameters: {},
      fileBytes: chosen.bytes,
      files: names,
      task: info.pipeline_tag ?? null,
      quantizedFrom: repo.original,
      config: { max_position_embeddings: setting("context_length"), num_experts: setting("expert_count") || undefined },
      gguf: { ...repo, ...cache, version: chosen.name, bytes: chosen.bytes, files: chosen.files, weights: info.gguf?.total, readsImages: has(/mmproj.*\.gguf$/i) },
    };
  };
  const native = !names.includes("config.json") && names.includes("params.json");
  if (!native && names.length && !names.includes("config.json")) {
    if (has(/\.gguf$/i)) return ggufModel();
    throw has(/^adapter_config\.json$/) ? stop(`${id} is not a model by itself.`, "It is an add-on (LoRA) for another model.", "Name the model it was made for.")
      : has(/^model_index\.json$/) ? stop(`${id} makes images or video.`, "The engines used here serve models that write text, embed text or read speech.")
      : stop(`${id} does not say what kind of model it is.`, "It has no config.json, which the engines need too.");
  }

  // Where Hugging Face gives no parameter counts, the size of the weight files stands in for them.
  let fileBytes: number | null = info.safetensors?.totalFileSize ?? null;
  let parameters: Record<string, number> = info.safetensors?.parameters ?? {};
  if (native || !info.safetensors?.parameters) {
    const weights = [/^consolidated.*\.safetensors$/, /^model.*\.safetensors$/, /^pytorch_model.*\.bin$/].slice(native ? 0 : 1).find(has);
    if (!weights) {
      if (has(/\.gguf$/i)) return ggufModel();
      throw has(/\.onnx$/) ? stop(`${id} is in ONNX format.`, "The engines used here cannot load it.", "Look for the original model.")
        : stop(`${id} holds nothing to run.`, "It has no weight files that the engines can load.");
    }
    const sized = await getJson(`${HUB}/api/models/${id}/revision/${info.sha}?blobs=true`, "not-found");
    fileBytes = (sized.siblings as { rfilename: string; size?: number }[])
      .filter((file) => weights.test(file.rfilename)).reduce((sum, file) => sum + (file.size ?? 0), 0);
    if (!fileBytes) throw stop(`${id} cannot be checked.`, "Hugging Face gives no size for its weights.");
  }

  let config = await getJson(`${HUB}/${id}/resolve/${info.sha}/${native ? "params" : "config"}.json`, "gated");
  if (native) {
    const size = `${Math.round(fileBytes! / 2 ** 30)} GiB`;
    if (/eagle|dflash/i.test(id)) throw stop(`${id} is not a model by itself.`, "It is a helper that speeds up a larger model.", "Name the larger model.");
    if (config.multimodal?.whisper_model_args) throw stop(`${id} cannot be served here.`, "Of the speech models, only Whisper and Qwen3-ASR are supported.");
    const missing = mistralMissing(config);
    if (missing.length) {
      throw stop(`${id} is too new for the engines used here.`, `It takes ${size}, but SGLang and vLLM in these versions lack ${missing.join(", ")}.`, "Its Hugging Face page names the engine it needs.", fileBytes!);
    }
    config = mistralConfig(config);
    const bits = weightBits(config) ?? 8;
    parameters = { [bits === 16 ? "BF16" : `packed ${bits}-bit`]: (fileBytes! * 8) / bits };
  }
  if ((info.library_name === "mlx" || info.tags?.includes("mlx")) && config.quantization) {
    throw stop(`${id} is in MLX format.`, "That format is for Apple computers.", "Look for the original model, or a version in AWQ, GPTQ or FP8 format.");
  }
  const quantized = (info.tags ?? []).find((tag: string) => tag.startsWith("base_model:quantized:"));
  const model: ModelInfo = {
    id,
    revision: info.sha,
    gated: Boolean(info.gated),
    parameters,
    fileBytes,
    files: names,
    task: info.pipeline_tag ?? null,
    quantizedFrom: quantized?.slice("base_model:quantized:".length) ?? null,
    config,
    ...(native ? { mistralFormat: true } : {}),
  };
  const unfit = unsupportedKind(model);
  if (unfit) throw stop(`${id} cannot be served here.`, unfit);
  if (!["text", "image"].includes(kindOf(model))) return model;
  if (native) return { ...model, parsers: { tool: { sglang: "mistral", vllm: "mistral" }, reasoning: {} } };
  // The answer does not depend on these, so a model whose template cannot be read is planned all the same.
  const file = <T>(name: string, read: (response: Response) => Promise<T>) =>
    names.includes(name) ? askHub(`${HUB}/${id}/resolve/${info.sha}/${name}`, options, read, refused("gated")).catch(() => null) : null;
  const [chat, tokenizer] = await Promise.all([file("chat_template.jinja", (r) => r.text()), file("tokenizer_config.json", (r) => r.json())]);
  return chat || tokenizer ? { ...model, parsers: parsersOf(chat, tokenizer) } : model;
}
