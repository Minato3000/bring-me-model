import { kindOf } from "./kind.js";
import type { ModelInfo } from "./types.js";

/** Added to a model's name, for the folder of its 8-bit copy. */
export const copyName = (id: string): string => `${id}-FP8-copy`;
export const COPY_FILE = "make-8bit.py";

/** Types whose copy was compared with a published 8-bit version: the same weights are made smaller, under the same names. */
const COMPARED = new Set([
  "LlamaForCausalLM", "MistralForCausalLM", "MixtralForCausalLM", "Phi3ForCausalLM", "Qwen2ForCausalLM", "Qwen3ForCausalLM", "Qwen3MoeForCausalLM",
  "Qwen2_5_VLForConditionalGeneration", "Mistral3ForConditionalGeneration", "Gemma3ForConditionalGeneration", "Gemma4ForConditionalGeneration",
  "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
]);

/** Whether an 8-bit copy of a model can be made on its server. */
export const canCopy = (model: ModelInfo): boolean =>
  COMPARED.has((model.config.architectures as string[] | undefined)?.[0] ?? "") && ["text", "image"].includes(kindOf(model)) && model.files.some((file) => /^model.*\.safetensors$/.test(file));

/** Runs in SGLang's image, which has what it needs. Checked against published versions of the same models. */
export const COPY_SCRIPT = String.raw`"""Makes an 8-bit (FP8) copy of a downloaded model, for SGLang. The original stays as it is.

It runs on the processor, one weight at a time, and needs no GPU and no network.
Usage: make-8bit.py ORIGINAL COPY REVISION
"""
import json, os, re, shutil, signal, sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

original, copy, revision = sys.argv[1:]
MARK = "bring-me-model-copy.json"
LARGEST = 448.0  # of FP8 E4M3
PART = 4 * 1024**3

# The layers that do most of the work. Word tables, routers, image encoders and draft layers stay as published.
SMALLER = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|qkv_proj|gate_proj|up_proj|down_proj|gate_up_proj|w1|w2|w3)\.weight$")
AS_IT_IS = re.compile(r"visual|vision|audio|embed|projector|router|^(model\.)?mtp")
# Some models keep all experts of a layer in one block; each becomes a weight of its own.
TOGETHER = re.compile(r"(.*\.layers\.\d+\.(?:mlp\.)?experts)\.(gate_up_proj|down_proj)$")
FLOATS = (torch.bfloat16, torch.float16, torch.float32)


def stop(why):
    sys.exit(f"No 8-bit copy was made. {why}")


def mark_of(folder):
    try:
        with open(os.path.join(folder, MARK)) as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def smaller(weight):
    """One scale for each row, so that its largest value just fits into 8 bits."""
    if not torch.isfinite(weight).all():
        stop("A weight holds values that are not numbers. Download the model again.")
    scale = (weight.abs().amax(dim=1, keepdim=True).float() / LARGEST).to(torch.bfloat16)
    scale[scale == 0] = 1.0
    small = (weight.float() / scale.float()).clamp(-LARGEST, LARGEST).to(torch.float8_e4m3fn)
    return small, scale


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    mark = {"revision": revision, "format": "fp8-channel-1"}
    if mark_of(copy) == mark:
        print("The 8-bit copy is already there.")
        return
    try:
        with open(os.path.join(original, "config.json")) as file:
            config = json.load(file)
    except OSError:
        stop(f"{original} has no config.json. Download the model first.")
    if config.get("quantization_config"):
        stop("The model already has fewer bits.")
    index = os.path.join(original, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as file:
            files = sorted(set(json.load(file)["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    missing = [name for name in files if not os.path.exists(os.path.join(original, name))]
    if missing:
        stop(f"{missing[0]} is missing. Download the model again.")

    # Made beside its place, so that a copy that was cut off is never used.
    work = copy + ".part"
    try:
        make(config, files, work, mark)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def make(config, files, work, mark):
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    parts, where, ignore = [], {}, []
    held, size, total, done = {}, 0, 0, 0

    def flush():
        nonlocal held, size
        if held:
            name = f"part-{len(parts)}.safetensors"
            save_file(held, os.path.join(work, name), metadata={"format": "pt"})
            parts.append(list(held))
            held, size = {}, 0

    def put(name, tensor):
        nonlocal size, total
        # A piece of a larger weight would take the whole of it along.
        tensor = tensor.contiguous().clone()
        held[name] = tensor
        size += tensor.nbytes
        total += tensor.nbytes
        if size >= PART:
            flush()

    def put_small(module, weight):
        small, scale = smaller(weight)
        put(f"{module}.weight", small)
        put(f"{module}.weight_scale", scale)

    everything = sum(os.path.getsize(os.path.join(original, name)) for name in files)
    made, shown = 0, -1
    for file_name in files:
        with safe_open(os.path.join(original, file_name), framework="pt") as weights:
            for name in weights.keys():
                tensor = weights.get_tensor(name)
                done += tensor.nbytes
                together = TOGETHER.match(name)
                if together and tensor.dim() == 3 and tensor.dtype in FLOATS:
                    for i, expert in enumerate(tensor):
                        module = f"{together[1]}.{i}"
                        if together[2] == "down_proj":
                            put_small(f"{module}.down_proj", expert)
                        else:
                            gate, up = expert.chunk(2)
                            put_small(f"{module}.gate_proj", gate)
                            put_small(f"{module}.up_proj", up)
                    made += 1
                elif tensor.dim() == 2 and tensor.dtype in FLOATS and SMALLER.search(name) and not AS_IT_IS.search(name):
                    put_small(name.removesuffix(".weight"), tensor)
                    made += 1
                else:
                    if tensor.dim() == 3 and "experts" in name:
                        stop("Its experts are stored in a way that is not known here. Use vLLM.")
                    put(name, tensor)
                    if tensor.dim() == 2 and name.endswith(".weight") and "embed_tokens" not in name:
                        ignore.append(name.removesuffix(".weight"))
                percent = min(99, done * 100 // everything)
                if percent // 5 != shown:
                    shown = percent // 5
                    print(f"Making the 8-bit copy: {percent}%", flush=True)
    flush()
    if not made:
        stop("None of its layers are of a kind that can be made smaller here. Use vLLM.")

    for i, names in enumerate(parts):
        name = f"model-{i + 1:05d}-of-{len(parts):05d}.safetensors"
        os.rename(os.path.join(work, f"part-{i}.safetensors"), os.path.join(work, name))
        where.update(dict.fromkeys(names, name))
    with open(os.path.join(work, "model.safetensors.index.json"), "w") as file:
        json.dump({"metadata": {"total_size": total}, "weight_map": where}, file, indent=1)
    for name in os.listdir(original):
        path = os.path.join(original, name)
        if os.path.isfile(path) and not re.search(r"\.(safetensors|bin|pt|pth|gguf|onnx|h5|msgpack)$|\.index\.json$", name):
            shutil.copyfile(path, os.path.join(work, name))
    kind = {"num_bits": 8, "type": "float", "symmetric": True, "group_size": None, "block_structure": None, "actorder": None}
    config["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": "float-quantized", "quantization_status": "compressed",
        "config_groups": {"group_0": {
            "targets": ["Linear"], "output_activations": None,
            "weights": {**kind, "strategy": "channel", "dynamic": False, "observer": "minmax"},
            "input_activations": {**kind, "strategy": "token", "dynamic": True, "observer": None},
        }},
        "ignore": sorted({"lm_head", *ignore}), "kv_cache_scheme": None,
    }
    with open(os.path.join(work, "config.json"), "w") as file:
        json.dump(config, file, indent=2)
    with open(os.path.join(work, MARK), "w") as file:
        json.dump(mark, file)
    shutil.rmtree(copy, ignore_errors=True)
    os.rename(work, copy)
    print(f"The 8-bit copy is ready: {total / 1024**3:.1f} GiB in {copy}", flush=True)


signal.signal(signal.SIGTERM, lambda *_: sys.exit("Cancelled."))
main()
`;

/** Arguments for docker that make the copy. The folders are as the host knows them. */
export const copyArguments = ({ image, models, script, user, model, revision }: { image: string; models: string; script: string; user: string; model: string; revision: string }): string[] => [
  "run", "--rm", "--network", "none", "--user", user, "-e", "HOME=/tmp", "-e", "USER=copy", "-v", `${models}:/models`, "-v", `${script}:/${COPY_FILE}:ro`,
  "--entrypoint", "python3", image, `/${COPY_FILE}`, `/models/${model}`, `/models/${copyName(model)}`, revision,
];
