import { cacheBytes, requestBytes } from "./windows.js";
import { weightMargin } from "./fit.js";
import { REQUEST_WORDS } from "./verdict.js";
import type { Plan } from "./plan.js";
import { ENGINE_NAMES, type ModelInfo } from "./types.js";

/**
 * How one figure was obtained. `formula` uses the names in `inputs`, so that putting the inputs
 * into the formula gives `value`; a test holds the two together.
 */
export interface Explanation {
  name: string;
  value: number;
  unit: string;
  formula: string;
  inputs: Record<string, number>;
  source: string;
}

const MEASURED = "Margin measured on an L40S with Qwen2.5-7B.";

export function explainPlan(plan: Plan, model: ModelInfo): Explanation[] {
  const { fit, workings } = plan;
  if (!fit.fits) return [];
  const i = fit.inputs;
  const { gguf } = model;
  const config = gguf ? `Read from ${gguf.files[0]}` : `${model.mistralFormat ? "params" : "config"}.json of ${model.id} at commit ${model.revision.slice(0, 8)}`;
  const kvBytes = fit.kvBytesPerTokenPerGpu;
  const vllm = fit.engine === "vllm";
  const copies = fit.dpSize > 1;
  const perCopy = (formula: string) => (copies ? `replicas * ${formula}` : formula);
  const replicas: Record<string, number> = copies ? { replicas: fit.dpSize } : {};

  // Hybrid models also keep a fixed state for each request.
  const state: Record<string, number> =
    fit.stateSlots !== null ? { stateSlots: fit.stateSlots }
    : fit.stateBytesPerRequest ? { stateBytes: fit.stateBytesPerRequest, kvBytes }
    : {};
  const slots = (size: string) =>
    fit.stateSlots !== null ? `min(floor(capacity / ${size}), stateSlots)`
    : fit.stateBytesPerRequest ? `floor(capacity / (${size} + stateBytes / kvBytes))`
    : `floor(capacity / ${size})`;

  // Layers that keep only the latest tokens.
  const { local } = fit;
  const held = (tokens: string): Pick<Explanation, "formula" | "inputs"> =>
    !local ? { formula: perCopy(slots(tokens)), inputs: state }
    : local.poolTokens !== null
      ? { formula: perCopy(`min(floor(capacity / ${tokens}), floor((localRoom - reading) / min(${tokens}, kept)))`), inputs: { localRoom: local.poolTokens, reading: local.workTokens, kept: local.keptTokens } }
      : { formula: perCopy(`floor(capacity * kvBytes / (${tokens} * kvBytes + min(${tokens}, kept) * localBytes))`), inputs: { kvBytes, kept: local.keptTokens, localBytes: local.bytesPerToken } };

  const list: Explanation[] = [
    {
      name: "KV memory per token, per GPU",
      value: kvBytes,
      unit: "bytes",
      formula: gguf ? "valuesPerToken * bytesPerValue" : i.latent ? "layers * latent * bytesPerValue" : "2 * layers * kvHeads * headDim * bytesPerValue",
      inputs: gguf ? { valuesPerToken: gguf.valuesPerToken, bytesPerValue: i.kvValueBytes } : { layers: i.layers, ...(i.latent ? { latent: i.latent } : { kvHeads: i.kvHeadsPerGpu, headDim: i.headDim }), bytesPerValue: i.kvValueBytes },
      source: gguf ? `${config}: the keys and values that ${gguf.layers} layers keep for a token.` : i.latent ? `${config}. latent is the compressed vector each layer keeps for a token.` : `${config}. 2 is one key and one value.${local ? " Only the global layers, which keep every token." : ""}`,
    },
    ...(local ? [{
      name: "KV memory per token in local layers, per GPU",
      value: local.bytesPerToken,
      unit: "bytes",
      formula: "2 * layers * kvHeads * headDim * bytesPerValue",
      inputs: { layers: local.layers, kvHeads: local.kvHeadsPerGpu, headDim: local.headDim, bytesPerValue: i.kvValueBytes },
      source: `${config}. These layers look at the latest ${local.window} tokens only, so a request keeps at most ${local.keptTokens} in them.${vllm ? " Counted with the layers vLLM adds to fill its groups." : ""} From the engine's source, not measured.`,
    }] : []),
    {
      name: "Weights per GPU, with margin",
      value: fit.weightsMiBPerGpu,
      unit: "MiB",
      formula: "ceil(weightsWithMargin)",
      inputs: { weightsWithMargin: i.weightsExactMiB },
      source: gguf ? `Size of the ${gguf.version} file on Hugging Face, plus 1%.` : `Parameter counts from Hugging Face, split over ${fit.tpSize} GPU(s), plus ${Math.round((weightMargin(fit.tpSize, fit.kind === "image", fit.quantized !== null) - 1) * 100)}%. ${
        fit.quantized ? `Worked out at ${fit.quantized.bits} bits each, with word tables${fit.kind === "image" ? " and the image encoder" : ""} left at 16. Not measured.` : MEASURED
      }`,
    },
    ...(gguf ? [] : [vllm
      ? {
          name: "GPU memory utilization",
          value: fit.memFraction,
          unit: "of total memory",
          formula: "min(0.92, floor(free / total * 1000) / 1000)",
          inputs: { free: i.freeMiB, total: i.totalMiB },
          source: `0.92 is vLLM's default. free is what the probe reported, less 600 MiB of CUDA context. ${MEASURED}`,
        }
      : {
          name: "Static memory fraction",
          value: fit.memFraction,
          unit: "of free memory",
          formula: "floor((free - reserve) / free * 1000) / 1000",
          inputs: { free: i.freeMiB, reserve: i.reserveMiB },
          source: `reserve follows SGLang v0.5.16 server_args.py plus 256 MiB assumed. free is less 600 MiB of CUDA context. ${MEASURED}`,
        }]),
    {
      name: copies ? "KV cache capacity of each copy" : "KV cache capacity",
      value: fit.kvCapacityTokens,
      unit: "tokens",
      formula: gguf ? "floor((free - weights - nonKv) * 1048576 / kvBytes)" : vllm
        ? local
          ? "floor(((total * fraction - weights - nonKv) * 1048576 - reading * localBytes) / kvBytes)"
          : "floor((total * fraction - weights - nonKv) * 1048576 / kvBytes)"
        : local
          ? "floor((free * fraction - weights) * 1048576 / (kvBytes + localShare * localBytes))"
        : i.kvShare < 1
          ? "floor((free * fraction - weights) * kvShare * 1048576 / kvBytes)"
          : "floor((free * fraction - weights) * 1048576 / kvBytes)",
      inputs: {
        ...(vllm ? { total: i.totalMiB } : { free: i.freeMiB }),
        ...(vllm || gguf ? { nonKv: i.nonKvMiB } : {}),
        ...(i.kvShare < 1 ? { kvShare: i.kvShare } : {}),
        ...(gguf ? {} : { fraction: fit.memFraction }),
        weights: i.weightsExactMiB,
        kvBytes,
        ...(local ? { localBytes: local.bytesPerToken, ...(local.ratio === null ? { reading: local.workTokens } : { localShare: local.ratio }) } : {}),
      },
      source: gguf ? "nonKv is an allowance for llama.cpp's own work: 250 MiB were measured with one model. free is less 600 MiB of CUDA context." : vllm ? "nonKv is an assumed allowance for activations and graphs." : "Weights and KV cache share the static fraction.",
    },
    {
      name: "Requests at full context",
      value: plan.guaranteedRequests.value,
      unit: "requests",
      formula: held("context").formula,
      inputs: { ...replicas, capacity: fit.kvCapacityTokens, context: fit.contextLength, ...held("context").inputs },
      source: gguf ? "llama.cpp sets the whole context aside for each request." : "Every request uses the whole context.",
    },
  ];

  // With llama.cpp a short request takes as much room as a long one.
  if (plan.typicalRequests && !gguf) {
    list.push({
      name: "Requests at typical size",
      value: plan.typicalRequests.value,
      unit: "requests",
      formula: held("tokens").formula,
      inputs: { ...replicas, capacity: fit.kvCapacityTokens, tokens: workings.tokensPerRequest, ...held("tokens").inputs },
      source: "tokens is the typical prompt plus reply size.",
    });
  }
  if (plan.speedCeiling && workings.bandwidth) {
    list.push({
      name: "Speed ceiling per request",
      value: plan.speedCeiling.tokensPerSecond.value,
      unit: "tokens/s",
      formula: `floor(bandwidth / (weights * 1048576 + ${copies ? "ceil(requests / replicas)" : "requests"} * ${local ? "(tokens * kvBytes + min(tokens, kept) * localBytes)" : fit.stateBytesPerRequest ? "(tokens * kvBytes + stateBytes)" : "tokens * kvBytes"}) * 10) / 10`,
      inputs: {
        bandwidth: workings.bandwidth.bytesPerSecond,
        weights: fit.weightsMiBPerGpu,
        requests: plan.speedCeiling.requests,
        ...replicas,
        tokens: workings.tokensPerRequest,
        kvBytes,
        ...(fit.stateBytesPerRequest ? { stateBytes: fit.stateBytesPerRequest } : {}),
        ...(local ? { kept: local.keptTokens, localBytes: local.bytesPerToken } : {}),
      },
      source: `By memory speed: each step reads the weights and all KV cache. Bandwidth: ${workings.bandwidth.source}. A limit, not a measurement.`,
    });
  }
  if (workings.power) {
    list.push({
      name: `${plan.perSecond ? "Texts" : "Requests"} at once, by processing power`,
      value: workings.power.limit,
      unit: plan.perSecond ? "texts" : "requests",
      formula: "floor(teraflops * 1000000000000 / (2 * weights * tokens) * seconds)",
      inputs: { teraflops: workings.power.teraflops, weights: workings.power.weights, tokens: workings.tokensPerRequest, seconds: workings.power.seconds },
      source: `Each token takes one multiplication and one addition per weight. ${plan.perSecond ? "seconds is the longest wait accepted" : "weights are those that work on each token; seconds is how long a reply takes at the slowest speed accepted. Prompts that start alike take less, because the engine reads the shared part once"}. Processing power: ${workings.power.source}`,
    });
  }
  if (plan.activeUsers && workings.users) {
    list.push({
      name: "Active users",
      value: plan.activeUsers.value,
      unit: "users",
      formula: "maxActiveUsers(slots, requestsPerMinute, seconds, maxWait)",
      inputs: {
        slots: workings.users.slots,
        requestsPerMinute: workings.users.requestsPerMinute,
        seconds: workings.users.secondsPerRequest,
        maxWait: workings.users.maxWait,
      },
      source:
        "Little's law and Erlang C: the most users for whom the share of waiting requests stays at or below maxWait. " +
        "Assumes random, steady arrivals.",
    });
  }
  return list;
}

export interface PlainStep {
  title: string;
  text: string;
}

const gb = (mib: number) => `${(mib / 1024).toFixed(mib < 10240 ? 1 : 0)} GiB`;

/** The same working in four plain sentences, for readers who do not want the formulas. */
export function explainSteps(plan: Plan): PlainStep[] {
  const { fit, workings, requirement } = plan;
  const each = fit.gpuIds.length > 1 ? "Each GPU" : "The GPU";
  const start: PlainStep = {
    title: "The room",
    text: `${fit.gpuShare < 1 ? `This model may use ${Math.round(fit.gpuShare * 100)}% of the GPU, beside the others. ` : ""}${fit.memoryMiB === null ? "" : `This model was given ${gb(fit.memoryMiB)} of each GPU. `}${each} has ${gb(fit.inputs.totalMiB)} of memory. The model's weights${fit.quantized ? `, at ${fit.quantized.bits} bits,` : ""} take ${gb(fit.weightsMiBPerGpu)} of it.`,
  };
  if (!fit.fits) return [start, { title: "The result", text: fit.errors.join(" ") }];

  const cacheMiB = cacheBytes(fit) / 1048576;
  const whole = fit.engine === "llamacpp";
  const requestMiB = requestBytes(fit, whole ? fit.contextLength : workings.tokensPerRequest) / 1048576;
  const copies = fit.dpSize > 1 ? `, over ${fit.dpSize} copies of the model` : "";
  const most = plan.theoreticalRequests.value;
  const expected = plan.expectedRequests.value;
  const embeds = plan.perSecond !== null;
  const { images, audioSeconds } = workings;
  const size =
    audioSeconds !== null ? `A recording of ${audioSeconds} seconds`
    : plan.perSecond ? `A text of ${workings.inputTokens} tokens`
    : `A request of ${workings.inputTokens} tokens in${images?.count ? ` (${images.tokens} of them for ${images.count} image${images.count === 1 ? "" : "s"})` : ""} and ${workings.outputTokens} out`;
  const steps: PlainStep[] = [
    start,
    { title: "What is left", text: `The engine keeps some for its own work, which leaves ${gb(cacheMiB)} for requests.` },
    {
      title: "One request",
      text:
        whole ? `llama.cpp sets the whole ${fit.contextLength} token context aside for each request, however short. That is ${requestMiB.toFixed(0)} MB, so ${plan.typicalRequests!.value} fit at once.` :
        `${size} needs about ${requestMiB.toFixed(0)} MB, ` +
        `so ${plan.typicalRequests!.value} ${embeds ? "can be read together" : "fit at once"}${copies}. If every request filled the ${fit.contextLength} token context, ${plan.guaranteedRequests.value} would.`,
    },
    {
      title: "Hardware limit",
      text:
        (plan.limitedBy === "processing"
          ? embeds
            ? `Processing power runs out first: at most ${most} texts can be answered within ${workings.power!.seconds} seconds.`
            : `Processing power runs out first: reading the prompts and writing the replies of ${most} requests would take all of it.`
          : plan.limitedBy === "speed"
          ? `Memory speed runs out first: at the reply speed you need, at most ${most} can run at once.`
          : `Memory runs out first, so ${most} is the most that can run at once.`) + " Servers do not reach this in practice.",
    },
    {
      title: "What to expect",
      text:
        plan.speedBasis === "measured"
          ? `A benchmark of this setup held ${expected} at once.`
          : embeds
          ? `Real servers reach only part of that power. From how fast our benchmark read its prompts, plan for ${expected} at once, or ${Math.round(plan.perSecond!.expected)} a second.`
          : `Real servers reach only part of what memory, its speed and processing power allow. Scaled by our benchmark of ${ENGINE_NAMES[fit.engine]}, plan for ${expected} at once.`,
    },
  ];
  if (requirement && requirement.activeUsers !== null) {
    steps.push({
      title: "Your users",
      text: `${requirement.activeUsers} people active at the busiest time make about ${requirement.requests} ${REQUEST_WORDS[fit.kind]} at once.`,
    });
  }
  return steps;
}
