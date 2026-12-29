import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { parse } from "yaml";
import { checkFit, fetchModel, generate, parseSpecs, type ModelInfo } from "../src/index.js";

const baseline = readFileSync(new URL("../../../model-compose-standards/compose.yaml", import.meta.url), "utf8");

// Values from the Hugging Face metadata of Qwen/Qwen2.5-7B-Instruct.
const qwen: ModelInfo = {
  id: "Qwen/Qwen2.5-7B-Instruct",
  revision: "a09a35458c702b33eeacc393d103063234e8bc28",
  gated: false,
  parameters: { BF16: 7615616512 },
  fileBytes: 15231299640,
  files: ["config.json", "model-00001-of-00004.safetensors"],
  config: {
    architectures: ["Qwen2ForCausalLM"],
    num_hidden_layers: 28,
    num_attention_heads: 28,
    num_key_value_heads: 4,
    hidden_size: 3584,
    max_position_embeddings: 32768,
  },
};

const machine = (...free: number[]) =>
  parseSpecs(
    JSON.stringify({
      schemaVersion: 1,
      os: "Linux",
      arch: "x86_64",
      gpus: free.map((f, index) => ({ index, name: "GPU", memoryTotalMiB: 49140, memoryFreeMiB: f, driverVersion: "550.163.01" })),
      diskFreeMiB: 400000,
      dockerVersion: "29",
      composeVersion: "5",
      nvidiaContainerToolkit: true,
    }),
  );

const commandsOf = ({ steps }: { steps: { commands: string[] }[] }) => steps.flatMap((step) => step.commands).join("\n");

describe("parseSpecs", () => {
  it("rejects input that is not a probe report", () => {
    expect(() => parseSpecs("nope")).toThrow(/not a complete machine report/);
    expect(() => parseSpecs("{}")).toThrow(/probe\.sh/);
    expect(() => parseSpecs('{"schemaVersion":1,"gpus":[{}]}')).toThrow(/report is not complete/);
  });
});

describe("checkFit", () => {
  it("computes KV size and picks one GPU when it is enough", () => {
    const fit = checkFit(qwen, machine(48632, 48480));
    expect(fit).toMatchObject({ fits: true, tpSize: 1, gpuIds: [0], contextLength: 32768 });
    expect(fit.kvBytesPerTokenPerGpu).toBe(57344);
    expect(fit.weightsMiBPerGpu).toBe(14671);
    // reserve = 512 + 6144 + 128 + 64 + 256 = 7104 MiB
    expect(fit.memFraction).toBe(0.852);
  });

  it("uses the emptier GPU", () => {
    expect(checkFit(qwen, machine(2000, 48480)).gpuIds).toEqual([1]);
  });

  it("splits across GPUs when one is too small", () => {
    expect(checkFit(qwen, machine(20000, 20000))).toMatchObject({ fits: true, tpSize: 2, gpuIds: [0, 1] });
  });

  it("reports a model that does not fit", () => {
    const fit = checkFit(qwen, machine(12000));
    expect(fit.fits).toBe(false);
    expect(fit.errors[0]).toMatch(/The model alone takes about 14 GiB, and the card has 48 GiB, of which 12 GiB are free/);
    expect(fit.blocked).toBe("busy");
    expect(() => generate(baseline, qwen, fit)).toThrow(/No files can be made/);
  });

  it("never accepts a fit that leaves no schedulable request", () => {
    for (let free = 20000; free <= 30000; free += 100) {
      const fit = checkFit(qwen, machine(free));
      expect(fit.fits).toBe(fit.guaranteedRequests >= 1);
    }
  });

  it("reports a machine without a GPU", () => {
    expect(checkFit(qwen, machine()).errors[0]).toMatch(/lists no NVIDIA GPU/);
  });

  it("caps context at the model maximum and flags unknown architectures", () => {
    const odd = { ...qwen, config: { ...qwen.config, architectures: ["DeepseekV3ForCausalLM"] } };
    const fit = checkFit(odd, machine(48632), { contextLength: 100000 });
    expect(fit.contextLength).toBe(32768);
    expect(fit.warnings.join(" ")).toMatch(/lowered/);
    expect(fit.warnings.join(" ")).toMatch(/not confirmed/);
  });
});

describe("generate", () => {
  const files = generate(baseline, qwen, checkFit(qwen, machine(20000, 20000)), { port: 12000 });
  const service = parse(files.compose).services.inference;

  it("changes only what the fit requires", () => {
    const values: Record<string, string> = { MODEL_PATH: "./models", MODEL_DIR: qwen.id, SERVED_MODEL_NAME: "qwen2-5-7b-instruct", MEM_FRACTION_STATIC: checkFit(qwen, machine(20000, 20000)).memFraction.toFixed(3) };
    const expected = parse(baseline.replace(/\$\{(\w+):[-?]([^}]*)\}/g, (_, name, usual) => values[name] ?? usual));
    expected.name = "qwen2-5-7b-instruct";
    const inference = expected.services.inference;
    inference.ports = ["12000:8000"];
    inference.deploy.resources.reservations.devices[0].device_ids = ["0", "1"];
    inference.command = [...inference.command.map((c: string) => c.replace("requests=16", "requests=6")), "--tp-size=2"];
    expect(parse(files.compose)).toEqual(expected);
    expect(service.cap_drop).toEqual(["ALL"]);
    // Values are written once, with nothing to look up and no explanations.
    expect(files.compose).not.toMatch(/#|\$/);
  });

  it("keeps the key as the only variable, and a dollar sign of the user's own as it is", () => {
    const made = generate(baseline, qwen, checkFit(qwen, machine(48632)), { apiKey: "a-key-of-mine", engineOptions: ["--note", "${MODEL_DIR}"] });
    expect(made.env).toBe("API_KEY=a-key-of-mine\n");
    expect(made.compose.match(/\$+\{[^}]*\}/g)).toEqual(["${API_KEY:?}", "$${MODEL_DIR}"]);
    expect(files.env).toMatch(/^# No API key/);
  });

  it("names the project after the model, and the environment when there is one of its own", () => {
    const named = (environment?: string) => parse(generate(baseline, qwen, checkFit(qwen, machine(48632)), { environment }).compose).name;
    expect([undefined, "prod", "qwen2-5-7b-instruct", "test"].map(named)).toEqual([...Array(3).fill("qwen2-5-7b-instruct"), "qwen2-5-7b-instruct-test"]);
  });

  it("writes a pinned download command", () => {
    expect(commandsOf(files)).toContain(`--revision ${qwen.revision}`);
    expect(commandsOf(files)).not.toContain("hf auth login");
  });

  it("rejects values that could break out of a command or file", () => {
    const fit = checkFit(qwen, machine(48632));
    expect(() => generate(baseline, qwen, fit, { modelPath: "./m; rm -rf /" })).toThrow(/model path/);
    expect(() => generate(baseline, qwen, fit, { servedModelName: "a\nB=1" })).toThrow(/served model name/);
    expect(() => generate(baseline, { ...qwen, id: "a/b;c" }, fit)).toThrow(/not a full model name/);
  });
});

describe("measured on an L40S", () => {
  it("never predicts more KV capacity than SGLang allocated", () => {
    // SGLang v0.5.16 allocated 482625 tokens with 48632 MiB reported free.
    const { kvCapacityTokens } = checkFit(qwen, machine(48632));
    expect(kvCapacityTokens).toBeLessThanOrEqual(482625);
    expect(kvCapacityTokens).toBeGreaterThan(482625 * 0.9);
  });
});

describe("running requests", () => {
  const fit = checkFit(qwen, machine(48632));

  it("never exceeds what fits at full context by default", () => {
    expect(fit.guaranteedRequests).toBe(14); // measured: 14 ran together
    const files = generate(baseline, qwen, fit);
    expect(files.compose).toMatch(/--max-(running-requests|num-seqs)=15\n/);
    expect(files.warnings.join(" ")).toMatch(/lowered from 16 to 15: 14 requests fit/);
  });

  it("keeps the default of 16 when it fits", () => {
    const files = generate(baseline, qwen, checkFit(qwen, machine(48632), { contextLength: 4096 }));
    expect(files.compose).toMatch(/--max-(running-requests|num-seqs)=16\n/);
    expect(files.warnings).toEqual([]);
  });

  it("honours an explicit value but warns when it may not fit", () => {
    const files = generate(baseline, qwen, fit, { maxRunningRequests: 64 });
    expect(files.compose).toMatch(/--max-(running-requests|num-seqs)=64\n/);
    expect(files.warnings.join(" ")).toMatch(/exceed the 14/);
  });
});

describe("weights, disk and custom code", () => {
  const weights = (model: ModelInfo) => checkFit(model, machine(48632)).weightsMiBPerGpu;

  it("sizes 32-bit checkpoints as bfloat16", () => {
    expect(weights({ ...qwen, parameters: { F32: 7615616512 } })).toBe(14671);
  });

  it("uses the file size for quantized checkpoints", () => {
    const quantized = { ...qwen, fileBytes: 4096 * 1024 * 1024, config: { ...qwen.config, quantization_config: {} } };
    expect(weights(quantized)).toBe(4137); // 4096 plus 1%
  });

  it("refuses an unknown dtype without a file size", () => {
    expect(() => weights({ ...qwen, parameters: { XYZ: 1 }, fileBytes: null })).toThrow(/cannot be checked/);
  });

  it("reports a full disk", () => {
    const fit = checkFit(qwen, { ...machine(48632), diskFreeMiB: 1000 });
    expect(fit.errors.join(" ")).toMatch(/The download takes about 14 GiB/);
  });

  it("rejects a tensor-parallel size the machine cannot provide", () => {
    expect(() => checkFit(qwen, machine(48632), { tpSize: 2 })).toThrow(/Tensor-parallel/);
  });

  it("trusts custom code only when asked", () => {
    const custom = { ...qwen, config: { ...qwen.config, auto_map: {} } };
    const fit = checkFit(custom, machine(48632));
    const untrusted = generate(baseline, custom, fit);
    expect(untrusted.compose).not.toContain("--trust-remote-code");
    expect(untrusted.actions.join(" ")).toMatch(/custom code/);
    expect(generate(baseline, custom, fit, { trustRemoteCode: true }).compose).toContain("--trust-remote-code");
  });
});

const vllmBaseline = readFileSync(
  new URL("../../../model-compose-standards/compose.vllm.yaml", import.meta.url),
  "utf8",
);

describe("vLLM", () => {
  const fit = checkFit(qwen, machine(48632), { engine: "vllm" });
  const files = generate(vllmBaseline, qwen, fit);

  it("sizes memory against total capacity", () => {
    expect(fit).toMatchObject({ engine: "vllm", fits: true, memFraction: 0.92 });
    expect(checkFit(qwen, machine(30000), { engine: "vllm" }).memFraction).toBe(0.598);
  });

  it("writes vLLM settings and no spare slot", () => {
    expect(files.compose).toContain("--gpu-memory-utilization=0.920\n");
    expect(fit.guaranteedRequests).toBe(15);
    expect(files.compose).toMatch(/--max-(running-requests|num-seqs)=15\n/);
    expect(files.compose).not.toContain("queued");
    expect(parse(files.compose).services.inference.command).not.toContain("--tensor-parallel-size=1");
    expect(files.warnings).toEqual([expect.stringMatching(/lowered from 16 to 15: 15 requests fit/)]);
  });

  it("rejects the other engine's baseline", () => {
    expect(() => generate(baseline, qwen, fit)).toThrow(/not a vllm one/);
  });

  it("warns when the image needs a newer driver", () => {
    const newer = generate(vllmBaseline, qwen, fit, { engineImage: "vllm/vllm-openai:v0.40.0-cu132" });
    expect(newer.actions.join(" ")).toMatch(/580 or newer; found 550/);
  });
});

describe("FP8 KV cache and carried warnings", () => {
  const plain = checkFit(qwen, machine(48632));
  const fp8 = checkFit(qwen, machine(48632), { kvCacheDtype: "fp8" });

  it("halves KV memory", () => {
    expect(fp8.kvBytesPerTokenPerGpu).toBe(plain.kvBytesPerTokenPerGpu / 2);
    expect(fp8.kvCapacityTokens).toBeGreaterThanOrEqual(plain.kvCapacityTokens * 2 - 1);
  });

  it("adds the flag for vLLM only when asked", () => {
    const on = checkFit(qwen, machine(48632), { engine: "vllm", kvCacheDtype: "fp8" });
    const files = generate(vllmBaseline, qwen, on);
    expect(parse(files.compose).services.inference.command).toContain("--kv-cache-dtype=fp8_e4m3");
    expect(files.warnings.join(" ")).toMatch(/check quality/);
    const off = checkFit(qwen, machine(48632), { engine: "vllm" });
    expect(generate(vllmBaseline, qwen, off).compose).not.toContain("kv-cache-dtype");
  });

  it("refuses FP8 with SGLang, which failed to start", () => {
    expect(fp8.fits).toBe(false);
    expect(() => generate(baseline, qwen, fp8)).toThrow(/does not start/);
  });

  it("repeats the unverified warning on the generated files", () => {
    const odd = { ...qwen, config: { ...qwen.config, architectures: ["NemotronHForCausalLM"] } };
    expect(generate(baseline, odd, checkFit(odd, machine(48632))).warnings.join(" ")).toMatch(/not confirmed/);
  });
});

describe("Llama and Mistral", () => {
  // Layer and head counts are the Mistral-7B-Instruct-v0.3 values; Llama 3.1 8B uses the same ones.
  const shape = {
    num_hidden_layers: 32,
    num_attention_heads: 32,
    num_key_value_heads: 8,
    hidden_size: 4096,
    max_position_embeddings: 32768,
  };

  it.each([
    ["LlamaForCausalLM", 8030261248],
    ["MistralForCausalLM", 7248023552],
  ])("%s uses the standard formula on both engines", (architecture, parameters) => {
    const model = { ...qwen, parameters: { BF16: parameters }, config: { ...shape, architectures: [architecture] } };
    for (const engine of ["sglang", "vllm"] as const) {
      const fit = checkFit(model, machine(48632), { engine });
      expect(fit).toMatchObject({ fits: true, kvBytesPerTokenPerGpu: 131072, warnings: [] });
    }
  });

  it("skips duplicate original-format weights when downloading", () => {
    const fit = checkFit(qwen, machine(48632));
    const files = ["model-00001-of-00003.safetensors", "consolidated.safetensors", "original/consolidated.00.pth"];
    expect(commandsOf(generate(baseline, { ...qwen, files }, fit))).toContain(
      '--exclude "original/*" --exclude "consolidated*"',
    );
    expect(commandsOf(generate(baseline, { ...qwen, files: ["consolidated.safetensors"] }, fit))).not.toContain("--exclude");
  });
});

describe("fetchModel", () => {
  it("sends the token only to huggingface.co and explains refusals", async () => {
    const seen: string[] = [];
    const fake = (async (url: string) => {
      seen.push(url);
      return new Response("", { status: 401 });
    }) as typeof fetch;
    await expect(fetchModel("org/private", { token: "t", fetch: fake })).rejects.toMatchObject({ code: "MODEL-NOT-FOUND", message: expect.stringMatching(/no public model named org\/private/) });
    expect(seen.every((u) => u.startsWith("https://huggingface.co/"))).toBe(true);
  });
});
