import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, afterEach, describe, expect, it } from "vitest";
import { failedTool, missingTool, runAction, runBenchmark, runServiceBenchmark, runShown, searchCapacity, type Action, type System } from "../src/index.js";
import type { DeploymentRecord } from "@bring-me-model/core";

const base = fileURLToPath(new URL("../../../workspace/", import.meta.url));
mkdirSync(base, { recursive: true });
const dir = mkdtempSync(join(base, "runner-test-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const manifest: DeploymentRecord = {
  model: "org/model",
  revision: "a".repeat(40),
  gated: false,
  engine: "vllm",
  kvCacheDtype: "bfloat16",
  contextLength: 32768,
  project: "model-test",
  servedName: "model",
  tpSize: 1,
  dpSize: 1,
  gpuNames: ["NVIDIA L40S"],
  exclude: ["original/*"],
};
const folder = join(dir, "deploy");
mkdirSync(join(folder, "models/org/model"), { recursive: true });
// JSON is YAML too.
writeFileSync(join(folder, "compose.yaml"), JSON.stringify({ "x-bring-me-model": manifest }));
writeFileSync(join(folder, "models/org/model/config.json"), "{}");

interface Fake {
  usedMiB?: number;
  portFree?: boolean;
  projects?: { Name: string; Status: string; ConfigFiles: string }[];
  command?: string[];
  apiKey?: string;
  /** Status and restarts of the container at each look; the last one stays. */
  containers?: string[];
  log?: string;
  /** Looks until it answers. */
  readyAfter?: number;
}
const ours = (status: string) => [{ Name: manifest.project, Status: status, ConfigFiles: join(folder, "compose.yaml") }];

function setup(fake: Fake = {}, answer = true) {
  const ran: string[] = [];
  const asked: string[] = [];
  const logged: string[] = [];
  const looks = [...(fake.containers ?? ["running|0"])];
  let healthChecks = 0;
  const system: System = {
    capture: async (program, args) => {
      if (program === "nvidia-smi") return `0, ${fake.usedMiB ?? 11}\n`;
      if (args.includes("config")) {
        return JSON.stringify({
          name: manifest.project,
          services: {
            inference: {
              image: "img",
              command: fake.command,
              environment: { OPENAI_API_KEY: fake.apiKey },
              ports: [{ published: "11599" }],
              deploy: { resources: { reservations: { devices: [{ device_ids: ["0"] }] } } },
              volumes: [{ target: "/models", source: join(folder, "models") }],
            },
          },
        });
      }
      if (args.includes("-q")) return "abc\n";
      if (args[0] === "inspect") {
        const look = looks.length > 1 ? looks.shift() : looks[0];
        return ["inference", "a", "b"].map((service) => `${service}|${look}\n`).join("");
      }
      if (args.includes("logs")) return fake.log ?? "";
      return args.includes("ls") ? JSON.stringify(fake.projects ?? []) : "";
    },
    stream: async (program, args) => void ran.push([program, ...args].join(" ")),
    portFree: async () => fake.portFree ?? true,
    healthy: async () => healthChecks++ >= (fake.readyAfter ?? 0),
    wait: async () => {},
  };
  const context = { system, confirm: async (m: string) => (asked.push(m), answer), log: (line: string) => void logged.push(line) };
  return { context, ran, asked, logged, act: (action: Action) => runAction(action, folder, context) };
}

describe("runAction", () => {
  it("lists stopped containers too", async () => {
    const run = setup({ projects: ours("exited(1)") });
    await run.act("ps");
    expect(run.ran).toEqual(["docker compose ps -a"]);
  });

  it("shows the command and runs it only after a yes", async () => {
    const yes = setup();
    expect(await yes.act("up")).toBe(true);
    expect(yes.asked[0]).toContain("docker compose up -d");
    expect(yes.ran).toEqual(["docker compose up -d"]);
    const no = setup({}, false);
    expect(await no.act("up")).toBe(false);
    expect(no.ran).toEqual([]);
  });

  it("restarts with the files as they are now", async () => {
    const run = setup({ projects: ours("running(1)") });
    await run.act("restart");
    expect(run.ran).toEqual(["docker compose up -d --force-recreate"]);
  });

  it.each([
    ["a busy GPU", { usedMiB: 4000 }, /GPU 0 is already in use.*3\.9 GiB/],
    ["a taken port", { portFree: false }, /Port 11599/],
    ["another folder's project", { projects: [{ Name: manifest.project, Status: "running(1)", ConfigFiles: "/x/c.yaml" }] }, /Another folder already runs/],
    ["a running deployment", { projects: ours("running(1)") }, /already running/],
  ])("refuses to start with %s", async (_name, fake, message) => {
    const run = setup(fake);
    await expect(run.act("up")).rejects.toThrow(message);
    expect(run.ran).toEqual([]);
  });

  it("never stops or removes what it cannot identify", async () => {
    const other = [{ Name: manifest.project, Status: "running(1)", ConfigFiles: "/x/c.yaml" }];
    for (const action of ["stop", "down"] as const) {
      await expect(setup({ projects: other }).act(action)).rejects.toThrow(/is not touched/);
      await expect(setup().act(action)).rejects.toThrow(/nothing to act on/);
    }
    await expect(runAction("down", dir, setup().context)).rejects.toThrow(/not made by Bring Me Model/);
  });

  it("downloads the pinned revision and skips duplicate weights", async () => {
    const run = setup();
    await run.act("download");
    expect(run.ran[0]).toBe(
      `hf download org/model --revision ${manifest.revision} --local-dir ${join(folder, "models/org/model")} --exclude original/*`,
    );
  });
});

const fakeStep = (limit: number) => async (concurrency: number) => ({
  concurrency,
  completed: concurrency,
  failed: 0,
  preemptions: 0,
  firstTokenP99Seconds: 1,
  tokensPerSecondMean: concurrency <= limit ? 30 : 10,
});
const targets = { minTokensPerSecond: 20, maxFirstTokenSeconds: 3 };

describe("searchCapacity", () => {
  it.each([[0], [1], [8], [53], [100]])("finds a limit of %i", async (limit) => {
    const steps = await searchCapacity(fakeStep(limit), targets, 256);
    const passed = steps.filter((s) => s.tokensPerSecondMean >= 20).map((s) => s.concurrency);
    expect(Math.max(0, ...passed)).toBe(limit);
  });

  it("stops at the maximum", async () => {
    const steps = await searchCapacity(fakeStep(1000), targets, 20);
    expect(steps.map((s) => s.concurrency)).toEqual([1, 2, 4, 8, 16, 20]);
  });
});

describe("runBenchmark", () => {
  it("measures a streaming server and records the setup", async () => {
    const stream = 'data: {"choices":[{}]}\n\ndata: {"choices":[{}]}\n\ndata: {"choices":[],"usage":{"completion_tokens":2}}\n\n';
    const keys = new Set<string | null>();
    const send = (async (url: string, init?: RequestInit) => {
      keys.add(new Headers(init?.headers).get("Authorization"));
      if (url.endsWith("/metrics")) return new Response('vllm:num_preemptions_total{a="b"} 0\n');
      const parts = stream.split(/(?<=\n\n)/);
      return new Response(
        new ReadableStream({
          async pull(controller) {
            await new Promise((done) => setTimeout(done, 2));
            const part = parts.shift();
            if (part) controller.enqueue(new TextEncoder().encode(part));
            else controller.close();
          },
        }),
      );
    }) as typeof fetch;
    const run = setup({ projects: ours("running(1)"), apiKey: "bmm-secret" });
    const saved: number[] = [];
    const logged: string[] = [];
    const result = await runBenchmark(
      folder,
      {
        inputTokens: 10, outputTokens: 2, targets: { minTokensPerSecond: 1, maxFirstTokenSeconds: 3 },
        maxConcurrency: 2, fetch: send, random: () => 0.5, onProgress: (r) => saved.push(r.steps.length),
      },
      { ...run.context, log: (line) => logged.push(line) },
    );
    expect(saved).toEqual([1, 2]);
    expect(logged.at(-1)).toMatch(/capacity may be higher/);
    expect(result).toMatchObject({ model: "org/model", engine: "vllm", image: "img", inputTokens: 10 });
    expect(result!.steps.map((s) => [s.concurrency, s.completed, s.failed])).toEqual([[1, 2, 0], [2, 4, 0]]);
    expect(run.asked[0]).toMatch(/Load test/);
    expect([...keys]).toEqual(["Bearer bmm-secret"]);
    expect(logged.join() + run.asked.join()).not.toContain("bmm-secret");
  });

  it("counts the request limit over all data-parallel copies", async () => {
    const run = setup(
      { projects: ours("running(1)"), command: ["--max-num-seqs=4", "--data-parallel-size=3", "--tensor-parallel-size=2"] },
      false,
    );
    await runBenchmark(folder, { inputTokens: 10, outputTokens: 2, targets: { minTokensPerSecond: 1, maxFirstTokenSeconds: 3 } }, run.context);
    expect(run.asked[0]).toMatch(/up to 12 at once/);
  });
});

describe("runServiceBenchmark", () => {
  const made = (kind: "embedding" | "speech") => writeFileSync(join(folder, "compose.yaml"), JSON.stringify({ "x-bring-me-model": { ...manifest, kind } }));
  afterEach(() => writeFileSync(join(folder, "compose.yaml"), JSON.stringify({ "x-bring-me-model": manifest })));

  it("measures texts a second and the wait, with the key and without showing it", async () => {
    made("embedding");
    const bodies: any[] = [];
    const send = (async (url: string, init?: RequestInit) => {
      expect([url, new Headers(init?.headers).get("Authorization")]).toEqual(["http://127.0.0.1:11599/v1/embeddings", "Bearer bmm-secret"]);
      bodies.push(JSON.parse(init!.body as string));
      await new Promise((done) => setTimeout(done, 5));
      return new Response("{}");
    }) as typeof fetch;
    const run = setup({ projects: ours("running(1)"), apiKey: "bmm-secret", command: ["--max-num-seqs=3"] });
    const result = (await runServiceBenchmark(folder, { inputTokens: 7, seconds: 0.05, fetch: send }, run.context))!;
    expect(result).toMatchObject({ kind: "embedding", model: "org/model", inputTokens: 7, recording: null });
    expect(result.steps.map((s) => s.concurrency)).toEqual([1, 2, 3]);
    expect(result.steps.every((s) => s.failed === 0 && s.perSecond > 0 && s.waitP95Seconds >= s.waitMedianSeconds)).toBe(true);
    expect(bodies[0].input).toHaveLength(7);
    expect(bodies[0].input).not.toEqual(bodies[1].input);
    expect(run.logged.at(-1)).toMatch(/Most in a second/);
    expect(run.logged.join() + run.asked.join()).not.toContain("bmm-secret");
    await expect(runServiceBenchmark(folder, { inputTokens: 40000, fetch: send }, run.context)).rejects.toThrow(/longer than/);
  });

  it("sends a recording, and stops at the first failure", async () => {
    made("speech");
    let sent = 0;
    const send = (async (url: string, init?: RequestInit) => {
      expect(url).toMatch(/audio\/transcriptions$/);
      expect(((init!.body as FormData).get("file") as File).name).toBe("config.json");
      return new Response("{}", { status: ++sent > 1 ? 500 : 200 });
    }) as typeof fetch;
    const run = setup({ projects: ours("running(1)") });
    const recording = join(folder, "models/org/model/config.json");
    expect((await runServiceBenchmark(folder, { recording, seconds: 0.02, fetch: send }, run.context))!.steps).toMatchObject([{ concurrency: 1, completed: 0, failed: 1 }]);
    await expect(runServiceBenchmark(folder, {}, run.context)).rejects.toThrow(/recording of yours/);
    await expect(runServiceBenchmark(folder, { recording: "/none.wav" }, run.context)).rejects.toThrow(/cannot be read/);
  });
});

describe("starting and logs", () => {
  const key = "bmm-0123456789secret";
  const start = async (fake: Fake) => { const run = setup({ apiKey: key, ...fake }); return { run, problem: await run.act("up").then(() => null, (e) => e) }; };

  it("waits until the server answers, and says how far it is and how to use it", async () => {
    const { run, problem } = await start({ readyAfter: 12, log: `x\nLoading shards 40% api_key='${key}'\n` });
    expect(problem).toBeNull();
    expect(run.logged.join("\n")).toMatch(/Waiting until it is ready[^]*Still loading after 15 seconds: Loading shards 40%[^]*model is ready after 36 seconds\..*http:\/\/localhost:11599\/v1/);
    expect(run.logged.join()).not.toContain(key);
  });

  it.each([
    ["SERVER-MEMORY", "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"],
    ["SERVER-MEMORY", "RuntimeError: Not enough memory. Please try to increase --mem-fraction-static."],
    ["SERVER-MEMORY", "ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate CUDA0 buffer of size 1"],
    ["SERVER-CUDA", "The NVIDIA driver on your system is too old (found version 11040)."],
    ["SERVER-GPU", "RuntimeError: No CUDA GPUs are available"],
    ["SERVER-MODEL", "llama_model_load: error loading model: unknown model architecture: 'brand9'"],
    ["SERVER-FILES", "gguf_init_from_file: failed to open GGUF file '/models/a/b.gguf' (No such file or directory)"],
    ["SERVER-SETTING", "error: invalid argument: --port=8000"],
    ["SERVER-FILES", "ggml_cuda_init: no CUDA-capable device is detected\nwarning: no usable GPU found\nfailed to open GGUF file '/models/a.gguf' (No such file or directory)"],
    ["PORT-USED", "[Errno 98] error while attempting to bind: address already in use"],
    ["SERVER-STOPPED", "server_args=ServerArgs(trust_remote_code=False)\nSegmentation fault"],
  ])("names the cause %s from the log, without the key", async (code, line) => {
    for (const containers of [["running|0", "restarting|1"], ["exited|0"], ["running|0", "running|1"]]) {
      const { problem } = await start({ containers, readyAfter: 99, log: `starting with ${key}\n${line}\nbye\n` });
      expect(problem).toMatchObject({ code, next: expect.stringMatching(/\S/) });
      expect(problem.details).toContain(line.split("\n").at(-1));
      expect(problem.details).not.toContain(key);
    }
  });

  it("shows the log without keys, and the state of each model last", async () => {
    const run = setup({ projects: ours("running(1)"), apiKey: key, log: `key ${key}\nCUDA out of memory\n`, containers: ["restarting|4"] });
    await run.act("logs");
    expect(run.logged[0]).toBe("key (hidden)\nCUDA out of memory");
    expect(run.logged.at(-1)).toMatch(/model: stops again and again\. Likely cause: The GPU has too little free memory/);
    const fine = setup({ projects: ours("running(1)"), log: "old: CUDA out of memory" });
    await fine.act("ps");
    expect(fine.logged).toEqual(["model: ready on port 11599."]);
    await expect(setup().act("logs")).rejects.toThrow(/no log yet/);
  });

  it("says in plain words why a program failed", () => {
    expect(failedTool("docker", 1, "permission denied while trying to connect to the Docker daemon socket")).toMatchObject({ code: "DOCKER-ACCESS" });
    expect(failedTool("docker", 1, "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?")).toMatchObject({ code: "DOCKER-DOWN" });
    expect(failedTool("docker", 1, "Bind for 0.0.0.0:11502 failed: port is already allocated")).toMatchObject({ code: "PORT-USED" });
    expect(failedTool("docker", 1, "failed to create network x_default: Error response from daemon: all predefined address pools have been fully subnetted")).toMatchObject({ title: "Docker has no network addresses left." });
    // What it said is part of the message, for those who cannot see its output.
    expect(failedTool("docker", 1, "one\nsomething new went wrong\n", true)).toMatchObject({ why: "something new went wrong" });
    expect(failedTool("hf", 1, "", true)).toMatchObject({ code: "TOOL-FAILED", why: "The lines above say why.", next: expect.stringMatching(/again/) });
    expect(missingTool("hf", Object.assign(new Error("spawn hf ENOENT"), { code: "ENOENT" }))).toMatchObject({ code: "TOOL-MISSING", next: expect.stringMatching(/pip install/) });
  });

  it("takes keys out of shown output, also when they arrive in two parts", async () => {
    let shown = "";
    const script = `process.stdout.write("a ${key.slice(0, 9)}"); setTimeout(() => { process.stdout.write("${key.slice(9)} b\\n"); process.exit(3); }, 50)`;
    const problem = await runShown(process.execPath, ["-e", script], (text) => { shown += text; }, { hide: [key] }).catch((e) => e);
    expect(shown).toBe("a (hidden) b\n");
    expect(problem).toMatchObject({ code: "TOOL-FAILED" });
  });
});

describe("a llama.cpp deployment", () => {
  const own = join(dir, "gguf");
  const record = { ...manifest, engine: "llamacpp" as const, quantization: "Q4_K_M", files: ["m-Q4_K_M.gguf"], exclude: [], contextLength: 32768 };
  mkdirSync(join(own, "models/org/model"), { recursive: true });
  writeFileSync(join(own, "compose.yaml"), JSON.stringify({ "x-bring-me-model": record }));
  const prepare = (projects: object[] = []) => {
    const run = setup({}, false);
    const { capture } = run.context.system;
    run.context.system.capture = async (program, args) => {
      if (args.includes("ls")) return JSON.stringify(projects);
      const said = await capture(program, args);
      if (!args.includes("config")) return said;
      const config = JSON.parse(said);
      Object.assign(config.services.inference, {
        environment: { LLAMA_ARG_N_PARALLEL: "4", LLAMA_ARG_CTX_SIZE: "32768", OPENAI_API_KEY: "k" }, volumes: [{ target: "/models", source: join(own, "models") }],
      });
      return JSON.stringify(config);
    };
    return run;
  };

  it("downloads its version alone, and starts only when that is there", async () => {
    const run = prepare();
    await runAction("download", own, { ...run.context, confirm: async () => true });
    expect(run.ran[0]).toMatch(/hf download org\/model m-Q4_K_M\.gguf --revision a{40}/);
    await expect(runAction("up", own, run.context)).rejects.toThrow(/no complete GGUF model/);
  });

  it("reads the context of one request, and how many run at once, from its settings", async () => {
    const run = prepare([{ Name: manifest.project, Status: "running(1)", ConfigFiles: join(own, "compose.yaml") }]);
    const sizes = { inputTokens: 8000, outputTokens: 100, targets: { minTokensPerSecond: 1, maxFirstTokenSeconds: 3 } };
    await runBenchmark(own, sizes, run.context);
    expect(run.asked[0]).toMatch(/up to 4 at once/);
    await expect(runBenchmark(own, { ...sizes, inputTokens: 8192 }, run.context)).rejects.toThrow(/longer than the 8192 tokens/);
  });
});

describe("a folder with several models", () => {
  const both = join(dir, "both");
  const records = ["a", "b"].map((service) => ({ ...manifest, model: `org/${service}`, service, servedName: service, exclude: [] }));
  mkdirSync(both);
  writeFileSync(join(both, "compose.yaml"), JSON.stringify({ "x-bring-me-model": records }));
  const service = (port: string) => ({
    image: "img", ports: [{ published: port }], deploy: { resources: { reservations: { devices: [{ device_ids: ["0"] }] } } },
    volumes: [{ target: "/models", source: join(both, "models") }],
  });
  const prepare = (busyPort = 0) => {
    const run = setup();
    const { capture } = run.context.system;
    run.context.system.capture = async (program, args, cwd) =>
      args.includes("config") ? JSON.stringify({ name: manifest.project, services: { a: service("11601"), b: service("11602") } }) : capture(program, args, cwd);
    run.context.system.portFree = async (port) => port !== busyPort;
    return run;
  };

  it("downloads each, and starts them only when all are there and every port is free", async () => {
    const run = prepare();
    await runAction("download", both, run.context);
    expect(run.ran).toHaveLength(2);
    await expect(runAction("up", both, run.context)).rejects.toThrow(/not downloaded/);
    for (const name of ["a", "b"]) {
      mkdirSync(join(both, "models/org", name), { recursive: true });
      writeFileSync(join(both, "models/org", name, name === "a" ? "config.json" : "params.json"), "{}");
    }
    await expect(runAction("up", both, prepare(11602).context)).rejects.toThrow(/Port 11602/);
    await runAction("up", both, run.context);
    expect(run.ran.at(-1)).toBe("docker compose up -d");
    expect(run.asked.at(-1)).toMatch(/a: uses GPU 0[^]*b: uses GPU 0/);
  });

  it("asks which model to benchmark", async () => {
    const options = { inputTokens: 10, outputTokens: 2, targets: { minTokensPerSecond: 1, maxFirstTokenSeconds: 3 } };
    await expect(runBenchmark(both, options, prepare().context)).rejects.toThrow(/Name one of: a, b/);
  });
});
