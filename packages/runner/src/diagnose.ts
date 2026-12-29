import { hideSecrets, Problem, type ProblemCode } from "@bring-me-model/core";

type Cause = [pattern: RegExp, code: ProblemCode, title: string, next: string];

/** What programs say when they fail, most telling first. */
const TOOLS: Cause[] = [
  [/permission denied[^]*docker|docker[^]*permission denied/i, "DOCKER-ACCESS", "You may not use Docker on this machine.", "Ask its administrator to add you to the docker group, then sign in again."],
  [/cannot connect to the docker daemon|is the docker daemon running/i, "DOCKER-DOWN", "Docker is not running.", "Start it, for example with: sudo systemctl start docker"],
  [/port is already allocated|address already in use/i, "PORT-USED", "The port is already in use.", "Change the first number under ports in compose.yaml, or stop what uses it."],
  [/could not select device driver|nvidia-container-cli|unknown runtime[^]*nvidia/i, "SERVER-GPU", "Docker cannot use the GPU.", "Install the NVIDIA Container Toolkit, or check that the driver works with: nvidia-smi"],
  [/address pools have been fully subnetted|non-overlapping IPv4 address pool/i, "TOOL-FAILED", "Docker has no network addresses left.", "Too many Docker networks exist on this machine. Files made by this version need none of their own: delete this deployment and load the model again. For other programs, the administrator can remove unused networks with: docker network prune"],
  [/no space left on device/i, "DISK-FULL", "The disk is full.", "Free some space, then try again. Docker keeps its images on the system disk."],
  [/manifest unknown|pull access denied|failed to resolve reference/i, "TOOL-FAILED", "The engine's image could not be downloaded.", "Check the image name in compose.yaml, and the internet connection."],
  [/required variable|variable is not set/i, "INPUT", "A setting is missing in .env.", "Compare .env with the one that was generated."],
  [/yaml:|validating .*compose|additional propert/i, "INPUT", "compose.yaml has a mistake in it.", "Undo the last edit, or generate the files again."],
  [/gated repo|401 client error|403 client error|restricted/i, "MODEL-LOCKED", "Hugging Face did not allow the download.", "Accept the model's terms on its page, then sign in with: hf auth login"],
];

const NAMES: Record<string, [name: string, install: string]> = {
  docker: ["Docker", "Install Docker Engine with the Compose plugin: docs.docker.com/engine/install"],
  hf: ["The Hugging Face download tool (hf)", "Install it with: pip install -U huggingface_hub"],
  "nvidia-smi": ["The NVIDIA driver (nvidia-smi)", "Install the NVIDIA driver for this GPU."],
};

/** A program that could not be started. */
export function missingTool(program: string, error: Error): Problem {
  const [name, install] = NAMES[program] ?? [program, "Install it, then try again."];
  return (error as { code?: string }).code === "ENOENT"
    ? new Problem("TOOL-MISSING", `${name} is not installed here, or not found.`, { next: install, details: error.message })
    : new Problem("TOOL-FAILED", `${name} could not be started.`, { next: "Check that you may run it.", details: error.message });
}

const lastLine = (text: string) => text.trim().split("\n").at(-1)?.trim().slice(0, 300) ?? "";

/** A program that ended with an error, from what it printed; `shown` when it wrote straight to the terminal instead. */
export function failedTool(program: string, code: number | null, text = "", shown = false): Problem {
  const details = `${program} ended with code ${code}.\n${text.trim().slice(-4000)}`;
  const cause = TOOLS.find(([pattern]) => pattern.test(text));
  if (cause) return new Problem(cause[1], cause[2], { next: cause[3], details });
  const name = NAMES[program]?.[0] ?? program;
  return new Problem("TOOL-FAILED", `${name} did not finish.`, {
    why: hideSecrets(lastLine(text)) || (shown ? "The lines above say why." : ""), next: program === "hf" ? "Run the download again: it goes on where it stopped." : "Correct that, then try again.", details,
  });
}

/** What inference servers write to their log when they cannot start, most telling first. */
const SERVERS: Cause[] = [
  [/out of memory|OutOfMemoryError|not enough memory|no available memory for the cache|failed to allocate .*buffer|unable to allocate .*buffer/i, "SERVER-MEMORY", "The GPU has too little free memory.", "See what else uses it with nvidia-smi. Stop that, or make new files with a shorter context or fewer requests."],
  [/driver version is insufficient|driver on your system is too old|unsatisfied condition: cuda/i, "SERVER-CUDA", "The NVIDIA driver is too old for this engine.", "Update the driver, or choose an engine image for an older CUDA version."],
  [/contains custom code|set the option .?trust_remote_code|allow custom code/i, "SERVER-SETTING", "This model brings its own program code, which is not allowed to run.", "Read that code first. If you trust it, make the files again with --trust-remote-code."],
  [/architectures? .*not supported|unknown model architecture|does not recognize this architecture/i, "SERVER-MODEL", "This engine version does not know the model.", "Try the other engine, or a newer image."],
  [/failed to open GGUF|no such file or directory[^\n]*(models|gguf)|(models|gguf)[^\n]*no such file or directory|does not appear to have a file named|header ?too ?large|not within the file bounds|invalid magic|incomplete metadata|failed to read magic/i, "SERVER-FILES", "The model's files are missing or not complete.", "Run the download again, and compare MODEL_PATH and MODEL_DIR in .env."],
  [/unrecognized arguments|error: invalid argument|error: argument /i, "SERVER-SETTING", "The engine does not accept one of its settings.", "Undo the last change to compose.yaml, or generate the files again."],
  [/address already in use/i, "PORT-USED", "The port is already in use.", "Change the first number under ports in compose.yaml, or stop what uses it."],
  // Last: llama.cpp only warns of this, and goes on to what really stops it.
  [/no CUDA-capable device|no CUDA GPUs are available|no usable GPU found|could not select device driver|nvidia-container-cli/i, "SERVER-GPU", "The server cannot see the GPU.", "Check the GPU number under device_ids in compose.yaml, and the NVIDIA Container Toolkit."],
];

/** The likely cause in a server's log; null when nothing in it is known. */
export function diagnose(log: string): Problem | null {
  const cause = SERVERS.find(([pattern]) => pattern.test(log));
  if (!cause) return null;
  const lines = log.split("\n");
  const at = lines.findIndex((line) => cause[0].test(line));
  return new Problem(cause[1], cause[2], { next: cause[3], details: lines.slice(Math.max(0, at - 1), at + 3).join("\n") });
}
