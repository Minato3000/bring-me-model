import { Problem } from "./problem.js";
import type { Gpu, MachineSpecs } from "./types.js";

type Json = Record<string, unknown>;

const isObject = (v: unknown): v is Json => typeof v === "object" && v !== null && !Array.isArray(v);
const isCount = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v) && v >= 0;
const text = (v: unknown): string | null => (typeof v === "string" ? v : null);

function parseGpu(v: unknown): Gpu {
  if (!isObject(v) || !isCount(v.index) || !isCount(v.memoryTotalMiB) || !isCount(v.memoryFreeMiB)) {
    throw new Problem("INPUT", "The report is not complete.", { why: "A GPU in it has no number or no memory size.", next: "Run probe.sh again on the server, and paste everything it prints." });
  }
  return {
    index: v.index,
    name: text(v.name) ?? "unknown GPU",
    memoryTotalMiB: v.memoryTotalMiB,
    memoryFreeMiB: v.memoryFreeMiB,
    driverVersion: text(v.driverVersion),
  };
}

/** Parses the JSON printed by probe.sh. The input is pasted by a user, so it is validated. */
export function parseSpecs(json: string): MachineSpecs {
  let data: unknown;
  try {
    data = JSON.parse(json);
  } catch {
    throw new Problem("INPUT", "That is not a complete machine report.", { why: "It was cut off, or is another text.", next: "Run probe.sh again on the server, and paste everything it prints." });
  }
  if (!isObject(data) || data.schemaVersion !== 1 || !Array.isArray(data.gpus)) {
    throw new Problem("INPUT", "That is not a machine report from probe.sh.", { why: "It lists no GPUs in the way this version expects.", next: "Run probe.sh again on the server, and paste everything it prints." });
  }
  return {
    os: text(data.os) ?? "unknown",
    arch: text(data.arch) ?? "unknown",
    gpus: data.gpus.map(parseGpu),
    diskFreeMiB: isCount(data.diskFreeMiB) ? data.diskFreeMiB : null,
    dockerVersion: text(data.dockerVersion),
    composeVersion: text(data.composeVersion),
    nvidiaContainerToolkit: data.nvidiaContainerToolkit === true,
  };
}
