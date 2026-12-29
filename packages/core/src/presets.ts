import type { GpuTable } from "./plan.js";
import type { MachineSpecs } from "./types.js";

export const PRESET_COUNTS = [1, 2, 4, 8];

/** The GPU list with one more card, described by its data sheet, for hardware that is not listed. */
export function withCustomGpu(table: GpuTable, gpu: { name?: string; memoryGB: number; bandwidthGBs: number }): GpuTable {
  const name = gpu.name?.trim() || "Custom GPU";
  if (!(gpu.memoryGB > 0) || !(gpu.bandwidthGBs > 0)) {
    throw new Error("A custom GPU needs its memory in GB and its memory bandwidth in GB/s.");
  }
  if (table.gpus.some((g) => is(g, name))) throw new Error(`"${name}" is already in the GPU list.`);
  return {
    ...table,
    gpus: [...table.gpus, { name, memoryGB: gpu.memoryGB, bandwidthGBs: gpu.bandwidthGBs, source: "entered by hand" }],
  };
}

const plain = (name: string) => name.toLowerCase().replace(/^nvidia\s+/, "").trim();
const is = (gpu: GpuTable["gpus"][number], name: string) => [gpu.name, ...(gpu.aka ?? [])].some((n) => plain(n) === plain(name));

/**
 * A stand-in for a probe report: `count` empty GPUs of one model. Nothing is probed. Memory is the
 * idle reading of a real card where there is one, else the data sheet's GB taken as 10^9 bytes each.
 */
export function presetSpecs(table: GpuTable, name: string, count = 1): MachineSpecs {
  const gpu = table.gpus.find((g) => is(g, name));
  if (!gpu) {
    throw new Error(`The GPU "${name}" is not in the list. Choose one of: ${table.gpus.map((g) => g.name).join(", ")}.`);
  }
  if (!PRESET_COUNTS.includes(count)) throw new Error(`${count} GPUs cannot be chosen. Choose ${PRESET_COUNTS.join(", ")}.`);
  const floor = Math.floor((gpu.memoryGB * 1e9) / 1024 ** 2);
  return {
    os: "Linux",
    arch: "unknown",
    gpus: Array.from({ length: count }, (_, index) => ({
      index,
      name: gpu.name,
      memoryTotalMiB: gpu.idle?.totalMiB ?? floor,
      memoryFreeMiB: gpu.idle?.freeMiB ?? floor,
      driverVersion: null,
    })),
    diskFreeMiB: null,
    dockerVersion: null,
    composeVersion: null,
    nvidiaContainerToolkit: false,
    preset: true,
  };
}
