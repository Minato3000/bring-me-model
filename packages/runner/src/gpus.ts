import { existsSync, realpathSync } from "node:fs";
import type { System } from "./system.js";

export interface GpuState {
  index: number;
  name: string;
  usedMiB: number;
  totalMiB: number;
  /** Less than the rest, because the driver keeps some. */
  freeMiB: number;
  /** Percent of the time it was working; null when it does not say. */
  busyPercent: number | null;
  /** Programs that hold memory on it, as far as the driver tells. */
  programs: { pid: number; name: string; usedMiB: number | null }[];
}

const rows = (csv: string) => csv.trim().split("\n").filter(Boolean).map((line) => line.split(",").map((cell) => cell.trim()));
const orNull = (text: string | undefined) => (text !== undefined && /^\d+$/.test(text) ? Number(text) : null);

export async function gpuStates(system: System): Promise<GpuState[]> {
  const format = "--format=csv,noheader,nounits";
  const [gpus, apps] = await Promise.all([
    system.capture("nvidia-smi", ["--query-gpu=index,name,memory.used,memory.total,utilization.gpu,uuid,memory.free", format]),
    // Not every driver can list programs; the memory figures are enough without them.
    system.capture("nvidia-smi", ["--query-compute-apps=gpu_uuid,pid,used_memory,process_name", format]).catch(() => ""),
  ]);
  const programs = rows(apps);
  return rows(gpus).map(([index, name, used, total, busy, uuid, free]) => ({
    index: Number(index), name: name!, usedMiB: Number(used), totalMiB: Number(total), freeMiB: orNull(free) ?? Number(total) - Number(used), busyPercent: orNull(busy),
    programs: programs.filter(([id]) => id === uuid).map(([, pid, memory, ...rest]) => ({ pid: Number(pid), name: rest.join(","), usedMiB: orNull(memory) })),
  }));
}

/** Memory held on each GPU, by its number. */
export type Held = Record<number, number>;

const real = (path: string) => (existsSync(path) ? realpathSync(path) : path);
export const serviceKey = (folder: string, service: string) => `${real(folder)}|${service}`;

/** What each container holds, by its name and by `serviceKey`. Those whose programs cannot be told apart are left out. */
export async function heldByContainers(system: System): Promise<Map<string, Held>> {
  const held = new Map<string, Held>();
  try {
    const programs = (await gpuStates(system)).flatMap((g) => g.programs.map((p) => ({ ...p, gpu: g.index })));
    if (!programs.length) return held;
    const [groups, containers] = await Promise.all([
      // The kernel names the container a program belongs to.
      system.capture("sh", ["-c", 'for p; do echo "$p $(tr "\\n" " " 2>/dev/null < /proc/$p/cgroup)"; done', "sh", ...new Set(programs.map((p) => String(p.pid)))]),
      system.capture("docker", ["ps", "--no-trunc", "--format", '{{.ID}}|{{.Names}}|{{.Label "com.docker.compose.project.working_dir"}}|{{.Label "com.docker.compose.service"}}']),
    ]);
    const idOf = new Map([...groups.matchAll(/^(\d+) .*?docker[-/]([0-9a-f]{64})/gm)].map((m) => [Number(m[1]), m[2]!]));
    for (const line of containers.trim().split("\n")) {
      const [id, name, folder, service] = line.split("|");
      const own = programs.filter((p) => id && idOf.get(p.pid) === id);
      if (!own.length || own.some((p) => p.usedMiB === null)) continue;
      const sum: Held = {};
      for (const { gpu, usedMiB } of own) sum[gpu] = (sum[gpu] ?? 0) + usedMiB!;
      held.set(name!, sum);
      if (folder && service) held.set(serviceKey(folder, service), sum);
    }
  } catch {
    // Without it the lists still work; only what is held is not known.
  }
  return held;
}
