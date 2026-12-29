import { problemOf } from "@bring-me-model/core";
import { freeBytes } from "./launch.js";
import type { Store } from "./store.js";
import type { System } from "./system.js";

export interface Check {
  name: string;
  ok: boolean;
  text: string;
  /** What to do about it; empty when nothing is wrong. */
  next: string;
}

const LEAST_FREE_GB = 50;

/** Whether this machine can download and run models. Changes nothing. */
export async function checkMachine(store: Store, system: System): Promise<Check[]> {
  const check = async (name: string, look: () => Promise<Omit<Check, "name">>): Promise<Check> => {
    try {
      return { name, ...(await look()) };
    } catch (error) {
      const { title, next } = problemOf(error);
      return { name, ok: false, text: title, next };
    }
  };
  const good = (text: string) => ({ ok: true, text, next: "" });
  return Promise.all([
    check("GPU driver", async () => {
      const lines = (await system.capture("nvidia-smi", ["--query-gpu=name,driver_version", "--format=csv,noheader"])).trim().split("\n").filter(Boolean);
      if (!lines.length) return { ok: false, text: "No NVIDIA GPU was found.", next: "Models can be planned here, but not run." };
      return good(`${lines.length} GPU(s), driver ${lines[0]!.split(",")[1]?.trim()}`);
    }),
    check("Docker", async () => good(`version ${(await system.capture("docker", ["version", "--format", "{{.Server.Version}}"])).trim()}`)),
    check("Docker Compose", async () => {
      const version = (await system.capture("docker", ["compose", "version", "--short"])).trim();
      return parseInt(version.replace(/^v/, ""), 10) >= 2 ? good(`version ${version}`) : { ok: false, text: `Version ${version} is too old.`, next: "Install version 2 or newer: docs.docker.com/compose/install" };
    }),
    check("GPU in Docker", async () =>
      (await system.capture("docker", ["info", "--format", "{{json .Runtimes}}"])).includes('"nvidia"')
        ? good("the NVIDIA runtime is set up")
        : { ok: false, text: "Docker has no NVIDIA runtime.", next: "Install the NVIDIA Container Toolkit, then run: sudo nvidia-ctk runtime configure --runtime=docker" }),
    check("Download tool", async () => good(`hf ${/[\d.]+/.exec(await system.capture("hf", ["version"]))?.[0] ?? ""}`)),
    check("Disk for models", async () => {
      const gb = Math.floor(freeBytes(store.models) / 2 ** 30);
      return gb >= LEAST_FREE_GB ? good(`${gb} GiB free in ${store.models}`) : { ok: false, text: `Only ${gb} GiB free in ${store.models}.`, next: "Choose a folder on another disk with: bring-me-model config models /path" };
    }),
    check("Disk for Docker", async () => {
      const root = (await system.capture("docker", ["info", "--format", "{{.DockerRootDir}}"])).trim();
      const gb = Math.floor(freeBytes(root) / 2 ** 30);
      return gb >= LEAST_FREE_GB ? good(`${gb} GiB free in ${root}`) : { ok: false, text: `Only ${gb} GiB free in ${root}.`, next: "A new engine image may not fit. Images that are already here still work." };
    }),
  ]);
}
