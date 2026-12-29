// What the command line's code reads from the repository: data, baselines and the probe.
import { cpSync, rmSync } from "node:fs";

rmSync("media/tool", { recursive: true, force: true });
rmSync("media/web", { recursive: true, force: true });
for (const path of ["data", "model-compose-standards", "probe"]) cpSync(`../../${path}`, `media/tool/${path}`, { recursive: true });
cpSync("../../LICENSE", "LICENSE");
