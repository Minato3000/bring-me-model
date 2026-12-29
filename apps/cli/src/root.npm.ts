import { fileURLToPath } from "node:url";
import { settingsFolder } from "@bring-me-model/runner";
import { join } from "node:path";

/** In the npm package, which takes this file in place of root.ts: the package's own folder, from dist. */
export const ROOT = fileURLToPath(new URL("../", import.meta.url));

/** An update replaces the package's folder, so added results are kept with the settings. */
export const ADDED = join(settingsFolder(process.env), "benchmarks");
