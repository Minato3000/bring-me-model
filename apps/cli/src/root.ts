import { fileURLToPath } from "node:url";

/** Where data, baselines and the probe are: the repository root, from apps/cli/dist (or src in tests). The extension brings its own. */
export const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
