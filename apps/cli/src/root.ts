import { join } from "node:path";
import { fileURLToPath } from "node:url";

/** Where data, baselines and the probe are: the repository root, from apps/cli/dist (or src in tests). The extension and the npm package bring their own. */
export const ROOT = fileURLToPath(new URL("../../../", import.meta.url));

/** Where `benchmarks add` keeps results: in the repository, to share them by pull request. */
export const ADDED = join(ROOT, "data/benchmarks/community");
