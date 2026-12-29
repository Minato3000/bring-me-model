import { settingsFolder } from "@bring-me-model/runner";
import { join } from "node:path";

/** What the command line reads from the repository; copy.mjs puts it in the extension. */
export const ROOT = join(__dirname, "../media/tool/");

/** Where the command line from npm keeps the results that were added. */
export const ADDED = join(settingsFolder(process.env), "benchmarks");
