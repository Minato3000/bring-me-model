import { Problem } from "./problem.js";

export const HUB = "https://huggingface.co";
/** Hugging Face answers in well under a second; much longer means it will not. */
const PATIENCE_MS = 20_000;

export interface HubAccess {
  /** Hugging Face token; needed to read gated or private models. */
  token?: string;
  fetch?: typeof fetch;
}

/** Asks Hugging Face, and says in plain words why there is no answer. `refused` makes the problem for 401, 403 and 404. */
export async function askHub<T>(
  url: string,
  { token, fetch: request = fetch }: HubAccess,
  read: (response: Response) => Promise<T>,
  refused?: (status: number) => Problem,
  headers: Record<string, string> = {},
): Promise<T> {
  let status = 0;
  try {
    const response = await request(url, {
      headers: { ...(token ? { Authorization: `Bearer ${token}` } : {}), ...headers }, signal: AbortSignal.timeout(PATIENCE_MS),
    });
    ({ status } = response);
    if ([401, 403, 404].includes(status) && refused) throw refused(status);
    if (status === 429) {
      throw new Problem("HF-BUSY", "Hugging Face asks you to wait.", {
        why: "It received too many requests from this network.", next: `Try again in a few minutes${token ? "" : ", or add your Hugging Face key, which allows more"}.`, details: `HTTP 429 from ${url}`,
      });
    }
    if (!response.ok) {
      throw new Problem("HF-DOWN", "Hugging Face has a problem right now.", { why: `It answered with error ${status}.`, next: "Try again in a few minutes.", details: `HTTP ${status} from ${url}` });
    }
    return await read(response);
  } catch (error) {
    if (error instanceof Problem) throw error;
    const { name, message } = error instanceof Error || error instanceof DOMException ? error : { name: "Error", message: String(error) };
    const details = `${name}: ${message} (${url})`;
    if (name === "TimeoutError" || name === "AbortError") {
      throw new Problem("HF-SLOW", "Hugging Face did not answer in time.", { why: `Nothing came back within ${PATIENCE_MS / 1000} seconds.`, next: "Check the connection, then try again.", details });
    }
    if (status || name === "SyntaxError") {
      throw new Problem("HF-REPLY", "The answer from Hugging Face could not be read.", { why: "It was cut off, or something on the network replaced it.", next: "Try again.", details });
    }
    throw new Problem("HF-OFFLINE", "Hugging Face cannot be reached.", {
      why: "There is no connection to huggingface.co from here.", next: "Check the internet connection, and that a firewall or proxy allows huggingface.co.", details,
    });
  }
}
