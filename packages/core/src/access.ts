import type { ModelKind } from "./types.js";

/** What an application needs to use a model server. */
export interface Access {
  host: string;
  port: number;
  /** The name to ask for. */
  model: string;
  kind: ModelKind;
  apiKey: string | null;
}

export const addressOf = ({ host, port }: Pick<Access, "host" | "port">): string => `http://${host.includes(":") ? `[${host}]` : host}:${port}/v1`;

/** The four values as an .env file. */
export const accessText = (access: Access, key = access.apiKey): string =>
  [`BASE_URL=${addressOf(access)}`, `PORT=${access.port}`, `MODEL=${access.model}`, `API_KEY=${key ?? "none"}`].join("\n");

/** A short program that uses the server. It reads the key from the environment, so it holds none. */
export function sampleCode(access: Access): string {
  const model = JSON.stringify(access.model);
  const use = access.kind === "embedding" ? `reply = client.embeddings.create(\n  model=${model}, input="Hello")\nprint(len(reply.data[0].embedding))`
    : access.kind === "speech" ? `with open("speech.wav", "rb") as audio:\n  reply = client.audio.transcriptions.create(\n    model=${model}, file=audio)\nprint(reply.text)`
    : `reply = client.chat.completions.create(\n  model=${model},\n  messages=[{"role": "user", "content": "Hello"}])\nprint(reply.choices[0].message.content)`;
  return `${access.apiKey ? "import os\n" : ""}from openai import OpenAI\n\nclient = OpenAI(\n  base_url="${addressOf(access)}",\n  api_key=${access.apiKey ? 'os.environ["API_KEY"]' : '"none"'})\n\n${use}`;
}
