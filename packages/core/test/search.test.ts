import { describe, expect, it } from "vitest";
import { searchModels } from "../src/index.js";

describe("searchModels", () => {
  it("searches every kind by default, and says what each model is", async () => {
    let asked = "";
    const send = (async (url: string) => {
      asked = url;
      const files = (...names: string[]) => names.map((rfilename) => ({ rfilename }));
      const loads = files("config.json", "model.safetensors");
      return Response.json([
        { id: "a/b-GGUF", downloads: 9, siblings: files("b-Q4_K_M.gguf"), pipeline_tag: "text-generation" },
        { id: "a/b", downloads: 5, gated: "manual", tags: ["license:mit"], siblings: loads, pipeline_tag: "text-generation", config: { architectures: ["Qwen3ForCausalLM"] } },
        { id: "a/voice", downloads: 4, siblings: loads, pipeline_tag: "text-to-speech" },
        { id: "a/rerank", downloads: 3, siblings: loads, tags: ["text-classification"] },
        { id: "a/new", downloads: 2, siblings: loads, pipeline_tag: "text-generation", config: { architectures: ["BrandNewForCausalLM"] } },
        { id: "a/faster", downloads: 1.5, siblings: files("config.json", "model.bin"), pipeline_tag: "automatic-speech-recognition" },
        { id: "a/web", downloads: 1, siblings: files("config.json", "onnx/model.onnx"), pipeline_tag: "feature-extraction" },
      ]);
    }) as typeof fetch;
    expect(await searchModels(" qwen ", { fetch: send })).toMatchObject([
      { id: "a/b-GGUF", what: "GGUF", use: "yes" },
      { id: "a/b", downloads: 5, gated: true, licence: "mit", what: "text", use: "yes" }, { what: "makes speech", use: "no" }, { what: "reranker" },
      { what: "text, type not supported", use: "no" }, { what: "other format", use: "no" }, { what: "ONNX" },
    ]);
    expect(asked).toMatch(/search=qwen&sort/);
    await searchModels("qwen", { fetch: send, kind: "text" });
    expect(asked).toMatch(/search=qwen&pipeline_tag=text-generation/);
    await expect(searchModels(" ")).rejects.toThrow(/search for/);
  });
});
