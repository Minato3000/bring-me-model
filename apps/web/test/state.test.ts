import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

/** A tab: storage that outlives the page, and Hugging Face with one restricted model. */
const kept = new Map<string, string>();
const load = async () => {
  vi.resetModules();
  const [state, { App }] = await Promise.all([import("../src/state.js"), import("../src/App.js")]);
  return { ...state, page: () => renderToStaticMarkup(createElement(App)) };
};
const config = { architectures: ["LlamaForCausalLM"], num_hidden_layers: 32, num_attention_heads: 32, num_key_value_heads: 8, hidden_size: 4096, vocab_size: 128256, max_position_embeddings: 131072 };

beforeEach(() => {
  kept.clear();
  vi.useFakeTimers();
  vi.stubGlobal("sessionStorage", { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => kept.set(k, v) });
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    if (url.includes("filter=")) return Response.json([]);
    if (url.includes("/api/")) return Response.json({ sha: "a".repeat(40), gated: "manual", siblings: [], safetensors: { parameters: { BF16: 8030261248 } } });
    return new Headers(init?.headers).get("Authorization") === "Bearer hf_good" ? Response.json(config) : new Response("", { status: 401 });
  });
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("the page's state", () => {
  it("asks for the key in a popup, says when a key is refused, and opens with a good one", async () => {
    const { actions, getState, page } = await load();
    actions.nameModel("meta/Locked");
    expect(getState().reading.state).toBe("checking");
    await vi.advanceTimersByTimeAsync(700);
    expect(getState().reading).toMatchObject({ state: "locked", busy: false, why: "" });
    expect(page()).toMatch(/<dialog[^]*This model needs your key\./);
    actions.stopAsking();
    expect(page()).not.toContain("<dialog");
    expect(page()).toContain("Enter your key");
    actions.askForKey();

    actions.setToken("hf_bad");
    actions.retry();
    expect(getState().reading).toMatchObject({ state: "locked", busy: true });
    await vi.advanceTimersByTimeAsync(10);
    expect(page()).toMatch(/did not accept your key/);

    actions.setToken(" hf_good ");
    actions.retry();
    await vi.advanceTimersByTimeAsync(10);
    expect(getState().reading.state).toBe("ok");
    expect(page()).not.toContain("<dialog");
  });

  it("survives a refresh, without any key", async () => {
    const first = await load();
    first.actions.nameModel("meta/Locked");
    first.actions.setToken("hf_good");
    first.actions.setOwnKey("my-own-key");
    first.actions.setForm({ requests: "33", keyMode: "own" });
    first.actions.right("files");
    const { plan } = JSON.parse(kept.get("now")!);
    expect([...kept.values()].join() + atob(plan)).not.toMatch(/hf_good|my-own-key|bmm-/);
    const second = await load();
    expect(second.getState()).toMatchObject({ modelId: "meta/Locked", right: "files", form: { requests: "33" }, token: "", ownKey: "" });
    kept.set("now", "junk");
    expect((await load()).getState()).toMatchObject({ modelId: "Qwen/Qwen2.5-7B-Instruct", right: "answer" });
  });

  it("keeps the sizes when a space is added to the same model", async () => {
    const { actions, getState } = await load();
    actions.nameModel("meta/Locked");
    actions.setForm({ input: "2000" });
    actions.nameModel("meta/Locked ");
    expect(getState()).toMatchObject({ modelId: "meta/Locked", form: { input: "2000" } });
  });

  it("swaps the views in place, and Ask goes back to the answer", async () => {
    const { actions, getState, page } = await load();
    actions.nameModel("meta/Locked");
    actions.left("options");
    actions.right("figures");
    expect(page()).toMatch(/Change the details[^]*What the figures mean/);
    actions.answer();
    expect(getState()).toMatchObject({ left: "options", right: "answer" });
    actions.ask("compare");
    expect(getState()).toMatchObject({ question: "compare", left: "ask" });
    expect(page()).toMatch(/of each GPU[^]*Context/);
  });

  it("ignores the answer for a model that is no longer named", async () => {
    const { actions, getState } = await load();
    actions.nameModel("meta/Locked");
    await vi.advanceTimersByTimeAsync(300);
    actions.nameModel("");
    await vi.advanceTimersByTimeAsync(2000);
    expect(getState().reading.state).toBe("none");
  });
});
