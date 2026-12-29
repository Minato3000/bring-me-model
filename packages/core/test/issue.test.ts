import { describe, expect, it } from "vitest";
import { accessText, issueLink, issueOf, Problem, sampleCode, withoutPrivate, worthTelling, type Access } from "../src/index.js";

const hide = { home: "/home/asha", user: "asha", host: "gpu-box" };

describe("withoutPrivate", () => {
  it("takes out keys, folders, addresses and names, and leaves what is needed", () => {
    const said = withoutPrivate("asha on gpu-box: /home/asha/models/Qwen/config.json, /srv/data/a.yaml, C:\\Users\\asha\\x.txt, asha@example.org, 192.168.4.20, fe80::1, API_KEY=abcdefgh1234, hf_abcdefghijkl", hide);
    expect(said).not.toMatch(/asha|gpu-box|srv|192\.168|fe80|abcdefgh/i);
    expect(said).toMatch(/config\.json.*a\.yaml/);
    for (const kept of ["Qwen/Qwen3-8B fits", "http://127.0.0.1:8000/v1/chat/completions", "driver 570.86.10", "image@sha256:abc", "at 12:34:56, 80% and/or 20", "GET /v1/models and /metrics"]) expect(withoutPrivate(kept, hide)).toBe(kept);
  });
});

describe("issues", () => {
  it("asks for a model that cannot run yet, by its name and type", () => {
    const problem = new Problem("MODEL-UNSUPPORTED", "This model cannot run yet.", { why: "Its type NewForCausalLM is not known." });
    const { title, body } = issueOf("", { app: "Website 1.0.0", problem, model: "new/Model-9B" });
    expect(title).toBe("Model request: new/Model-9B");
    expect(body).toMatch(/Please support this model\.[^]*- Model: new\/Model-9B[^]*NewForCausalLM/);
  });

  it("fits the link, and gives the rest to paste", () => {
    const issue = issueOf("It stops & fails #1", { app: "Command line", facts: [["GPU", "L40S"], ["Driver", null]], log: Array.from({ length: 40 }, (_, i) => `line ${i} ${"x".repeat(300)}`).join("\n") }, hide);
    expect(issue.body).not.toMatch(/Driver|line 9 /);
    const { url, rest } = issueLink(issue, hide);
    expect(url.length).toBeLessThan(7000);
    const query = new URL(url).searchParams;
    expect(query.get("title")).toBe("It stops & fails #1");
    expect(query.get("body")).toMatch(/GPU: L40S[^]*Paste the rest here/);
    expect(rest).toMatch(/line 10 [^]*line 39 /);
    // Also what was typed into the text afterwards.
    expect(decodeURIComponent(issueLink({ title: "x", body: "key hf_abcdefghijkl" }).url)).not.toContain("abcdefghijkl");
  });

  it("does not ask to tell about something mistyped", () => {
    expect(worthTelling({ code: "INPUT" })).toBe(false);
    expect(worthTelling({ code: "UNEXPECTED" })).toBe(true);
  });
});

describe("using a server", () => {
  it("gives its four values, and code that holds no key", () => {
    const access: Access = { host: "10.0.0.5", port: 8000, model: "chat", kind: "text", apiKey: "secret-key-1" };
    expect(accessText(access)).toBe("BASE_URL=http://10.0.0.5:8000/v1\nPORT=8000\nMODEL=chat\nAPI_KEY=secret-key-1");
    expect(sampleCode(access)).toMatch(/base_url="http:\/\/10\.0\.0\.5:8000\/v1"[^]*os\.environ\["API_KEY"\][^]*model="chat"/);
    expect(sampleCode(access)).not.toContain("secret");
    expect(sampleCode({ ...access, apiKey: null, kind: "embedding" })).toMatch(/api_key="none"[^]*embeddings/);
  });
});
