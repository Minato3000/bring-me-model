import { describe, expect, it } from "vitest";
import { maxActiveUsers, offeredLoad, promptTokens, waitProbability } from "../src/index.js";

describe("users", () => {
  it("answers at once for a million slots", () => {
    const start = performance.now();
    const users = maxActiveUsers(1_000_000, 1, 60);
    expect(performance.now() - start).toBeLessThan(500);
    expect(users).toBeGreaterThan(990_000);
    expect(users).toBeLessThan(1_000_000);
  });

  it("applies Little's law", () => {
    expect(offeredLoad(50, 1, 25)).toBeCloseTo(20.83, 2);
  });

  it("matches the simulated design example", () => {
    // 32 slots, 25 s per request, 1 request a minute per user.
    expect(waitProbability(20, 32)).toBeCloseTo(0.009, 3);
    expect(maxActiveUsers(32, 1, 25)).toBe(48);
    expect(maxActiveUsers(0, 1, 25)).toBe(0);
    expect(waitProbability(40, 32)).toBe(1);
  });
});

describe("promptTokens", () => {
  it("sums each application's parts", () => {
    expect(promptTokens({ kind: "chat", system: 200, question: 100, reply: 400, turn: 3 })).toBe(1300);
    expect(promptTokens({ kind: "rag", system: 500, chunks: 5, chunkSize: 400, history: 0, question: 100 })).toBe(2600);
    expect(promptTokens({ kind: "agent", system: 500, tools: 1000, task: 100, call: 200, result: 800, step: 4 })).toBe(4600);
    expect(() => promptTokens({ kind: "chat", system: -1, question: 1, reply: 1, turn: 1 })).toThrow(/system/);
  });
});
