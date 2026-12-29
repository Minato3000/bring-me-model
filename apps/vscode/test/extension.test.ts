import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { describe, expect, it } from "vitest";
import { webviewHtml } from "../src/page.js";

const manifest = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
const built = (name: string) => readFileSync(new URL(`../media/panel/${name}`, import.meta.url), "utf8");

describe("page", () => {
  it("loads only its own files, and nothing from the internet", () => {
    const html = webviewHtml(built("panel.html"), "vw:/m", "vw:");
    expect(html).toMatch(/src="vw:\/m\/assets\/panel-[^"]+\.js"/);
    expect(html).not.toContain("crossorigin");
    expect(html).toContain("default-src 'none'");
    expect(html).not.toMatch(/https?:|connect-src|\son\w+=/);
    const css = built(/assets\/[^"]+\.css/.exec(html)![0]);
    expect(css).not.toMatch(/url\((?!\.\/)/);
  });
});

describe("built extension", () => {
  it("loads and registers the commands and the panel it declares", () => {
    const require = createRequire(import.meta.url);
    const Module = require("node:module");
    const registered: string[] = [];
    const views: string[] = [];
    const vscode = {
      window: { createOutputChannel: () => ({}), registerWebviewViewProvider: (id: string) => views.push(id) },
      commands: { registerCommand: (id: string) => registered.push(id) },
    };
    const load = Module._load;
    Module._load = (name: string, ...rest: unknown[]) => (name === "vscode" ? vscode : load(name, ...rest));
    try {
      require("../dist/extension.js").activate({ subscriptions: [] });
    } finally {
      Module._load = load;
    }
    expect(views).toEqual(manifest.contributes.views.bringMeModel.map((v: { id: string }) => v.id));
    expect(registered).toEqual(manifest.contributes.commands.map((c: { command: string }) => c.command));
    expect(manifest).toMatchObject({ publisher: "Minato3000", version: "1.0.0" });
  });
});
