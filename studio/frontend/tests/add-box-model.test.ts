// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { filledHeaders, githubLink, isSearch, listedApp, looksLikeSkill, suggestedConfig, tokenHeader } from "../src/features/connectors/add-box-model.ts";

registerBundlerResolver();

test("a GitHub page or a SKILL.md is a skill, anything else an app", () => {
  const kinds = {
    "https://github.com/anthropics/skills": "link",
    "github.com/a/b/tree/main/skills/pdf": "link",
    "---\nname: pdf\ndescription: Reads PDFs\n---\n# Steps": "file",
    "https://mcp.notion.com/mcp": null,
    "uvx --from git+https://github.com/a/b server": null,
    "https://github.com": null,
  };
  for (const [text, kind] of Object.entries(kinds)) assert.equal(looksLikeSkill(text), kind, text);
});

test("typed values fill the blanks a guide left, with one Bearer prefix", () => {
  const draft = { headers: { Authorization: "Bearer ", "X-Team": "a" }, missing: ["Authorization"] };
  for (const typed of [" sk-1 ", "Bearer sk-1"]) {
    assert.deepEqual(filledHeaders(draft, { Authorization: typed }), { Authorization: "Bearer sk-1", "X-Team": "a" });
  }
  assert.deepEqual(tokenHeader(" sk-1 "), { Authorization: "Bearer sk-1" });
  assert.deepEqual(tokenHeader("Basic abc"), { Authorization: "Basic abc" });
});

test("a tool follows its own choice, then the app's, then whether it changes things", async () => {
  const { isLocalServer, toolChoice } = await import("../src/features/connectors/connector-model.ts");
  const app = (extra: object) => ({ url: "npx -y x", builtin_id: null, headers: {}, disabled_tools: [], ...extra }) as never;
  const send = (extra: object, changes = true) => toolChoice(app(extra), { name: "send", changes });
  assert.deepEqual(["npx -y x", "https://a.b/mcp", "studio:tools"].map((url) => isLocalServer(app({ url }))), [true, false, false]);
  assert.equal(send({}), "ask");
  assert.equal(send({}, false), "allow");
  assert.equal(send({ tool_permissions: { "*": "allow" } }), "allow");
  assert.equal(send({ tool_permissions: { "*": "allow", send: "ask" } }), "ask");
  assert.equal(send({ disabled_tools: ["send"] }), "off");
});

test("owner/repo is enough to import skills from GitHub", () => {
  assert.equal(githubLink("anthropics/skills"), "https://github.com/anthropics/skills");
  assert.equal(githubLink("https://github.com/a/b"), "https://github.com/a/b");
});

test("a suggested config shows what it sets, not only its command", () => {
  assert.equal(suggestedConfig({ url: "npx x", headers: { NODE_OPTIONS: "--require y" } }), "npx x\nNODE_OPTIONS=--require y");
  assert.equal(suggestedConfig({ url: "https://a.example", headers: {} }), "https://a.example");
});

test("a pasted config that signs in keeps its headers and stays off when it says off", () => {
  const read = (name: string) => readFileSync(new URL(`../src/features/connectors/${name}`, import.meta.url), "utf8");
  assert.match(read("add-box.tsx"), /onSignIn\(\{ \.\.\.draft,.*headers: filledHeaders\(draft, values\)/);
  const page = read("connectors-page.tsx");
  assert.match(read("add-box.tsx"), /isEnabled: !draft\.turned_off/);
  assert.match(page, /isEnabled: values\.isEnabled,/);
  assert.match(page, /const extras = \{\n\s*headers: draft\.headers,/);
  assert.match(page, /: values\.headers;\n/);
});

test("words search the list, anything runnable or pasted is read instead", () => {
  for (const words of ["git", "google drive", "figma"]) assert.equal(isSearch(words), true, words);
  for (const pasted of ["npx foo", "https://a.example/mcp", "a.example", '{"mcpServers"', "API_KEY=1 tool", "docker run x", "/bin/tool", "server --flag"]) {
    assert.equal(isSearch(pasted), false, pasted);
  }
});

test("a pasted server that a listed app covers is matched by address or package, not by a lookalike host", () => {
  const catalog = [{ id: "github", url: "https://api.githubcopilot.com/mcp/" }, { id: "linear", url: "https://mcp.linear.app/mcp" }];
  const id = (draft: object) => listedApp({ url: "", local: true, ...draft }, catalog)?.id;
  assert.equal(id({ package: "@modelcontextprotocol/server-github@1.0" }), "github");
  assert.equal(id({ package: "mygithubthing" }), undefined);
  assert.equal(id({ url: "https://mcp.linear.app/sse", local: false }), "linear");
  assert.equal(id({ url: "https://mcp.linear.app.evil.example/mcp", local: false }), undefined);
});

test("a folder is passed to a picked server as one argument", async () => {
  const { SERVER_PICKS, needsFolder, pickConfig } = await import("../src/features/connectors/server-picks.ts");
  const files = SERVER_PICKS.find((pick) => pick.id === "files")!;
  assert.equal(needsFolder(files), true);
  assert.equal(JSON.parse(pickConfig(files, " /My docs ")).mcpServers.Files.args.at(-1), "/My docs");
});
