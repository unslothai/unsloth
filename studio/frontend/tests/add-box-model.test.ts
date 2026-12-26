// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { addsItself, filledHeaders, githubLink, isSearch, listedApp, looksLikeSkill, suggestedConfig, tokenHeader } from "../src/features/connectors/add-box-model.ts";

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

test("a pasted server filled from this computer is not contacted until it is added", () => {
  const plain = { local: false, turned_off: false, use_oauth: false, from_env: false, missing: [], exists: false };
  assert.equal(addsItself(plain), true);
  assert.equal(addsItself({ ...plain, from_env: true }), false);
  assert.equal(addsItself({ ...plain, missing: ["KEY"] }), false);
  for (const reason of ["local", "turned_off", "use_oauth", "exists"]) {
    assert.equal(addsItself({ ...plain, [reason]: true }), false, reason);
  }
  const box = readFileSync(new URL("../src/features/connectors/add-box.tsx", import.meta.url), "utf8");
  assert.match(box, /\|\| !addsItself\(draft\)\) return;\n\s*started\.current = true;\n\s*void add\(\);/);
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
  assert.deepEqual(["google drive", "npx foo", "a.example", "KEY=1 tool", "/bin/tool", "github-mcp-server stdio"].map(isSearch), [true, false, false, false, false, false]);
});

test("a listed app is matched by address or package, never by a lookalike", () => {
  const catalog = [{ id: "github", url: "https://api.githubcopilot.com/mcp/" }, { id: "linear", url: "https://mcp.linear.app/mcp" }];
  const id = (name: string) => listedApp({ url: name, package: name, local: !name.includes("://") }, catalog)?.id;
  assert.deepEqual(
    ["@x/server-github@1.0", "mygithubthing", "https://mcp.linear.app/sse", "https://mcp.linear.app.evil.example/mcp"].map(id),
    ["github", undefined, "linear", undefined],
  );
});
