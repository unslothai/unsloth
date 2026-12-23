// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { filledHeaders, looksLikeSkill, tokenHeader } from "../src/features/connectors/add-box-model.ts";

registerBundlerResolver();

test("a GitHub page or a SKILL.md is a skill, anything else an app", () => {
  for (const link of ["https://github.com/anthropics/skills", "github.com/a/b/tree/main/skills/pdf"]) {
    assert.equal(looksLikeSkill(link), "link", link);
  }
  assert.equal(looksLikeSkill("---\nname: pdf\ndescription: Reads PDFs\n---\n# Steps"), "file");
  for (const app of [
    "https://mcp.notion.com/mcp",
    "npx -y @modelcontextprotocol/server-github",
    "uvx --from git+https://github.com/a/b server",
    '{"mcpServers": {}}',
    "https://github.com",
  ]) {
    assert.equal(looksLikeSkill(app), null, app);
  }
});

test("typed values fill the blanks a guide left, once", () => {
  const draft = { headers: { Authorization: "Bearer ", "X-Team": "a" }, missing: ["Authorization"] };
  assert.deepEqual(filledHeaders(draft, { Authorization: " sk-1 " }), { Authorization: "Bearer sk-1", "X-Team": "a" });
  assert.deepEqual(filledHeaders(draft, { Authorization: "Bearer sk-1" }).Authorization, "Bearer sk-1");
  assert.deepEqual(filledHeaders({ headers: { KEY: "" }, missing: ["KEY"] }, { KEY: "v" }), { KEY: "v" });
});

test("a bare token is sent as a bearer token, a full header value as it is", () => {
  assert.deepEqual(tokenHeader(" sk-1 "), { Authorization: "Bearer sk-1" });
  assert.deepEqual(tokenHeader("Basic abc"), { Authorization: "Basic abc" });
});

test("each tool shows what it will do: its own choice, then the app's, then whether it changes things", async () => {
  const { isLocalServer, toolChoice } = await import("../src/features/connectors/connector-model.ts");
  const app = (extra: object) => ({ url: "npx -y x", builtin_id: null, headers: {}, disabled_tools: [], ...extra }) as never;
  assert.equal(isLocalServer(app({})), true);
  assert.equal(isLocalServer(app({ url: "https://a.b/mcp" })), false);
  assert.equal(isLocalServer(app({ url: "studio:tools" })), false);
  assert.equal(toolChoice(app({}), { name: "send", changes: true }), "ask");
  assert.equal(toolChoice(app({}), { name: "list", changes: false }), "allow");
  assert.equal(toolChoice(app({ tool_permissions: { "*": "allow" } }), { name: "send", changes: true }), "allow");
  assert.equal(toolChoice(app({ tool_permissions: { "*": "allow", send: "ask" } }), { name: "send" }), "ask");
  assert.equal(toolChoice(app({ disabled_tools: ["send"] }), { name: "send" }), "off");
});
