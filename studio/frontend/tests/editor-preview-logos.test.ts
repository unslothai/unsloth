// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("every editor in the preview picker has a logo", () => {
  const panel = readSrc("features/chat/editor-preview/editor-preview-panel.tsx");
  const logos = readSrc("features/chat/editor-preview/editor-logo.tsx");
  const block = panel.match(/const editors = \{([^}]*)\}/);
  assert.ok(block);
  const ids = [...block[1].matchAll(/^\s*(\w+):/gm)].map((m) => m[1]);
  assert.deepEqual(ids, ["blender", "godot", "unity", "unreal", "roblox"]);
  for (const id of ids) {
    assert.match(logos, new RegExp(`\\n  ${id}: \\{\\n    d: "[Mm]`), id);
  }
  assert.match(panel, /<SelectItem key=\{id\} value=\{id\}>\s*<EditorLogo editor=\{id\} \/>/);
});

test("the MCP menu rows and setup dialogs show the same editor logos", () => {
  const mcp = readSrc("features/chat/mcp-composer-button.tsx");
  const logos = readSrc("features/chat/editor-preview/editor-logo.tsx");
  const ids = readSrc("features/chat/api/mcp-servers-api.ts").match(/export type EditorMcpId = ([^;]+);/);
  assert.ok(ids);
  for (const id of [...ids[1].matchAll(/"(\w+)"/g)].map((m) => m[1])) {
    assert.match(logos, new RegExp(`\\n  ${id}: \\{`), id);
  }
  assert.match(mcp, /<EditorLogo editor="blender" \/>\s*<span className="truncate">Blender<\/span>/);
  assert.match(mcp, /<EditorLogo editor=\{id\} \/>\s*<span className="truncate">\{EDITOR_MCP\[id\]\.name\}<\/span>/);
  assert.match(mcp, /<EditorLogo editor=\{editorShown\} className="size-5" \/>/);
});
