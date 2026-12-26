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
  assert.match(readSrc("features/chat/managed-app-dialog.tsx"), /<EditorLogo editor=\{shown\} className="size-5" \/>/);
});

test("the Hugging Face and Context7 MCP rows show their logos", () => {
  const mcp = readSrc("features/chat/mcp-composer-button.tsx");
  assert.match(mcp, /"unsloth-docs": "sticker\.png",\s*context7: "connector-logos\/context7\.svg",\s*huggingface: "hub\/profile\/logo\/hf\.svg",/);
  assert.match(mcp, /icon: PRESET_LOGOS\[preset\.id\] \?/);
});

test("the in-app Unsloth MCP row says it is this app and opens its tool list", () => {
  const mcp = readSrc("features/chat/mcp-composer-button.tsx");
  assert.match(readSrc("features/chat/mcp-presets.ts"), /label: "Unsloth \(this app\)",/);
  assert.match(mcp, /preset\.id === MCP_PINNED_PRESET && isOwner \?/);
  assert.match(mcp, /openDialog\(\(\) => setStudioToolsOpen\(true\)\)/);
  assert.match(mcp, /<StudioMcpToolsDialog open=\{studioToolsOpen\} onOpenChange=\{setStudioToolsOpen\} \/>/);
});

test("the Unsloth tools dialog still opens with its error when the first load fails", () => {
  const src = readSrc("features/settings/components/studio-mcp-tools-dialog.tsx");
  assert.match(src, /if \(!\(tools \|\| error\)\) \{\s*return null;\s*\}/);
  assert.match(src, /tools=\{tools \?\? \[\]\}/);
});

test("Connected apps lists Unsloth itself, with what it can do", () => {
  const mcp = readSrc("features/chat/mcp-composer-button.tsx");
  assert.match(mcp, /const UNSLOTH_APP_DESCRIPTION = "Ask it to load models, make images, train and export";/);
  assert.match(mcp, /renderPresetRow\(unsloth, \{ key: "apps-unsloth-studio", description: UNSLOTH_APP_DESCRIPTION \}\)/);
  assert.match(mcp, /\.indexOf\("gmail"\);\s*items\.splice\(gmail \+ 1, 0, unslothRow\);/);
});

test("the Connected apps page offers Unsloth in Popular, under Gmail, until it is on", () => {
  const gallery = readSrc("features/connectors/connector-gallery.tsx");
  assert.match(gallery, /tiles\.splice\(tiles\.findIndex\(\(tile\) => tile\.id === "gmail"\) \+ 1, 0, \.\.\.unsloth\)/);
  const page = readSrc("features/connectors/connectors-page.tsx");
  assert.match(page, /onAddUnsloth: unslothServer\?\.is_enabled \? null : \(\) => \{\s*setAddMode\(null\);\s*void addUnsloth\(\);/);
  assert.match(page, /createMcpServer\(\{ displayName: "Unsloth", url: UNSLOTH_STUDIO_TOOLS_MCP_URL, isEnabled: true \}\)/);
});

test("the Unsloth tools gear stays neutral on an enabled row", () => {
  assert.match(readSrc("features/chat/mcp-composer-button.tsx"), /aria-label=\{t\("settings\.mcp\.tools\.title"\)\}\s*data-plain-action=""/);
  assert.match(readSrc("index.css"), /\[data-plain-action\]\[data-plain-action\]\[data-plain-action\] svg \{\s*color: var\(--muted-foreground\) !important;/);
});

test("preset MCP servers show their logos in Connected apps", () => {
  const layout = readSrc("features/connectors/connector-layout.tsx");
  assert.match(layout, /"https:\/\/huggingface\.co\/mcp": "huggingface",\s*"https:\/\/unsloth\.ai\/docs\/~gitbook\/mcp": "unsloth-docs",\s*"https:\/\/mcp\.context7\.com\/mcp": "context7",/);
  assert.match(readSrc("features/connectors/connectors-page.tsx"), /connectorId=\{serverLogoId\(server\.url, entry\?\.id\)\}/);
  assert.match(readSrc("features/connectors/connector-detail.tsx"), /connectorId=\{serverLogoId\(server\.url, entry\?\.id\)\}/);
});

test("Your connected apps lists Unsloth and set-up editors as local apps", () => {
  const page = readSrc("features/connectors/connectors-page.tsx");
  assert.match(page, /apps: unslothServer && named\("Unsloth \(this app\)"\)/);
  assert.match(page, /\.filter\(\(app\) => app\.server_id && named\(app\.display_name\)\)/);
  assert.match(page, /\{tab !== "skills" && rows > 0 && \(/);
  assert.match(readSrc("features/connectors/local-app-row.tsx"), /detail: "Runs on this computer",/);
});

test("adding Unsloth runs once, and built-in toggles send the saved settings", () => {
  const page = readSrc("features/connectors/connectors-page.tsx");
  assert.match(page, /if \(addingUnsloth\.current\) return;\s*addingUnsloth\.current = true;/);
  assert.match(page, /finally \{\s*addingUnsloth\.current = false;/);
  assert.match(page, /const app = \(await listMcpBuiltins\(\)\)\.find\(\(row\) => row\.builtin_id === shown\.builtin_id\) \?\? shown;/);
  assert.match(page, /subscribeToMcpServerMutationSettlements\(\(\) => loadBuiltins\(\)\)/);
});
