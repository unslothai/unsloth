// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

const PAGE = readSrc("features/connectors/connectors-page.tsx");
const DETAIL = readSrc("features/connectors/connector-detail.tsx");
const CONNECT = readSrc("features/connectors/connector-connect.tsx");
const COMPOSER = readSrc("features/chat/mcp-composer-button.tsx");

function between(source: string, start: string, end: string): string {
  const from = source.indexOf(start);
  const to = source.indexOf(end, from + start.length);
  assert.notEqual(from, -1, `missing ${start}`);
  assert.notEqual(to, -1, `missing ${end}`);
  return source.slice(from, to);
}

function sourceFiles(directory: string): string[] {
  return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) return sourceFiles(path);
    return /\.tsx?$/.test(entry.name) ? [path] : [];
  });
}

test("a background sign-in never navigates or shows its error in another view", () => {
  const finished = between(PAGE, "const onSignInFinished", "const signIn = useConnectorSignIn");
  assert.match(finished, /sameConnectorView\(origin, viewRef\.current\)/);
  assert.match(finished, /if \(mounted\.current && stillThere\(\)\) \{\s*setConnectError\(null\);\s*if \(viewRef\.current\.kind !== "google"\) setView/);
  assert.match(finished, /if \(mounted\.current && stillThere\(\)\) setConnectError\(result\.error\)/);
  assert.doesNotMatch(PAGE, /signIn\.start\(/, "every sign-in records the view it started from");
});

test("the composer deep link lands on Sign in instead of opening a popup outside a click", () => {
  const deepLink = between(PAGE, "const deepLink = useConnectorsDeepLink", "}, [deepLink");
  assert.match(deepLink, /if \(isTauri\) beginSignIn\(server\.id, \{ kind: "detail", serverId: server\.id \}\);\s*else setSignInPrompt\(server\.id\);/);
  assert.match(DETAIL, /autoFocus=\{signInPrompted\}/);
});

test("a 409 tool list refreshes the server once and never shows the raw backend text", () => {
  const loadTools = between(PAGE, "const loadTools = useCallback", "const check = useCallback");
  assert.match(loadTools, /if \(mcpErrorStatus\(error\) === 409\) \{\s*const result = await refreshMcpServerTools\(serverId\)/);
  assert.match(loadTools, /if \(result\?\.ok\) list = await listMcpServerTools\(serverId\)/);
  assert.match(loadTools, /setFlag\(setToolsFailed, serverId, list === null\)/);
  assert.doesNotMatch(loadTools, /errorText/);
  assert.match(DETAIL, /t\("settings\.connectors\.toolsFailed"\)[\s\S]*?onClick=\{onCheck\}/);
  assert.doesNotMatch(DETAIL, /toolsError/);
});

test("an enabled signed-out server still toggles off from the composer", () => {
  assert.match(COMPOSER, /if \(signIn && opts\.existing && !opts\.enabled\) \{\s*openConnectors\(opts\.existing\.id, true\);/);
});

test("the composer reloads sign-in state when Settings closes", () => {
  assert.match(COMPOSER, /const settingsOpen = useSettingsDialogStore\(\(s\) => s\.open\);/);
  assert.match(COMPOSER, /if \(dialogOpen \|\| settingsOpen\) return;[\s\S]*?\}, \[refresh, dialogOpen, settingsOpen\]\);/);
});

test("secret fields say what they reveal and the URL error is tied to its input", () => {
  assert.match(CONNECT, /aria-label=\{shown \? hideLabel : showLabel\}/);
  assert.doesNotMatch(CONNECT, /aria-label=\{t\("settings\.connectors\.token"\)\}/);
  assert.match(CONNECT, /showLabel=\{t\("settings\.connectors\.showSecret"\)\}/);
  assert.match(CONNECT, /aria-describedby=\{urlInvalid \? "connector-url-error" : undefined\}/);
  assert.match(CONNECT, /<p id="connector-url-error"/);
});

test("the connector back arrow mirrors in right-to-left languages", () => {
  assert.match(readSrc("features/connectors/connector-layout.tsx"), /<ArrowLeftIcon className="size-4 rtl:rotate-180" \/>/);
});

test("connector screens use their own strings, not other features' keys or English literals", () => {
  const files = sourceFiles(fileURLToPath(new URL("../src/features/connectors/", import.meta.url)));
  for (const file of files) {
    const source = readFileSync(file, "utf8");
    assert.doesNotMatch(source, /settings\.profile\.removePhoto|studio\.preview\.saved|decisions\.modelLoading/, file);
    assert.doesNotMatch(source, /AI-powered agent|Google Auth Platform|description="Authorization"/, file);
  }
});

test("nothing calls URL.canParse, which throws on WebKit before 17", () => {
  for (const file of sourceFiles(fileURLToPath(new URL("../src/", import.meta.url)))) {
    assert.doesNotMatch(readFileSync(file, "utf8"), /URL\.canParse/, file);
  }
});
