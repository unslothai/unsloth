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
  assert.match(DETAIL, /className=\{signInPrompted \? "ring-2/);
});

test("a 409 tool list refreshes the server once and never shows the raw backend text", () => {
  const loadTools = between(PAGE, "const loadTools = useCallback", "const check = useCallback");
  assert.match(loadTools, /if \(mcpErrorStatus\(error\) !== 409\) throw error;\s*const result = await refreshMcpServerTools\(serverId\);\s*if \(!result\.ok\) throw error;\s*list = await listMcpServerTools\(serverId, \{ permissions: true \}\);/);
  assert.match(loadTools, /catch \{\s*if \(!mounted\.current \|\| !currentRequest\(\)\) return;\s*setTools\(\(current\) => \(\{ \.\.\.current, \[serverId\]: null \}\)\);/);
  assert.doesNotMatch(loadTools, /errorText/);
  assert.match(PAGE, /tools=\{tools\[server\.id\]\}/);
  assert.match(DETAIL, /tools === null \? t\("settings\.connectors\.toolsFailed"\) : t\("settings\.connectors\.check"\)/);
  assert.doesNotMatch(DETAIL, /toolsError/);
});

test("an enabled signed-out server still toggles off from the composer", () => {
  assert.match(COMPOSER, /if \(signIn && opts\.existing && !opts\.enabled\) \{\s*openConnectors\(opts\.existing\.id, true\);/);
});

test("the composer reloads sign-in state when Settings closes", () => {
  assert.match(COMPOSER, /const settingsOpen = useSettingsDialogStore\(\(s\) => s\.open\);/);
  assert.match(COMPOSER, /if \(!watch \|\| dialogOpen \|\| settingsOpen\) return;[\s\S]*?\}, \[refresh, dialogOpen, settingsOpen, watch\]\);/);
});

test("client secret fields say they reveal the client secret, not a token", () => {
  assert.match(CONNECT, /const label = token\s*\? shown \? t\("settings\.general\.hideToken"\) : t\("settings\.general\.showToken"\)\s*: shown \? t\("settings\.connectors\.hideSecret"\) : t\("settings\.connectors\.showSecret"\);/);
  assert.match(CONNECT, /aria-label=\{label\}/);
  const secretFields = [CONNECT, readSrc("features/connectors/google-workspace.tsx")]
    .flatMap((source) => source.match(/<SecretInput[\s\S]*?\/>/g) ?? []);
  assert.equal(secretFields.length, 3);
  for (const field of secretFields) {
    assert.equal(/^\s*token$/m.test(field), /id="connector-token"/.test(field), field);
  }
});

test("the Google setup steps are translated", () => {
  const source = readSrc("features/connectors/google-workspace.tsx");
  assert.doesNotMatch(source, /AI-powered agent|Google Auth Platform/);
  assert.match(source, /t\("settings\.connectors\.desktopClient"\)/);
  assert.match(source, /t\("settings\.connectors\.testUser"\)/);
});

test("nothing calls URL.canParse, which throws on WebKit before 17", () => {
  for (const file of sourceFiles(fileURLToPath(new URL("../src/", import.meta.url)))) {
    assert.doesNotMatch(readFileSync(file, "utf8"), /URL\.canParse/, file);
  }
});

test("a connector opened mid sign-in shows and controls that sign-in instead of starting another", () => {
  const detail = between(PAGE, 'if (view.kind === "detail")', "{deleteDialog}");
  assert.match(detail, /const signInKey = signInKeyFor\(signIn\.states, server\.id\)/);
  assert.match(detail, /signIn=\{signIn\.states\[signInKey\]\}/);
  assert.match(detail, /onReopen=\{\(\) => signIn\.reopen\(signInKey\)\}/);
  assert.match(detail, /onCancelSignIn=\{\(\) => void signIn\.cancel\(signInKey\)\}/);
});
