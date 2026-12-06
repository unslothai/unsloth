// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

const read = (path: string) =>
  readFileSync(fileURLToPath(new URL(path, import.meta.url)), "utf8");

const view = read("../src/components/assistant-ui/sandbox-files-view.tsx");
const card = read("../src/features/chat/artifacts/sandbox-html-card.tsx");

test("a tool's created files show their HTML previews under the chips, and a chip still saves", () => {
  const chips = view.indexOf("<SandboxFileRow key={file.name}");
  const previews = view.indexOf("<SandboxHtmlPreviews sessionId={sessionId} files={files} />");
  assert.ok(chips > 0 && previews > chips, "previews render after the chip row");
  assert.match(view, /onClick=\{save\}/);
  assert.match(view, /open: \(\) => void save\(\),/);
});

test("the card opens the file through the authenticated fetch and the browser panel, never a URL", () => {
  assert.match(card, /createSandboxHtmlOpener\(\{ load: loadSandboxFile, openTab: openFileInBrowser \}\)/);
  // The sandbox route serves HTML as a download; a frame or tab pointed at it, with or without a
  // token, would be the page running in Studio's origin.
  assert.doesNotMatch(card, /sandboxFilePath|download_token|token=|<iframe|window\.open|createObjectURL/);
  const routes = read("../../backend/routes/inference.py");
  const serve = routes.slice(routes.indexOf("media_type = _SANDBOX_MEDIA_TYPES.get(ext)"));
  assert.match(serve.slice(0, 600), /"X-Content-Type-Options": "nosniff"[\s\S]*media_type = "application\/octet-stream"/);
});

test("the card shows whether its tab is on screen, by the key the file opens under", () => {
  assert.match(card, /useShownFileView\(sandboxHtmlOpenKey\(sessionId, file\)\)/);
  assert.match(card, /aria-expanded=\{panelAvailable \? shownView === "preview" : undefined\}/);
  assert.match(card, /aria-label="More ways to open"/);
  const index = read("../src/features/browser/index.ts");
  assert.match(index, /return useShownView\(`file:\$\{key\}`\);/);
  assert.match(index, /export function openFileInBrowser\(input: OpenFileInput, view\?: FileViewMode\): void \{/);
});

test("a page opens on its own only through its one claim", () => {
  const start = card.indexOf("const autoOpenAttemptedRef");
  const effect = card.slice(start, card.indexOf("aria-busy={busy}", start));
  assert.ok(start > 0 && effect.length > 0);
  assert.match(effect, /if \(autoOpen === "never" \|\| autoOpen === "wait" \|\| autoOpenAttemptedRef\.current\) return;/);
  assert.match(effect, /if \(!sandboxHtmlAutoOpens\.claim\(autoOpenClaim\) \|\| autoOpen === "declined"\) return;/);
  // Quiet: a page that opens by itself never raises a toast.
  assert.match(
    effect,
    /\.open\(\{\s*sessionId,\s*file,\s*view: "preview",\s*stillWanted: whileThisChatShows\(\),\s*maxBytes: AUTO_OPEN_MAX_BYTES,\s*\}\)\s*\.then\(\(result\) => settle\(result\.ok \? null : result\.reason, true\)\);/,
  );
  // Claimed per tool call, so a second call in the same reply that rewrites the page shows it.
  assert.match(card, /useAuiState\(\(\{ part \}\) => \(part\.type === "tool-call" \? part\.toolCallId : null\)\)/);
  assert.match(card, /autoOpenClaimKey\(messageId, toolCallId, sessionId, file\.name\)/);
});

test("a read that works clears the card's 'no longer available', and too large stays too large", () => {
  const copy = card.slice(card.indexOf("const copy = "), card.indexOf("// Once per page"));
  assert.match(copy, /setMissing\(!result\.ok && result\.reason === "missing"\)/);
  assert.match(copy, /saveSandboxFile\(sessionId, file\)\.then\(\s*\(\) => \{\s*if \(mountedRef\.current\) setMissing\(false\);/);
  const page = read("../src/features/chat/artifacts/default-browser-page.ts");
  const tooLarge = page.indexOf("response.status === 413");
  assert.ok(tooLarge > 0 && tooLarge < page.indexOf("if (!response.ok)"), "413 is read before the generic failure");
  assert.match(page, /status === 413\) throw new PageOpenError\(/);
});

test("both preview cards take their look from one place", () => {
  const chrome = read("../src/features/chat/artifacts/artifact-card-chrome.tsx");
  const artifact = read("../src/features/chat/artifacts/artifact-card.tsx");
  assert.match(chrome, /"group\/artifact-card relative flex /);
  for (const source of [artifact, card]) {
    assert.match(source, /ARTIFACT_CARD_SURFACE_CLASS/);
    assert.doesNotMatch(source, /group\/artifact-card|color-mix\(/);
  }
});
