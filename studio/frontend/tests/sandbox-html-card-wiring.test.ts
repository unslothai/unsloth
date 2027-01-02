// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";

const read = (path: string) =>
  readFileSync(fileURLToPath(new URL(path, import.meta.url)), "utf8");

const card = read("../src/features/chat/artifacts/sandbox-html-card.tsx");

test("the card opens the file through the authenticated fetch and the browser panel, never a URL", () => {
  assert.match(card, /createSandboxHtmlOpener\(\{ load: loadSandboxFile, openPage: openHtmlInBrowser \}\)/);
  // The sandbox route serves a download; a frame or tab would run the page in Studio's origin.
  assert.doesNotMatch(card, /sandboxFilePath|download_token|token=|<iframe|window\.open|createObjectURL/);
  const routes = read("../../backend/routes/inference.py");
  const serve = routes.slice(routes.indexOf("media_type = _SANDBOX_MEDIA_TYPES.get(ext)"));
  assert.match(serve.slice(0, 600), /"X-Content-Type-Options": "nosniff"[\s\S]*media_type = "application\/octet-stream"/);
});

test("the default browser embeds only what fits its page limit, and a page whose images fail or overflow still opens", () => {
  assert.match(card, /const limit = EXTERNAL_PAGE_MAX_BYTES - 64 \* 1024;/);
  assert.match(card, /const room = Math\.floor\(\(\(limit - new Blob\(\[result\.text\]\)\.size\) \* 3\) \/ 4\);/);
  assert.match(card, /embedSandboxImages\(result\.text, \{ sessionId, file \}, authFetch, \{ maxBytes: room, deadlineMs: 10_000, onLaterVersion: noteLaterVersion \}\)\.catch\(\(\) => result\.text\)/);
  assert.match(card, /<= limit \? html : result\.text;/);
});

test("the Unsloth Browser says when a page shows a later version of an image", () => {
  assert.match(
    read("../src/features/browser/file-view.tsx"),
    /embedSandboxImages\(text, origin, authFetch, \{ signal, onLaterVersion: noteLaterVersion \}\)/,
  );
});

test("every way of opening a sandbox file in the browser records which sandbox file it is", () => {
  const index = read("../src/features/browser/index.ts");
  assert.equal(index.match(/if \(sandbox\) sandboxHtmlOrigins\.set\(/g)?.length, 2);
  assert.match(read("../src/components/assistant-ui/markdown-text.tsx"), /sandbox: \{ sessionId, file \},\s+key: `sandbox:\$\{sessionId\}:\$\{file\}`,/);
  // The opener hoists file.sandbox into a local so its refetch closure stays typed; the pin
  // follows the local, which carries the same target.
  assert.match(read("../src/components/assistant-ui/link-menu-content.tsx"), /const sandbox = file\.sandbox;[\s\S]*?\n\s+sandbox,\n/);
  assert.match(read("../src/components/assistant-ui/link-menu-content.tsx"), /refetch: sandbox \? \(\) => loadSandboxFile\(sandbox\.sessionId, sandbox\.file\) : undefined,/);
  assert.match(read("../src/components/assistant-ui/sandbox-files-view.tsx"), /sandbox: \{ sessionId, file: file\.name \}/);
  // Same hoist for the refetch closure: place is file.sandbox.
  assert.match(read("../src/features/chat/components/chat-files-menu.tsx"), /const place = file\.sandbox;[\s\S]*?sandbox: place && \{ sessionId: place\.sessionId, file: place\.name \}/);
});
