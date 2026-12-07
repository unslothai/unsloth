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
  // The sandbox route serves HTML as a download; a frame or tab pointed at it, with or without a
  // token, would be the page running in Studio's origin.
  assert.doesNotMatch(card, /sandboxFilePath|download_token|token=|<iframe|window\.open|createObjectURL/);
  const routes = read("../../backend/routes/inference.py");
  const serve = routes.slice(routes.indexOf("media_type = _SANDBOX_MEDIA_TYPES.get(ext)"));
  assert.match(serve.slice(0, 600), /"X-Content-Type-Options": "nosniff"[\s\S]*media_type = "application\/octet-stream"/);
});
