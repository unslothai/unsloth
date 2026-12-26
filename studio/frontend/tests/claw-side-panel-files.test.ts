// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { test } from "node:test";
import { readSrc } from "./helpers/kit.ts";

test("the agent's files open in the side panel, never from the HTTP cache", () => {
  const files = readSrc("features/claw/file-download.ts");
  assert.match(files, /authFetch\(url, \{ cache: "no-store" \}\)/);
  assert.match(files, /if \(!filesOpenInPanel\(\)\) \{\s*if \(!\(await downloadClawFile/);
  assert.match(files, /openFileInBrowser\(\{ blob, name, contentType: type, key: `claw:\$\{url\}` \}\)/);
});
