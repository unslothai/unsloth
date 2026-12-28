// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

const API = readSrc("features/chat/api/skills-api.ts");
const DIALOG = readSrc("features/chat/components/chat-skills-dialog.tsx");
const EXPORT = /export async function exportSkill\([^]*?\n\}\n/.exec(API)?.[0] ?? "";

test("export reads a blob and surfaces the backend's error", () => {
  assert.match(EXPORT, /`\/api\/skills\/\$\{encodeURIComponent\(name\)\}\/export`/);
  assert.match(EXPORT, /if \(!response\.ok\) await parseResponse<unknown>\(response\);/);
  assert.match(EXPORT, /return response\.blob\(\);/);
  assert.match(DIALOG, /await downloadFile\(blob, `\$\{name\}\.zip`, "application\/zip"\);/);
  assert.match(DIALOG, /if \(!isDownloadCancelled\(cause\)\)/);
  assert.match(DIALOG, /onExport=\{readable \? \(\) => void exportSelected\(\) : undefined\}/);
});
