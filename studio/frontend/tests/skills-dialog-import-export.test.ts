// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

const API = readSrc("features/chat/api/skills-api.ts");
const DIALOG = readSrc("features/chat/components/chat-skills-dialog.tsx");

const ADD_BOX = readSrc("features/connectors/add-box.tsx");
const FILE = /async function postSkillFile<T>\([^]*?\n\}\n/.exec(API)?.[0] ?? "";
const LINK = /async function postSkillImport<T>\([^]*?\n\}\n/.exec(API)?.[0] ?? "";
const IMPORT = /export async function importSkills\([^]*?\n\}\n/.exec(API)?.[0] ?? "";
const EXPORT = /export async function exportSkill\([^]*?\n\}\n/.exec(API)?.[0] ?? "";

test("import posts a file as multipart, a link as JSON, and re-reads the folders", () => {
  assert.match(FILE, /form\.append\("file", file\);/);
  assert.match(FILE, /authFetch\("\/api\/skills\/import", \{\n\s*method: "POST",\n\s*body: form,/);
  // A hand-set Content-Type would drop the multipart boundary.
  assert.doesNotMatch(FILE, /headers:/);
  assert.match(LINK, /authFetch\("\/api\/skills\/import\/link"/);
  assert.match(IMPORT, /await skillsMutated\(\);/);
});

test("export reads a blob and surfaces the backend's error", () => {
  assert.match(EXPORT, /`\/api\/skills\/\$\{encodeURIComponent\(name\)\}\/export`/);
  assert.match(EXPORT, /if \(!response\.ok\) await parseResponse<unknown>\(response\);/);
  assert.match(EXPORT, /return response\.blob\(\);/);
  assert.match(DIALOG, /await downloadFile\(blob, `\$\{name\}\.zip`, "application\/zip"\);/);
  assert.match(DIALOG, /if \(!isDownloadCancelled\(cause\)\)/);
});

test("skills are shown before they are added, and a long list starts unticked", () => {
  assert.match(ADD_BOX, /skills: await previewSkills\(source\)/);
  assert.match(ADD_BOX, /usable\.length <= 3 \? usable\.map\(\(skill\) => skill\.name\) : \[\]/);
  assert.match(ADD_BOX, /importSkills\(source, \[\.\.\.picked\], replaces\)/);
  assert.match(ADD_BOX, /\$\{failure\.name\}: \$\{failure\.error\}/);
});

test("export is offered on every readable skill, not only editable ones", () => {
  assert.match(DIALOG, /\{readable \? \(\n\s*<Button[^]*?onClick=\{\(\) => void exportSelected\(\)\}/);
});
