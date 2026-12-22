// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Grants are single-use and Desktop authFetch replays after network errors; behaviour is driven
// end to end by tests/studio/playwright_project_folders.py, these pin the shape.

import assert from "node:assert/strict";
import test from "node:test";
import { readSrcAsync } from "./helpers/kit.ts";

const DIALOG = await readSrcAsync(
  "features/chat/components/new-project-dialog.tsx",
);
const BODY = DIALOG.slice(DIALOG.indexOf("async function commitCreate()"));
const TRY = BODY.slice(0, BODY.indexOf("} catch (err) {"));
const CATCH = BODY.slice(BODY.indexOf("} catch (err) {"));

test("a retried create reuses the draft's project id", () => {
  assert.match(DIALOG, /const projectId = useRef\(crypto\.randomUUID\(\)\);/);
  assert.match(
    TRY,
    /createChatProject\(trimmed, token \?\? undefined, projectId\.current, \{\s*memoryMode,\s*\}\)/,
  );
  assert.match(DIALOG, /projectId\.current = crypto\.randomUUID\(\);/);
});

test("every submit reconciles the saved folder with the current choice", () => {
  const create = TRY.indexOf("await createChatProject(");
  const put = TRY.indexOf("await setChatProjectWorkingFolder(project.id, token)");
  const clear = TRY.indexOf("await setChatProjectWorkingFolder(project.id, null)");
  const links = TRY.indexOf("await linkStagedFolders(project.id, folders)");
  assert.ok(create > 0 && create < put && put < clear && clear < links);
  // Outside the `if (!project)` create branch, so a reused project is reconciled too.
  assert.match(TRY, /\}\n\s*\/\/[^\n]*\n\s*if \(token && appliedLease\.current !== token\) \{/);
  assert.match(TRY, /\} else if \(!token && project\.workingFolder\) \{/);
  assert.match(TRY, /if \(token && project\.workingFolder\) appliedLease\.current = token;/);
});

test("every submit reconciles the saved memory mode with the current choice", () => {
  const clear = TRY.indexOf("await setChatProjectWorkingFolder(project.id, null)");
  const mode = TRY.indexOf("await updateStoredChatProject(project.id, { memoryMode })");
  const links = TRY.indexOf("await linkStagedFolders(project.id, folders)");
  assert.ok(clear > 0 && clear < mode && mode < links);
  // After the folder reconcile, outside the create branch: create sets the mode on insert only.
  assert.match(
    TRY,
    /\}\n\s*\/\/[^\n]*\n\s*if \(\(project\.memoryMode \?\? "default"\) !== memoryMode\) \{\n\s*project = await updateStoredChatProject\(project\.id, \{ memoryMode \}\);\n\s*setCreatedProject\(project\);/,
  );
});

test("a failure re-reads the project and trusts its folder only when one grant was ever sent", () => {
  const read = CATCH.indexOf("await getChatProject(projectId.current)");
  const reselect = CATCH.indexOf("setNeedsReselect(true)");
  assert.ok(read > 0 && read < reselect);
  assert.ok(CATCH.indexOf("notifyChatProjectsUpdated()") < reselect, "an adopted project is published");
  assert.match(CATCH, /saved\.workingFolder && sentLeases\.current\.size === 1/);
  assert.match(CATCH, /if \(appliedLease\.current !== token\) setNeedsReselect\(true\);/);
  assert.match(DIALOG, /sentLeases\.current = new Set\(\);\n\s*appliedLease\.current = null;/);
});

test("a failed folder save re-enables the picker", () => {
  assert.match(
    DIALOG,
    /disabled=\{busy \|\| \(!!createdProject && !needsReselect\)\}\n\s*needsReselect=\{needsReselect\}/,
  );
});

test("a rejected browser-picked folder unlocks the picker for another choice", () => {
  const step = TRY.slice(TRY.indexOf("if (serverFolder) {"));
  const put = step.indexOf("await setChatProjectWorkingFolderPath(");
  const reselect = step.indexOf("setNeedsReselect(true)");
  assert.ok(put > 0 && put < reselect && reselect < step.indexOf("throw pathError;"));
});

test("a browser folder drop holds Create until its files are staged", async () => {
  const zone = await readSrcAsync("features/rag/components/project-source-dropzone.tsx");
  const drop = zone.slice(zone.indexOf("void filesFromDrop("));
  const staged = drop.indexOf("addFiles(files)");
  assert.ok(zone.lastIndexOf("addPending(1);", zone.indexOf("void filesFromDrop(")) > 0);
  assert.ok(staged > 0 && staged < drop.indexOf(".finally(() => addPending(-1))"));
  assert.match(drop, /claimed !== generation\.current\) return;/);
});
