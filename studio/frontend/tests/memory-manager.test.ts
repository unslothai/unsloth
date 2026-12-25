// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { runInNewContext } from "node:vm";
import ts from "@typescript/typescript6";

import {
  createSettingsSearchIndex,
  settingsSearchRows,
} from "../src/features/settings/settings-search.ts";
import { readSrcAsync } from "./helpers/kit.ts";

const manager = await readSrcAsync(
  "features/settings/components/memory-manager-section.tsx",
);
const personalization = await readSrcAsync(
  "features/settings/tabs/personalization-tab.tsx",
);
const api = await readSrcAsync("features/settings/api/memory-manager.ts");
const search = createSettingsSearchIndex({
  desktop: false,
  closeToTray: false,
  menuBarIcon: false,
});

test("Personalization mounts the memory manager and search finds it", () => {
  assert.match(personalization, /<MemoryManagerSection \/>/);
  const rows = settingsSearchRows(
    search.personalization,
    "personalization",
    (key) => key,
  );
  const labels = rows.map((row) => row.label);
  assert.ok(labels.includes("Memory manager"));
  assert.ok(labels.includes("Semantic retrieval"));
});

test("the manager keeps temporary chats out of persistent memory", () => {
  assert.match(manager, /!incognito/);
  assert.match(manager, /activeThreadId/);
});

test("destructive controls confirm before deleting", () => {
  assert.match(manager, /setConfirmDelete/);
  assert.match(manager, /setConfirmClear/);
  assert.match(manager, /AlertDialog/);
});

test("the API client uses the backend memory routes", () => {
  assert.match(api, /\/api\/settings\/memory\/records/);
  assert.match(api, /\/api\/settings\/memory\/maintenance\/run/);
  assert.match(api, /\/api\/settings\/memory\/clear/);
  assert.match(api, /\/api\/settings\/memory\/conflicts/);
});

test("every manager mutation names the displayed profile and binding", () => {
  // One serializer builds the target for all writes (M02).
  assert.match(api, /export function targetQuery/);
  assert.match(api, /query\.set\("profile", target\.profile\)/);
  assert.match(api, /binding_version/);
  for (const name of [
    "saveMemoryRecord",
    "deleteMemoryRecord",
    "actOnMemoryRecord",
    "clearMemoryScope",
    "saveMemorySummary",
    "runMemoryMaintenance",
    "resolveMemoryConflict",
  ]) {
    const body = api.slice(api.indexOf(`export async function ${name}(`));
    const end = body.indexOf("\nexport ", 1);
    assert.match(
      end > 0 ? body.slice(0, end) : body,
      /targetQuery\(/,
      `${name} must send the target`,
    );
  }
  // Revisions travel with every record and conflict change.
  assert.match(api, /revision: String\(record\.revision\)/);
  assert.match(
    api,
    /JSON\.stringify\(\{ action, revision: record\.revision \}\)/,
  );
  assert.match(api, /incumbent_revision/);
  assert.match(manager, /bindingVersion: data\.binding_version/);
  assert.match(manager, /updated_at: data\.summary\.updated_at/);
});

test("a late manager response cannot replace a newer one", () => {
  assert.match(manager, /const seq = \+\+loadSeq\.current/);
  assert.match(manager, /if \(seq !== loadSeq\.current\) return;/);
});

test("a manager request round-trips the displayed account and exact binding version", () => {
  const source = api.slice(
    api.indexOf("export function targetQuery"),
    api.indexOf("export async function saveMemoryRecord"),
  );
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
    },
  });
  const context = {
    exports: {} as { targetQuery: (target: object) => string },
    URLSearchParams,
  };
  runInNewContext(outputText, context);
  const query = new URLSearchParams(
    context.exports.targetQuery({
      accountId: "account-a",
      profile: "work",
      threadId: "thread-a",
      bindingVersion: "1777777777777777777",
      projectId: "p",
    }),
  );
  assert.deepEqual(Object.fromEntries(query), {
    profile: "work",
    expected_account: "account-a",
    thread_id: "thread-a",
    binding_version: "1777777777777777777",
    project_id: "p",
  });
});
