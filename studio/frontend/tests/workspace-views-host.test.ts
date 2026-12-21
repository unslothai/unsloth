// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("the surface registry knows nothing of chat: a host feeds each view's availability", () => {
  const surfaces = readSrc("features/browser/surfaces.ts");
  assert.doesNotMatch(
    surfaces,
    /from ["'][^"']*features\/chat|from ["']\.\.\/chat/,
  );
  assert.match(
    surfaces,
    /useTarget: \(host\?: SurfaceHost\) => SurfaceTarget \| null;/,
  );
  const registered = readSrc("features/chat/workspace-surfaces.tsx");
  // The chat runtime is one host; every view but Side chat asks the host it is given.
  assert.match(registered, /const chatHost: SurfaceHost = \{/);
  assert.match(registered, /setSurfaceHost\(chatHost\);/);
  assert.equal(registered.match(/useTarget: \(given\) =>/g)?.length, 5);
  assert.equal(registered.match(/useSurfaceHost\(given\)/g)?.length, 5);
});

test("Activity and To-dos render from plain data; the chat panels only feed them", () => {
  const activity = readSrc("features/chat/components/activity.tsx");
  assert.match(
    activity,
    /export function ActivityView\(\{[\s\S]*?calls: readonly ActivityEntry\[\];\s*plan: readonly TaskItem\[\] \| null;\s*clearKey: string;/,
  );
  assert.match(
    activity,
    /<ActivityView\s*calls=\{useActivityItems\(chat\)\}\s*plan=\{useTaskList\(\)\}\s*clearKey=\{chat\}/,
  );
  const todos = readSrc("features/chat/components/task-list.tsx");
  assert.match(
    todos,
    /export function TodosView\(\{ steps: items \}: \{ steps: readonly TaskItem\[\] \| null \}\)/,
  );
  assert.match(todos, /return <TodosView steps=\{useTaskList\(\)\} \/>;/);
});

test("the step list is named To-dos wherever it shows, in every language", async () => {
  const { en } = await import("../src/i18n/locales/en.ts");
  assert.equal(en.browser.surfaces.plan, "To-dos");
  assert.equal(en.chatFiles.summary.plan, "To-dos");
  assert.equal(en.browser.surfaces.planSaveFailed, "Couldn't save the to-dos");
  assert.equal(
    en.settings.keyboardShortcuts.actions.openSidePanelPlan.label,
    "Open To-dos in the side panel",
  );
  assert.match(
    readSrc("features/chat/components/task-list.tsx"),
    /downloadFile\(markdown\(\), "to-dos\.md"/,
  );
  const dir = new URL("../src/i18n/locales/", import.meta.url);
  for (const file of readdirSync(dir).filter((name) => name !== "en.ts")) {
    const locale = Object.values(
      await import(new URL(file, dir).href),
    )[0] as typeof en;
    // The tab, the Summary row and the transcript card share one name.
    assert.equal(
      locale.browser.surfaces.plan,
      locale.chatFiles.summary.plan,
      file,
    );
    assert.ok(locale.browser.surfaces.plan, file);
  }
});
