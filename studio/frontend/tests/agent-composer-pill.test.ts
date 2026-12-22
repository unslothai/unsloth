// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrcAsync } from "./helpers/kit.ts";

test("only the agent's composer starts as one row, and chips or full writing open it", async () => {
  const thread = await readSrcAsync("components/assistant-ui/thread.tsx");
  const call = thread.slice(
    thread.indexOf("useComposerPill({"),
    thread.indexOf("const minEditorHeight"),
  );
  assert.match(call, /enabled: inClawThread/);
  for (const room of [
    "isWritingExpanded",
    "hasAttachments",
    "hasPendingAudio",
    "hasClawReply",
  ]) {
    assert.ok(call.includes(room), room);
  }
  assert.match(thread, /data-expanded=\{!isDictating && !composerPill \?/);
});

test("the input's width is never eased, or autosize measures a stale one", async () => {
  const css = await readSrcAsync("index.css");
  const at = css.indexOf(
    "[data-composer-pill] .unsloth-composer-line .unsloth-composer-editor {",
  );
  const rule = css.slice(at, css.indexOf("}", at));
  assert.match(rule, /transition-property: height, margin-bottom;/);
});

test("the dock counts the toolbar row before it eases in", async () => {
  const thread = await readSrcAsync("components/assistant-ui/thread.tsx");
  assert.match(
    thread,
    /el\.offsetHeight \+ target - editor\.offsetHeight \+ row - rowNow/,
  );
});
