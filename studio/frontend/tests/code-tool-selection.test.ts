// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const {
  CODE_TOOL_NAMES,
  enabledCodeToolNames,
  isCodeToolEnabled,
  useCodeToolSelectionStore,
} = await import("../src/features/chat/stores/code-tool-selection-store.ts");

test("no opinion means every local tool (#23368)", () => {
  assert.deepEqual(enabledCodeToolNames(null), CODE_TOOL_NAMES);
  assert.deepEqual(enabledCodeToolNames(undefined), CODE_TOOL_NAMES);
  assert.equal(isCodeToolEnabled(null, "terminal"), true);
});

test("an explicit empty pick sends nothing, not everything", () => {
  assert.deepEqual(enabledCodeToolNames([]), []);
  assert.equal(isCodeToolEnabled([], "python"), false);
});

test("toggling keeps canonical menu order regardless of click order", () => {
  const store = useCodeToolSelectionStore.getState();
  // From "no opinion" (all on), the first click unticks just that tool.
  store.setEnabled(null);
  store.toggle("view_image");
  assert.deepEqual(useCodeToolSelectionStore.getState().enabled, [
    "python",
    "terminal",
    "edit_file",
  ]);
  store.toggle("python");
  assert.deepEqual(useCodeToolSelectionStore.getState().enabled, [
    "terminal",
    "edit_file",
  ]);
  // Re-ticking restores canonical order, not click order.
  store.toggle("view_image");
  store.toggle("python");
  assert.deepEqual(useCodeToolSelectionStore.getState().enabled, [
    "python",
    "terminal",
    "edit_file",
    "view_image",
  ]);
  store.setEnabled(null);
});
