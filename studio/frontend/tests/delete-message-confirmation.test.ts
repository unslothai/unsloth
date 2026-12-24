// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const thread = readSrc("components/assistant-ui/thread.tsx");
const button = thread.slice(
  thread.indexOf("const DeleteMessageButton: FC"),
  thread.indexOf("const RewindDialogMount: FC"),
);

test("deleting a message asks first unless chat delete confirmation is off", () => {
  assert.match(
    button,
    /if \(!useChatPreferencesStore\.getState\(\)\.confirmDeleteChats\) \{\s+void handleDelete\(\);\s+return;/,
  );
  assert.match(button, /useDeleteMessageDialogStore\.getState\(\)\.ask\(/);
  assert.match(button, /onClick=\{requestDelete\}/);
});
