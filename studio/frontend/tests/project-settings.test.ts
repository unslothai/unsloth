// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  closeProjectSettings,
  openProjectSettings,
  useProjectSettingsDialogStore,
} from "../src/features/chat/stores/project-settings-dialog-store.ts";
import { withProjectServer } from "../src/features/chat/utils/project-servers.ts";

test("turning a server off pins the project's set, and all on again follows Settings", () => {
  const on = ["a", "b"];
  assert.deepEqual(withProjectServer(null, on, "a", false), ["b"]);
  assert.deepEqual(withProjectServer(["b"], on, "b", false), []);
  assert.deepEqual(withProjectServer([], on, "a", true), ["a"]);
  assert.equal(withProjectServer(["b"], on, "a", true), null);
  assert.deepEqual(withProjectServer(["off", "b"], on, "b", false), ["off"]);
});

test("Edit can open on the folder, and closing forgets it", () => {
  const { getState } = useProjectSettingsDialogStore;
  openProjectSettings("p1", true);
  assert.deepEqual(getState(), { projectId: "p1", showFolder: true });
  closeProjectSettings();
  assert.deepEqual(getState(), { projectId: null, showFolder: false });
});
