// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { sharedFilesNote } from "../src/features/hub/download-manager/required-assets.ts";
import { diffusionStagingEntries } from "../src/lib/diffusion-pipeline-load-target.ts";

const entry = { repo_id: "Org/Base", files: ["a"], bytes: 5.9e9, gguf_filename: null, checkpoint: false };

test("the window says what another model on this PC already has", () => {
  const entries = diffusionStagingEntries([{ ...entry, shared_bytes: 16.6e9 }, entry], "Org/Model", {});
  assert.equal(
    sharedFilesNote(entries),
    "Another 16.6 GB of this model is already on this PC and is not downloaded again.",
  );
});

test("nothing is said when nothing is shared, also by an older server", () => {
  const entries = diffusionStagingEntries([entry, { ...entry, shared_bytes: 0 }], "Org/Model", {});
  assert.equal(sharedFilesNote(entries), null);
});
