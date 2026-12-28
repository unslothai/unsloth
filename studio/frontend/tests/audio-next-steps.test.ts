// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { AudioGalleryClip } from "../src/features/audio/api.ts";
import type { recordSteps } from "../src/features/audio/records/record-steps.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const steps = loadWithStubs<{ recordSteps: typeof recordSteps }>(
  new URL("../src/features/audio/records/record-steps.ts", import.meta.url),
  loose({
    "../simple/jobs": { DESIGN_LINE: "Hello there." },
    "../workflows": { clipWorkflow: (clip: AudioGalleryClip) => clip.workflow },
  }),
);

const nothing = () => {};
const labels = (workflow: string, role: string) =>
  steps
    .recordSteps(
      {
        id: "a",
        prompt: "Take 1",
        settings: {},
        workflow,
        role,
      } as unknown as AudioGalleryClip,
      {
        send: () => ({ convert: nothing, transcribe: nothing, edit: nothing }),
        again: nothing,
        sayMore: nothing,
        longer: nothing,
        saveVoice: nothing,
        leave: nothing,
      },
    )
    .map(({ label }) => label);

test("only what was split out of a song is offered a new singer", () => {
  assert.equal(labels("separate", "vocals")[0], "New singer");
  for (const role of ["voice", "restored", "speaker_1"])
    assert.equal(labels("separate", role)[0], "Another voice", role);
});

test("a podcast is changed as a podcast, a story as a story", () => {
  assert.equal(labels("speak", "talk")[0], "Change the podcast");
  assert.equal(labels("speak", "story")[0], "Change the story");
  assert.equal(labels("speak", "long")[0], "Change the text");
  assert.equal(labels("speak", "output")[0], "Use again");
});
