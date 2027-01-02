// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { existingDatasetName, freeDatasetName } from "../src/features/images/train/dataset-files.ts";
import {
  FIRST_FAMILY,
  offeredFamilies,
  trainsOnClips,
} from "../src/features/images/train/train-families.ts";
import { readSrc } from "./helpers/kit.ts";

const FLUX = { name: "flux.1", is_video: false };
const LTX = { name: "ltx-2.5", is_video: true };
const WAN = { name: "wan2.2-ti2v-5b", is_video: true };
const names = (list: readonly { name: string }[]) => list.map(({ name }) => name);

test("Video starts on a video model and lists only those", () => {
  assert.equal(FIRST_FAMILY.video, "ltx-2.5");
  assert.deepEqual(names(offeredFamilies("video", [FLUX, LTX, WAN], "ltx-2.5")), ["ltx-2.5", "wan2.2-ti2v-5b"]);
  assert.deepEqual(names(offeredFamilies("video", [FLUX, LTX], "flux.1")), ["flux.1", "ltx-2.5"]);
  assert.deepEqual(names(offeredFamilies("video", [FLUX], "ltx-2.5")), ["flux.1"]);
  assert.match(readSrc("features/video/video-page.tsx"), /useState\(FIRST_FAMILY\.video\)/);
  assert.match(readSrc("features/video/video-page.tsx"), /<DiffusionTrainPanel[^>]*?page="video"/);
});

test("Images keeps every model and starts where it did", () => {
  assert.equal(FIRST_FAMILY.image, "flux.1");
  assert.deepEqual(names(offeredFamilies("image", [FLUX, LTX, WAN], "flux.1")), ["flux.1", "ltx-2.5", "wan2.2-ti2v-5b"]);
});

test("only MiniMax-H3 is asked for clips; the others learn from stills", () => {
  assert.deepEqual(["minimax-h3", "minimax-h3-image", "ltx-2.5", "ltx-2", "wan2.2-ti2v-5b", "flux.1"].filter(trainsOnClips), ["minimax-h3"]);
  assert.equal(freeDatasetName([], "clips"), "my-clips");
  assert.equal(freeDatasetName([{ name: "my-clips" }], "clips"), "my-clips-2");
  assert.equal(existingDatasetName(freeDatasetName([]), []), null);
  const panel = readSrc("features/images/train/diffusion-train-panel.tsx");
  assert.match(panel, /isH3 \? t\("imageTrain\.trainingClips"\) : t\("imageTrain\.trainingImages"\)/);
  assert.match(panel, /isH3 \? \[\] : examples\.filter/);
});
