// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ConnectedVideoModel } from "../src/features/video/api.ts";
import {
  connectedVideoForRestore,
  connectedVideoId,
  connectedVideoRequest,
  connectedVideoSettings,
  findConnectedVideo,
  NO_CONNECTED_SETTINGS,
} from "../src/features/video/connected-video.ts";

const MODEL: ConnectedVideoModel = {
  provider_id: "p1",
  provider_name: "My key",
  provider_type: "openrouter",
  id: "maker/clip-1",
  label: "Clip 1",
  note: "Makes clips.",
  durations: [4, 6, 8],
  default_duration: 8,
  ratios: ["16:9", "9:16"],
  default_ratio: "16:9",
  choices: [{ field: "resolution", label: "Resolution", options: ["720p", "1080p"], default: "720p", hint: "" }],
  supports_first_frame: true,
  supports_last_frame: true,
  supports_negative_prompt: false,
  supports_seed: false,
  has_audio: true,
};
const INPUTS = { prompt: "a fox", negativePrompt: "blur", firstFrame: null, lastFrame: "data:last" };

test("a restored clip never moves to another account's connection", () => {
  const second = { ...MODEL, provider_id: "p2" };
  const clip = { generator: connectedVideoId(second), model: MODEL.label, model_kind: "connection" };
  const fromFile = { ...clip, generator: null };
  assert.equal(connectedVideoForRestore([MODEL, second], clip, connectedVideoId(MODEL)), second);
  assert.equal(connectedVideoForRestore([MODEL], clip, null), null);
  assert.equal(connectedVideoForRestore([MODEL, second], fromFile, connectedVideoId(second)), second);
  assert.equal(connectedVideoForRestore([MODEL, second], fromFile, null), null);
  assert.equal(connectedVideoForRestore([MODEL], fromFile, null), MODEL);
});

test("a model id with a slash survives the round trip to its provider", () => {
  assert.equal(findConnectedVideo([MODEL], connectedVideoId(MODEL)), MODEL);
  assert.equal(findConnectedVideo([MODEL], "external::p2::maker%2Fclip-1"), null);
});

test("a setting kept from another model applies only where this one offers it", () => {
  assert.deepEqual(connectedVideoSettings(MODEL, { duration: 5, ratio: "9:16", choices: { resolution: "4k" } }), {
    duration: 8,
    ratio: "9:16",
    choices: { resolution: "720p" },
  });
});

test("the request carries only what the model takes, and options only when changed", () => {
  assert.deepEqual(connectedVideoRequest(MODEL, NO_CONNECTED_SETTINGS, INPUTS), {
    generator: "external::p1::maker%2Fclip-1",
    prompt: "a fox",
    negative_prompt: undefined,
    duration_s: 8,
    aspect_ratio: "16:9",
    first_frame: undefined,
    last_frame: undefined,
  });
  const framed = connectedVideoRequest(
    { ...MODEL, supports_negative_prompt: true },
    { duration: 4, ratio: null, choices: { resolution: "1080p" } },
    { ...INPUTS, firstFrame: "data:first" },
  );
  assert.equal(framed.negative_prompt, "blur");
  assert.equal(framed.duration_s, 4);
  assert.deepEqual([framed.first_frame, framed.last_frame], ["data:first", "data:last"]);
  assert.deepEqual(framed.connection_options, { resolution: "1080p" });
});
