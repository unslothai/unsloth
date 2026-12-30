// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { ConnectedVideoModel } from "../src/features/video/api.ts";
import {
  connectedRestoreNote,
  connectedVideoForRestore,
  connectedVideoId,
  connectedVideoRequest,
  connectedVideoSettings,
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

test("a file that moves Run on to a paid model says so", () => {
  const note = "Run on is now Clip 1. My key charges for each clip.";
  assert.equal(connectedRestoreNote(MODEL.label, MODEL, "", [MODEL]), note);
  assert.equal(connectedRestoreNote(MODEL.label, MODEL, connectedVideoId(MODEL), [MODEL]), undefined);
  const gone = "This clip was made with Clip 9, which is not connected now.";
  assert.equal(connectedRestoreNote("Clip 9", null, "", [MODEL]), gone);
  const twice = [MODEL, { ...MODEL, provider_id: "p2" }];
  assert.match(connectedRestoreNote(MODEL.label, null, "", twice) ?? "", /Choose it under Run on/);
  assert.equal(connectedRestoreNote(null, null, "", twice), undefined);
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
