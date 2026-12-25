// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { removeVoiceClip } from "../src/features/chat/voice/first-send.ts";
import { attachmentIdFor, isVoiceClip, voiceClipFile } from "../src/features/chat/voice/voice-clip.ts";

test("a user's own voice.wav is not a voice clip; the recorded one is", () => {
  const upload = new File([new Uint8Array(4)], "voice.wav", { type: "audio/wav" });
  const recorded = voiceClipFile(new Uint8Array(4));
  assert.equal(recorded.name, "voice.wav");
  assert.equal(isVoiceClip({ id: attachmentIdFor(upload, "u1") }), false);
  assert.equal(isVoiceClip({ id: attachmentIdFor(recorded, "r1") }), true);
  assert.equal(isVoiceClip({}), false);
});

test("dropping the voice clip leaves a user's upload of the same name", async () => {
  const upload = new File([new Uint8Array(4)], "voice.wav", { type: "audio/wav" });
  const recorded = voiceClipFile(new Uint8Array(4));
  const attachments = [recorded, upload].map((file, n) => ({
    id: attachmentIdFor(file, `a${n}`),
    name: file.name,
    file,
  }));
  const composer = {
    addAttachment: async () => {},
    getState: () => ({ attachments }),
    attachment: ({ id }: { id: string }) => ({
      remove: async () => {
        attachments.splice(attachments.findIndex((a) => a.id === id), 1);
      },
    }),
  };
  await removeVoiceClip(composer);
  assert.equal(attachments.length, 1);
  assert.equal(attachments[0].file, upload);
});
