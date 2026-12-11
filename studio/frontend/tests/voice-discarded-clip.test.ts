// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { attachVoiceClip } from "../src/features/chat/voice/first-send.ts";

function composer(fail = false) {
  const attachments: { id: string; name: string }[] = [
    { id: "doc", name: "notes.pdf" },
  ];
  let n = 0;
  return {
    attachments,
    addAttachment: async (file: File) => {
      if (fail) throw new Error("too big");
      attachments.push({ id: `a${n++}`, name: file.name });
    },
    getState: () => ({ attachments }),
    attachment: ({ id }: { id: string }) => ({
      remove: async () => {
        attachments.splice(
          attachments.findIndex((a) => a.id === id),
          1,
        );
      },
    }),
  };
}

const clip = () =>
  new File([new Uint8Array(4)], "voice.wav", { type: "audio/wav" });

test("a turn discarded while its clip attaches takes the clip back out", async () => {
  const c = composer();
  assert.equal(await attachVoiceClip(c, clip(), () => false), false);
  assert.deepEqual(
    c.attachments.map((a) => a.name),
    ["notes.pdf"],
  );
});

test("a live turn keeps its clip", async () => {
  const c = composer();
  assert.equal(await attachVoiceClip(c, clip(), () => true), true);
  assert.deepEqual(
    c.attachments.map((a) => a.name),
    ["notes.pdf", "voice.wav"],
  );
});

test("a failed attach on a discarded turn removes nothing it didn't add", async () => {
  const c = composer(true);
  const errors: unknown[] = [];
  assert.equal(
    await attachVoiceClip(
      c,
      clip(),
      () => false,
      (e) => errors.push(e),
    ),
    false,
  );
  assert.equal(errors.length, 1);
  assert.deepEqual(
    c.attachments.map((a) => a.name),
    ["notes.pdf"],
  );
});
