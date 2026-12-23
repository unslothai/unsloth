// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  registerStopReadingButton,
  speechNeedsStopButton,
  trackedSpeechAdapter,
} from "../src/features/chat/voice/active-speech.ts";

test("one reply is read at a time, with one Stop button on screen", () => {
  const log: string[] = [];
  let end = () => {};
  const adapter = trackedSpeechAdapter({
    speak: (text: string) => {
      log.push(`speak ${text}`);
      const status = { type: "running" };
      let notify = () => {};
      const finish = () => {
        status.type = "ended";
        notify();
      };
      end = finish;
      return {
        status,
        cancel: () => {
          log.push(`cancel ${text}`);
          finish();
        },
        subscribe: (callback: () => void) => {
          notify = callback;
          return () => {};
        },
      } as never;
    },
  });
  adapter.speak("one");
  adapter.speak("two");
  assert.deepEqual(log, ["speak one", "cancel one", "speak two"]);
  assert.equal(speechNeedsStopButton(), true);
  const unregister = registerStopReadingButton();
  assert.equal(speechNeedsStopButton(), false);
  unregister();
  assert.equal(speechNeedsStopButton(), true);
  end();
  assert.equal(speechNeedsStopButton(), false);
});
