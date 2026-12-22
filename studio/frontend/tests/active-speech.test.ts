// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  registerStopReadingButton,
  speechNeedsStopButton,
  stopActiveSpeech,
  trackedSpeechAdapter,
} from "../src/features/chat/voice/active-speech.ts";

const log: string[] = [];

function utterance(text: string) {
  const subscribers = new Set<() => void>();
  const end = () => {
    self.status = { type: "ended", reason: "finished" };
    for (const subscriber of subscribers) subscriber();
  };
  const self = {
    status: { type: "running" } as { type: string; reason?: string },
    cancel: () => {
      log.push(`cancel ${text}`);
      end();
    },
    subscribe: (callback: () => void) => {
      subscribers.add(callback);
      return () => subscribers.delete(callback);
    },
    end,
  };
  return self;
}

let last: ReturnType<typeof utterance>;
const adapter = trackedSpeechAdapter({
  speak: (text: string) => {
    log.push(`speak ${text}`);
    last = utterance(text);
    return last as never;
  },
});

test("a reply read in another chat stops before the next one starts", () => {
  log.length = 0;
  adapter.speak("one");
  adapter.speak("two");
  assert.deepEqual(log, ["speak one", "cancel one", "speak two"]);
  stopActiveSpeech();
  assert.equal(speechNeedsStopButton(), false);
});

test("the floating stop shows only while no message shows its own", () => {
  adapter.speak("one");
  assert.equal(speechNeedsStopButton(), true);
  const unregister = registerStopReadingButton();
  assert.equal(speechNeedsStopButton(), false);
  unregister();
  assert.equal(speechNeedsStopButton(), true);
  last.end();
  assert.equal(speechNeedsStopButton(), false);
});
