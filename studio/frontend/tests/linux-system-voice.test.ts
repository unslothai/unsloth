// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type * as LinuxSpeech from "../src/features/chat/voice/linux-system-voice.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

test("stopping before Tauri returns the playback ID stops exactly that utterance", async () => {
  let acknowledge!: (id: number) => void;
  const stopped: number[] = [];
  const api = loadWithStubs<typeof LinuxSpeech>(
    new URL("../src/features/chat/voice/linux-system-voice.ts", import.meta.url),
    {
      "@/lib/api-base": { isTauri: true },
      "@tauri-apps/api/core": {
        Channel: class {},
        invoke: (command: string, args: { id: number }) => {
          if (command === "start_linux_system_voice") {
            return new Promise<number>((resolve) => { acknowledge = resolve; });
          }
          assert.equal(command, "stop_linux_system_voice");
          stopped.push(args.id);
        },
      },
    },
  );
  const events: string[] = [];
  const stop = api.speakLinuxVoice({ text: "Hello.", rate: 1, pitch: 1, volume: 1 }, (event) => events.push(event));
  stop();
  assert.deepEqual(events, ["cancelled"]);
  acknowledge(7);
  await Promise.resolve();
  assert.deepEqual(stopped, [7]);
});
