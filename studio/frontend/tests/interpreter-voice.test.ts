// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import type * as modelDictation from "../src/features/chat/adapters/studio-model-dictation-adapter";
import type * as interpreterVoice from "../src/features/translate/use-interpreter-voice";
import { loadWithStubs } from "./helpers/module-stubs.ts";

function recordTurn(dictationEngine = "model") {
  let onEnd: (result: { transcript: string }) => void = () => {};
  let dictationFailed = false;
  let micStarts = 0;
  let micFinishes = 0;
  let micCancels = 0;
  let options: { stopOnSilence?: boolean; onFinalizing?: () => void } = {};
  let unmount: () => void = () => {};
  const deliveries: [text: string, handsFree: boolean][] = [];
  const endedWith: (string | null)[] = [];
  const recording = {
    status: { type: "ended", reason: "stopped" },
    onSpeechEnd(callback: typeof onEnd) {
      onEnd = callback;
    },
    async stop() {
      micFinishes++;
    },
    cancel() {
      micCancels++;
    },
  };
  const { useInterpreterVoice: createVoice } = loadWithStubs<
    typeof interpreterVoice
  >(
    new URL(
      "../src/features/translate/use-interpreter-voice.ts",
      import.meta.url,
    ),
    {
      "@/features/chat": {
        dictationFailed: () => dictationFailed,
        StudioDictationAdapter: class {
          constructor(next: typeof options) {
            options = next;
          }
          listen() {
            micStarts++;
            return recording;
          }
        },
        isStudioDictationAvailable: () => true,
      },
      "@/features/settings": {
        useVoiceSettingsStore: Object.assign(
          () => dictationEngine !== "browser",
          {
            getState: () => ({ dictationEngine }),
          },
        ),
      },
      react: {
        useState: (value: unknown) => [value, () => {}],
        useRef: (current: unknown) => ({ current }),
        useCallback: (callback: unknown) => callback,
        useEffect: (effect: () => () => void) => {
          unmount = effect();
        },
      },
      "./use-translate-voice": { useReadAloud: () => ({ stop() {} }) },
    },
  );
  return {
    ...createVoice({
      onTranscript: (text, handsFree) => deliveries.push([text, handsFree]),
      onCaptureEnded: (text) => endedWith.push(text),
    }),
    ended(transcript: string, failed = false) {
      dictationFailed = failed;
      onEnd({ transcript });
    },
    unmount: () => unmount(),
    counts: () => [micStarts, micFinishes, micCancels],
    deliveries,
    endedWith,
    autoStop: () => options.onFinalizing?.(),
    autoStopEnabled: () => options.stopOnSilence,
  };
}

test("repeat mic actions commit a turn once", () => {
  const turn = recordTurn();
  turn.start();
  turn.start();
  turn.finish();
  turn.finish();
  turn.ended(" bonjour ");
  turn.ended("bonjour");
  assert.deepEqual(turn.counts(), [1, 1, 0]);
  assert.deepEqual(turn.deliveries, [["bonjour", false]]);
});

test("cancel, unmount, and failed audio never submit a partial turn", () => {
  for (const action of ["stop", "unmount", "fail"] as const) {
    const turn = recordTurn();
    turn.start();
    turn.finish();
    if (action !== "fail") turn[action]();
    turn.ended("partial", action === "fail");
    assert.deepEqual(turn.counts(), [1, 1, action === "fail" ? 0 : 1]);
    assert.deepEqual(turn.deliveries, []);
    assert.deepEqual(turn.endedWith, action === "fail" ? [null] : []);
  }
});

test("hands-free capture arms a silence stop only for the recording engines", () => {
  const browser = recordTurn("browser");
  assert.equal(browser.start({ handsFree: true }), false);
  assert.deepEqual(browser.counts(), [0, 0, 0]);
  const recorded = recordTurn("custom");
  assert.equal(recorded.start({ handsFree: true }), true);
  assert.equal(recorded.autoStopEnabled(), true);
  recorded.autoStop();
  recorded.finish();
  recorded.ended("hello");
  assert.deepEqual(recorded.counts(), [1, 0, 0]);
  assert.deepEqual(recorded.deliveries, [["hello", true]]);
  assert.deepEqual(recorded.endedWith, ["hello"]);
});

async function modelSession(t: TestContext, stopOnSilence: boolean) {
  let sample: (rms: number, now: number) => void = () => {};
  let clock = performance.now();
  t.mock.method(performance, "now", () => clock);
  let micReleased = false;
  const transcriptionStartedWithMicReleased: boolean[] = [];
  const navigatorStub = {
    mediaDevices: {
      getUserMedia: async () => ({
        getTracks: () => [
          {
            stop() {
              micReleased = true;
            },
          },
        ],
      }),
    },
  } as unknown as Navigator;
  t.mock.getter(globalThis, "navigator", () => navigatorStub);
  class Recorder extends EventTarget {
    state = "inactive";
    mimeType = "audio/wav";
    start() {
      this.state = "recording";
    }
    stop() {
      this.state = "inactive";
      this.dispatchEvent(
        Object.assign(new Event("dataavailable"), {
          data: new Blob(["audio"], { type: this.mimeType }),
        }),
      );
      this.dispatchEvent(new Event("stop"));
    }
  }
  const { StudioModelDictationAdapter } = loadWithStubs<
    typeof modelDictation
  >(
    new URL(
      "../src/features/chat/adapters/studio-model-dictation-adapter.ts",
      import.meta.url,
    ),
    {
      "@/features/auth": {
        authFetch: async () => {
          transcriptionStartedWithMicReleased.push(micReleased);
          return Response.json({ text: "hello" });
        },
      },
      "@/lib/format-fastapi-error": {},
      "@/lib/model-lifecycle-events": {},
      "../../audio/audio-cpp-catalog": {},
      "@/features/hub/inventory/api": {},
      "@/features/hub/lib/hub-token-header": {},
      "@/features/hub/stores/hf-token-store": {},
      "@/features/settings/stores/settings-dialog-store": {},
      "@/features/settings/stores/stt-download-prompt-store": {},
      "@/features/settings/stores/voice-settings-store": {
        applyDictationDictionary: (text: string) => text,
        recordRecentDictation() {},
        useVoiceSettingsStore: {
          getState: () => ({
            dictationEngine: "custom",
            dictationLanguage: "",
            micDeviceId: "default",
            sttProviderId: "test",
            sttProviderModel: "test",
          }),
        },
      },
      sonner: { toast: { error: (message: string) => assert.fail(message) } },
      "../../hub/lib/abort-signals": {},
      "../api/providers-api": {},
      "../external-providers": {},
      "../stores/external-providers-store": {
        useExternalProvidersStore: {
          getState: () => ({
            connectionsEnabled: true,
            providers: [{ id: "test", hasApiKey: true }],
          }),
        },
      },
      "./dictation-level": {
        startDictationLevelMeter(_: unknown, onFrame: typeof sample) {
          sample = onFrame;
          return () => {};
        },
      },
      "./pcm-recorder": { createAudioRecorder: () => new Recorder() },
      "./stt-errors": {},
      "./dictation-outcome": {
        beginDictationSession() {},
        markDictationFailed: () => assert.fail("transcription failed"),
        markDictationTranscript() {},
      },
      "./studio-web-speech-dictation-adapter": {
        resolveDictationChatId: () => null,
      },
    },
  );
  t.mock.method(StudioModelDictationAdapter, "isSupported", () => true);
  const session = new StudioModelDictationAdapter({ stopOnSilence }).listen();
  const text = new Promise((resolve) => {
    session.onSpeechEnd(({ transcript }) => resolve(transcript));
  });
  await Promise.resolve();
  return {
    session,
    text,
    sample: (rms: number, now: number) => {
      clock = now;
      sample(rms, now);
    },
    hold: (rms: number, until: number) => {
      while (clock + 100 <= until) {
        clock += 100;
        sample(rms, clock);
      }
      clock = until;
      sample(rms, until);
    },
    micReleased: () => micReleased,
    transcriptionStartedWithMicReleased,
  };
}

for (const stopOnSilence of [true, false]) {
  test(`a speech pause ${stopOnSilence ? "commits a hands-free turn" : "leaves manual dictation recording"}`, async (t) => {
    const { session, text, sample, micReleased, transcriptionStartedWithMicReleased } =
      await modelSession(t, stopOnSilence);
    assert.equal(session.status.type, "running");
    const now = performance.now();
    sample(0.1, now);
    sample(0, now + 400);
    assert.equal(micReleased(), false);
    sample(0, now + 801);
    assert.equal(micReleased(), stopOnSilence);
    if (!stopOnSilence) await session.stop();
    assert.equal(await text, "hello");
    assert.equal(transcriptionStartedWithMicReleased.length, 1);
    if (stopOnSilence) {
      assert.equal(transcriptionStartedWithMicReleased[0], true);
    }
  });
}

test("hands-free keeps listening through silence and keeps speech past the segment cap", async (t) => {
  const { session, text, sample, hold, micReleased, transcriptionStartedWithMicReleased } =
    await modelSession(t, true);
  const now = performance.now();
  sample(0, now);
  hold(0, now + 40_000);
  assert.equal(session.status.type, "running");
  hold(0.1, now + 58_000);
  assert.equal(micReleased(), false);
  hold(0, now + 58_900);
  assert.equal(micReleased(), true);
  assert.equal(await text, "hello hello");
  assert.deepEqual(transcriptionStartedWithMicReleased, [true, true]);
});

test("hands-free cuts a long turn at a pause, not mid-word", async (t) => {
  const { text, sample, hold, micReleased } = await modelSession(t, true);
  const now = performance.now();
  sample(0.1, now);
  hold(0.1, now + 20_500);
  hold(0, now + 21_000);
  hold(0.1, now + 27_000);
  assert.equal(micReleased(), false);
  hold(0, now + 27_900);
  assert.equal(micReleased(), true);
  assert.equal(await text, "hello hello");
});

test("a long hands-free turn ends 800 ms into the pause without sending its silent tail", async (t) => {
  const { text, sample, hold, micReleased, transcriptionStartedWithMicReleased } =
    await modelSession(t, true);
  const now = performance.now();
  sample(0.1, now);
  hold(0.1, now + 25_000);
  hold(0, now + 25_700);
  assert.equal(micReleased(), false);
  hold(0, now + 25_801);
  assert.equal(micReleased(), true);
  assert.equal(await text, "hello");
  assert.equal(transcriptionStartedWithMicReleased.length, 1);
});

test("a quiet tab switch does not end a hands-free wait", async (t) => {
  const { session, sample, hold, micReleased, transcriptionStartedWithMicReleased } =
    await modelSession(t, true);
  const now = performance.now();
  sample(0, now);
  hold(0, now + 2_000);
  sample(0, now + 3_200);
  hold(0, now + 6_000);
  assert.equal(micReleased(), false);
  assert.equal(transcriptionStartedWithMicReleased.length, 0);
  session.cancel();
});

test("hands-free keeps audio recorded while the level meter was paused", async (t) => {
  const { text, sample, hold, micReleased } = await modelSession(t, true);
  const now = performance.now();
  sample(0.1, now);
  hold(0.1, now + 20_500);
  hold(0, now + 20_900);
  sample(0, now + 40_000);
  assert.equal(micReleased(), false);
  hold(0, now + 40_700);
  assert.equal(micReleased(), false);
  hold(0, now + 40_801);
  assert.equal(micReleased(), true);
  assert.equal(await text, "hello hello");
});

test("hands-free keeps audio from a session that started behind a hidden tab", async (t) => {
  const { text, sample, hold, micReleased } = await modelSession(t, true);
  const now = performance.now();
  sample(0, now + 10_000);
  hold(0, now + 30_000);
  hold(0.1, now + 31_000);
  hold(0, now + 31_801);
  assert.equal(micReleased(), true);
  assert.equal(await text, "hello hello");
});
