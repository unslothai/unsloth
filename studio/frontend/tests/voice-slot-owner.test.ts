// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { VOICE_CHAT_MODEL_VOICE, VOICE_DEFAULT_TTS_MODEL } from "../src/features/chat/voice/voice-models.ts";
import { createVoiceSlotOwner } from "../src/features/chat/voice/voice-slot-owner.ts";

function harness(picked = { ref: "kokoro" }, serving = async () => false) {
  const calls: string[] = [];
  let finishLoad: () => void = () => {};
  const state = { voiceOff: false, loaded: false };
  const owner = createVoiceSlotOwner({
    api: async () => ({
      voiceServing: serving,
      loadVoice: (id) => {
        calls.push(`load ${id}`);
        return new Promise<void>((resolve) => {
          finishLoad = resolve;
        });
      },
      unloadVoice: async (id) => {
        calls.push(`unload ${id}`);
      },
    }),
    pickedVoice: () => picked.ref,
    hasChatModel: () => true,
    voiceOff: () => state.voiceOff,
    setLoaded: (loaded) => {
      state.loaded = loaded;
    },
    setLoading: () => {},
    onError: (error) => {
      throw error;
    },
  });
  const loadStarted = async () => {
    while (!calls.includes("load kokoro"))
      await new Promise((r) => setTimeout(r, 0));
  };
  return { owner, calls, state, loadStarted, finish: () => finishLoad() };
}

test("a load that settles with voice active is kept", async () => {
  const h = harness();
  const run = h.owner.ensure();
  await h.loadStarted();
  h.finish();
  assert.equal(await run, true);
  assert.equal(h.owner.loadedId, "kokoro");
  assert.equal(h.state.loaded, true);
  assert.deepEqual(h.calls, ["load kokoro"]);
});

test("a load that settles after Voice was turned off is unloaded", async () => {
  const h = harness();
  const run = h.owner.ensure();
  await h.loadStarted();
  h.state.voiceOff = true;
  h.owner.unloadOwn();
  h.finish();
  assert.equal(await run, false);
  assert.equal(h.owner.loadedId, null);
  assert.equal(h.state.loaded, false);
  assert.deepEqual(h.calls, ["load kokoro", "unload kokoro"]);
});

test("a load that settles after the chat page closed is unloaded", async () => {
  const h = harness();
  h.owner.open();
  const run = h.owner.ensure();
  await h.loadStarted();
  h.owner.close();
  h.finish();
  assert.equal(await run, false);
  assert.equal(h.owner.loadedId, null);
  assert.deepEqual(h.calls, ["load kokoro", "unload kokoro"]);
});

test("reopening after a close loads again (StrictMode remount)", async () => {
  const h = harness();
  h.owner.close();
  h.owner.open();
  const run = h.owner.ensure();
  await h.loadStarted();
  h.finish();
  assert.equal(await run, true);
  assert.equal(h.owner.loadedId, "kokoro");
});

test("a new page keeps the voice an old page's stale cleanup would unload", async () => {
  const served = new Set<string>();
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  const api = async () => ({
    voiceServing: async (id: string) => served.has(id),
    loadVoice: async (id: string) => {
      await sleep(10);
      served.add(id);
    },
    unloadVoice: async (id: string) => {
      await sleep(5);
      served.delete(id);
    },
  });
  const owner = () =>
    createVoiceSlotOwner({
      api,
      pickedVoice: () => "kokoro",
      hasChatModel: () => true,
      voiceOff: () => false,
      setLoaded: () => {},
      setLoading: () => {},
      onError: (error) => {
        throw error;
      },
    });
  const oldPage = owner();
  oldPage.open();
  const oldRun = oldPage.ensure();
  await sleep(1);
  oldPage.close();
  const newPage = owner();
  newPage.open();
  assert.equal(await newPage.ensure(), true);
  assert.equal(await oldRun, false);
  await sleep(30);
  assert.equal(newPage.loadedId, "kokoro");
  assert.ok(served.has("kokoro"), "the new page's voice was unloaded under it");
});

test("a voice the Audio page was already serving is borrowed, never unloaded", async () => {
  const calls: string[] = [];
  const owner = createVoiceSlotOwner({
    api: async () => ({
      voiceServing: async () => true,
      loadVoice: async (id) => {
        calls.push(`load ${id}`);
      },
      unloadVoice: async (id) => {
        calls.push(`unload ${id}`);
      },
    }),
    pickedVoice: () => "kokoro",
    hasChatModel: () => true,
    voiceOff: () => false,
    setLoaded: () => {},
    setLoading: () => {},
    onError: (error) => {
      throw error;
    },
  });
  assert.equal(await owner.ensure(), true);
  assert.equal(owner.loadedId, "kokoro");
  owner.unloadOwn();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(calls, []);
});

test("switching to a voice already serving still unloads the one voice mode loaded", async () => {
  const calls: string[] = [];
  let picked = "kokoro";
  const owner = createVoiceSlotOwner({
    api: async () => ({
      voiceServing: async (id) => id === "piper",
      loadVoice: async (id) => {
        calls.push(`load ${id}`);
      },
      unloadVoice: async (id) => {
        calls.push(`unload ${id}`);
      },
    }),
    pickedVoice: () => picked,
    hasChatModel: () => true,
    voiceOff: () => false,
    setLoaded: () => {},
    setLoading: () => {},
    onError: (error) => {
      throw error;
    },
  });
  assert.equal(await owner.ensure(), true);
  picked = "piper";
  assert.equal(await owner.ensure(), true);
  owner.unloadOwn();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(calls, ["load kokoro", "unload kokoro"]);
});

test("a load queued behind one that voice off undid never starts", async () => {
  const calls: string[] = [];
  let picked = "first";
  const finish: Array<() => void> = [];
  const state = { voiceOff: false };
  const owner = createVoiceSlotOwner({
    api: async () => ({
      voiceServing: async () => false,
      loadVoice: (id) => {
        calls.push(`load ${id}`);
        if (id !== "first") return Promise.resolve();
        return new Promise<void>((resolve) => finish.push(resolve));
      },
      unloadVoice: async (id) => {
        calls.push(`unload ${id}`);
      },
    }),
    pickedVoice: () => picked,
    hasChatModel: () => true,
    voiceOff: () => state.voiceOff,
    setLoaded: () => {},
    setLoading: () => {},
    onError: (error) => {
      throw error;
    },
  });
  const first = owner.ensure();
  while (!calls.includes("load first")) await new Promise((r) => setTimeout(r, 0));
  picked = "second";
  const second = first.then(() => owner.ensure());
  state.voiceOff = true;
  finish[0]();
  assert.equal(await first, false);
  assert.equal(await second, false);
  assert.deepEqual(calls, ["load first", "unload first"]);
});

test("a serving check for a voice the user has since switched away from does not mark the slot ready", async () => {
  let picked = "kokoro";
  let release: () => void = () => {};
  let loaded: boolean | null = null;
  const owner = createVoiceSlotOwner({
    api: async () => ({
      voiceServing: () =>
        new Promise<boolean>((resolve) => {
          release = () => resolve(true);
        }),
      loadVoice: async () => {},
      unloadVoice: async () => {},
    }),
    pickedVoice: () => picked,
    hasChatModel: () => true,
    voiceOff: () => false,
    setLoaded: (value) => {
      loaded = value;
    },
    setLoading: () => {},
    onError: (error) => {
      throw error;
    },
  });
  const run = owner.ensure();
  await new Promise((r) => setTimeout(r, 0));
  picked = "pockettts";
  release();
  await run;
  assert.equal(loaded, false);
});

test("a load that settles after voice was turned off and on again is still unloaded", async () => {
  const h = harness();
  const run = h.owner.ensure();
  await h.loadStarted();
  h.owner.unloadOwn();
  h.finish();
  assert.equal(await run, false);
  assert.equal(h.owner.loadedId, null);
  assert.deepEqual(h.calls, ["load kokoro", "unload kokoro"]);
});

test("ensureAfterPending does not start a load once voice let go of the pending one", async () => {
  const h = harness();
  const first = h.owner.ensure();
  await h.loadStarted();
  const after = h.owner.ensureAfterPending();
  h.owner.unloadOwn();
  h.finish();
  assert.equal(await first, false);
  assert.equal(await after, false);
  assert.deepEqual(h.calls, ["load kokoro", "unload kokoro"]);
});

test("ensureAfterPending loads once the pending check has settled", async () => {
  const h = harness();
  const run = h.owner.ensureAfterPending();
  await h.loadStarted();
  h.finish();
  assert.equal(await run, true);
  assert.equal(h.owner.loadedId, "kokoro");
});

test("a voice already serving becomes the pick and is never unloaded", async () => {
  const calls: string[] = [];
  let picked = "kokoro";
  let loaded = false;
  const owner = createVoiceSlotOwner({
    api: async () => ({
      voiceServing: async (id) => id === "piper",
      servedVoice: async () => "piper",
      loadVoice: async (id) => {
        calls.push(`load ${id}`);
      },
      unloadVoice: async (id) => {
        calls.push(`unload ${id}`);
      },
    }),
    pickedVoice: () => picked,
    pickVoice: (id) => {
      picked = id;
    },
    hasChatModel: () => true,
    voiceOff: () => false,
    setLoaded: (value) => {
      loaded = value;
    },
    setLoading: () => {},
    onError: (error) => {
      throw error;
    },
  });
  assert.equal(await owner.ensure(), true);
  assert.equal(picked, "piper");
  assert.equal(loaded, true);
  assert.equal(owner.loadedId, "piper");
  owner.unloadOwn();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(calls, []);
});

function chatVoiceOwner(serving: Set<string>, picked: { id: string }, busy = false) {
  const calls: string[] = [];
  const owner = createVoiceSlotOwner({
    api: async () => ({
      voiceServing: async (id) => serving.has(id),
      loadVoice: async (id) => {
        calls.push(`load ${id}`);
        serving.add(id);
      },
      unloadVoice: async (id) => {
        calls.push(`unload ${id}`);
        serving.delete(id);
      },
    }),
    pickedVoice: () => picked.id,
    pickVoice: (id) => {
      picked.id = id;
    },
    hasChatModel: () => true,
    chatModelVoice: {
      is: (id) => id === VOICE_CHAT_MODEL_VOICE,
      fallback: VOICE_DEFAULT_TTS_MODEL,
      busy: () => busy,
      cannotSpeak: () => calls.push("cannotSpeak"),
    },
    voiceOff: () => false,
    setLoaded: () => {},
    setLoading: () => {},
    onError: (error) => {
      throw error;
    },
  });
  return { owner, calls };
}

test("a chat-model voice that cannot speak hands over to the default voice", async () => {
  const picked = { id: VOICE_CHAT_MODEL_VOICE };
  const { owner, calls } = chatVoiceOwner(new Set(), picked);
  assert.equal(await owner.ensure(), true);
  assert.equal(picked.id, VOICE_DEFAULT_TTS_MODEL);
  assert.deepEqual(calls, ["cannotSpeak", `load ${VOICE_DEFAULT_TTS_MODEL}`]);
});

test("a chat model still loading keeps its voice picked", async () => {
  const picked = { id: VOICE_CHAT_MODEL_VOICE };
  const { owner, calls } = chatVoiceOwner(new Set(), picked, true);
  assert.equal(await owner.ensure(), false);
  assert.equal(picked.id, VOICE_CHAT_MODEL_VOICE);
  assert.deepEqual(calls, []);
});

test("switching an owned voice to the chat model's own voice unloads it", async () => {
  const picked = { id: "audiocpp-kokoro" };
  const { owner, calls } = chatVoiceOwner(new Set([VOICE_CHAT_MODEL_VOICE]), picked);
  assert.equal(await owner.ensure(), true);
  picked.id = VOICE_CHAT_MODEL_VOICE;
  assert.equal(await owner.ensure(), true);
  assert.equal(owner.loadedId, VOICE_CHAT_MODEL_VOICE);
  assert.deepEqual(calls, ["load audiocpp-kokoro", "unload audiocpp-kokoro"]);
  owner.unloadOwn();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(calls, ["load audiocpp-kokoro", "unload audiocpp-kokoro"]);
});

test("another file of the same voice is loaded, not taken for the one already serving", async () => {
  const picked = { ref: "kokoro" };
  let serving = false;
  const h = harness(picked, async () => serving);
  const first = h.owner.ensure();
  await h.loadStarted();
  h.finish();
  assert.equal(await first, true);
  serving = true;
  for (const [ref, previous] of [
    ["kokoro:multilingual/Q8_0", "kokoro"],
    ["kokoro", "kokoro:multilingual/Q8_0"],
  ]) {
    h.calls.length = 0;
    picked.ref = ref;
    const next = h.owner.ensure();
    while (!h.calls.includes(`load ${ref}`)) await new Promise((r) => setTimeout(r, 0));
    h.finish();
    assert.equal(await next, true);
    assert.deepEqual(h.calls, [`unload ${previous}`, `load ${ref}`]);
    assert.equal(h.owner.loadedId, ref);
    // Rechecked before every sentence: the same pick loads once.
    assert.equal(await h.owner.ensure(), true);
    assert.equal(h.calls.length, 2);
  }
});
