// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";

const { store } = installLocalStorageFake();
registerBundlerResolver();

store.set(
  "unsloth_audio_music_v1",
  JSON.stringify({
    state: {
      mode: "sfx",
      song: { instrumental: true, durationS: 45, variations: 2 },
      sfx: { prompt: "rain", durationS: 8, variations: 1 },
      edit: {
        source: null,
        action: "inpaint",
        ranges: [],
        strength: 0.4,
        prompt: "",
      },
    },
    version: 1,
  }),
);

const { AUDIO_MUSIC_STORAGE_KEY, useAudioMusicStore } = await import(
  "../src/features/audio/stores/audio-music-store.ts"
);

test("drafts come back after a reload, with fields added since filled in", () => {
  assert.equal(AUDIO_MUSIC_STORAGE_KEY, "unsloth_audio_music_v1");
  const state = useAudioMusicStore.getState();
  assert.equal(state.mode, "sfx");
  assert.deepEqual(state.song, {
    instrumental: true,
    durationS: 45,
    variations: 2,
  });
  assert.equal(state.sfx.prompt, "rain");
  assert.equal(state.edit.action, "inpaint");
  assert.equal(state.edit.extendS, 15);
});

test("switching mode keeps every other mode's draft", () => {
  const { setMode, patchDraft } = useAudioMusicStore.getState();
  patchDraft("song", { variations: 3 });
  setMode("edit");
  patchDraft("edit", { prompt: "brighter" });
  setMode("song");
  const state = useAudioMusicStore.getState();
  assert.equal(state.song.variations, 3);
  assert.equal(state.sfx.prompt, "rain");
  assert.equal(state.edit.prompt, "brighter");
  const saved = JSON.parse(store.get("unsloth_audio_music_v1") ?? "{}");
  assert.equal(saved.state.edit.prompt, "brighter");
  assert.equal(saved.state.mode, "song");
});

test("Edit in Music opens Edit on the clip and drops ranges drawn on another clip", () => {
  const { patchDraft, pushClipToEdit } = useAudioMusicStore.getState();
  const first = {
    kind: "clip" as const,
    id: "a",
    name: "first",
    durationS: 20,
  };
  pushClipToEdit(first, "repaint");
  patchDraft("edit", { ranges: [{ start_s: 1, end_s: 2 }] });
  pushClipToEdit(first);
  let state = useAudioMusicStore.getState();
  assert.equal(state.mode, "edit");
  assert.equal(state.edit.action, "repaint");
  assert.equal(state.edit.ranges.length, 1);
  pushClipToEdit(
    { kind: "clip" as const, id: "b", name: "second", durationS: 9 },
    "extend",
  );
  state = useAudioMusicStore.getState();
  assert.equal(state.edit.source?.id, "b");
  assert.equal(state.edit.action, "extend");
  assert.deepEqual(state.edit.ranges, []);
  assert.equal(state.sfx.prompt, "rain");
});

test("an empty change prompt starts from the clip's own description", () => {
  const { patchDraft, pushClipToEdit } = useAudioMusicStore.getState();
  patchDraft("edit", { prompt: "" });
  pushClipToEdit({
    kind: "clip" as const,
    id: "c",
    name: "lofi beat",
    durationS: 30,
  });
  assert.equal(useAudioMusicStore.getState().edit.prompt, "lofi beat");
  patchDraft("edit", { prompt: "brighter" });
  pushClipToEdit({
    kind: "clip" as const,
    id: "d",
    name: "other",
    durationS: 30,
  });
  assert.equal(useAudioMusicStore.getState().edit.prompt, "brighter");
  useAudioMusicStore.getState().setLoadedEditActions(["inpaint"]);
  const saved = JSON.parse(store.get("unsloth_audio_music_v1") ?? "{}");
  assert.equal("loadedEditActions" in saved.state, false);
});

test("another song brings its own words, and Change it does not stay on Make it longer", () => {
  const { patchDraft, pushClipToEdit } = useAudioMusicStore.getState();
  const song = (id: string, name: string) => ({
    kind: "clip" as const,
    id,
    name,
    durationS: 30,
  });
  const edit = () => useAudioMusicStore.getState().edit;
  patchDraft("edit", { prompt: "", action: null });
  pushClipToEdit(song("e", "midnight cumbia"), "extend");
  assert.equal(edit().prompt, "midnight cumbia");
  pushClipToEdit(song("f", "warm piano"), "extend");
  assert.equal(edit().prompt, "warm piano");
  pushClipToEdit(song("g", "rain on tin"));
  assert.equal(edit().action, null);
  patchDraft("edit", { action: "restyle", prompt: "as a waltz" });
  pushClipToEdit(song("h", "sea shanty"));
  assert.equal(edit().action, "restyle");
  assert.equal(edit().prompt, "as a waltz");
});

// A fresh module hydrates an independent store against the same localStorage.
let tab = 0;
async function openMusic() {
  const url = new URL(
    "../src/features/audio/stores/audio-music-store.ts",
    import.meta.url,
  );
  url.searchParams.set("tab", String(++tab));
  const module: typeof import("../src/features/audio/stores/audio-music-store.ts") =
    await import(url.href);
  return module.useAudioMusicStore;
}

async function openSimple() {
  const url = new URL(
    "../src/features/audio/stores/simple-mode.ts",
    import.meta.url,
  );
  url.searchParams.set("tab", String(++tab));
  const module: typeof import("../src/features/audio/stores/simple-mode.ts") =
    await import(url.href);
  return module.useSimpleMode;
}

test("another tab switching to Music keeps Sounds, including a deliberate clear", async () => {
  store.set(
    AUDIO_MUSIC_STORAGE_KEY,
    JSON.stringify({ version: 1, state: { sfx: { prompt: "rain" } } }),
  );
  const first = await openMusic();
  const other = await openMusic();
  first.getState().setMode("sfx");
  first.getState().patchDraft("sfx", { prompt: "thunder" });
  other.getState().setMode("song");
  other.getState().setLoadedEditActions(["repaint"]);
  other.getState().patchDraft("song", { variations: 3 });

  const reopened = (await openMusic()).getState();
  assert.equal(first.getState().mode, "sfx");
  assert.equal(reopened.mode, "song");
  assert.equal(reopened.song.variations, 3);
  assert.deepEqual(reopened.sfx, {
    prompt: "thunder",
    durationS: null,
    variations: 1,
  });

  first.getState().patchDraft("sfx", { prompt: "" });
  other.setState({ mode: "edit" });
  const cleared = (await openMusic()).getState();
  assert.equal(cleared.sfx.prompt, "");
  assert.equal(cleared.song.variations, 3);
});

test("another tab changing jobs or transient state keeps the voice description", async () => {
  const first = await openSimple();
  const other = await openSimple();
  first.getState().setJob("design");
  first.getState().setVoice("warm and soft-spoken");
  other.getState().setJob(null);
  other.setState({ failed: null });

  const reopened = (await openSimple()).getState();
  assert.equal(first.getState().job, "design");
  assert.equal(reopened.job, null);
  assert.equal(reopened.voice, "warm and soft-spoken");

  first.getState().setVoice("");
  reopened.setPick("music", null);
  assert.equal((await openSimple()).getState().voice, "");
});

test("source, action and ranges stay together across tabs and clip changes", async () => {
  const first = await openMusic();
  const clip = { kind: "clip" as const, id: "1", name: "first", durationS: 20 };
  first.getState().pushClipToEdit(clip, "repaint");
  first.getState().patchDraft("edit", { ranges: [{ start_s: 2, end_s: 5 }] });
  const other = await openMusic();
  first
    .getState()
    .pushClipToEdit({ ...clip, id: "2", name: "second" }, "extend");
  other.getState().setMode("song");
  const { edit } = (await openMusic()).getState();
  assert.equal(edit.source?.id, "2");
  assert.equal(edit.action, "extend");
  assert.deepEqual(edit.ranges, []);
});

test("a broken saved record does not interrupt typing", async () => {
  const music = await openMusic();
  store.set(AUDIO_MUSIC_STORAGE_KEY, "{");
  music.getState().patchDraft("sfx", { prompt: "waves" });
  assert.equal((await openMusic()).getState().sfx.prompt, "waves");
});

test("an edit that could not be saved is saved by the next change", async () => {
  const music = await openMusic();
  music.getState().patchDraft("sfx", { prompt: "rain" });
  const simple = await openSimple();
  simple.getState().setVoice("calm");
  const { setItem } = localStorage;
  localStorage.setItem = () => {
    throw new DOMException("full", "QuotaExceededError");
  };
  try {
    assert.throws(() => music.getState().patchDraft("sfx", { prompt: "thunder" }));
    assert.throws(() => simple.getState().setVoice("bright"));
  } finally {
    localStorage.setItem = setItem;
  }
  music.getState().setMode("song");
  simple.getState().setPick("music", null);
  assert.equal((await openMusic()).getState().sfx.prompt, "thunder");
  assert.equal((await openSimple()).getState().voice, "bright");
});
