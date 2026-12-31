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

const KEY = "unsloth_audio_edit_v1";
const SAVED = {
  source: { kind: "input" as const, id: "in1", name: "take.wav", durationS: 4.7 },
  transcript: "wasn't a human voice.",
  transcriptFor: "in1",
  edited: "wasn't a robot voice.",
  editedTouched: true,
  mode: "delivery" as const,
  delivery: { speed: 1.5, pitchSteps: 2 },
};
store.set(KEY, JSON.stringify({ state: SAVED, version: 1 }));
store.set(
  "unsloth_audio_clone_v1",
  JSON.stringify({ state: { text: "Clone draft." }, version: 2 }),
);

const { AUDIO_EDIT_STORAGE_KEY, replaceEditDraft, useAudioEditStore } = await import(
  "../src/features/audio/stores/audio-edit-store.ts"
);
const { useAudioCloneStore } = await import(
  "../src/features/audio/stores/audio-clone-store.ts"
);
const state = () => useAudioEditStore.getState();

test("the edit draft comes back after a reload", () => {
  assert.equal(AUDIO_EDIT_STORAGE_KEY, KEY);
  for (const [key, value] of Object.entries(SAVED)) {
    assert.deepEqual(state()[key as keyof typeof SAVED], value, key);
  }
});

test("② follows ① until the user types in it", () => {
  const draft = () => [state().edited, state().transcriptFor];
  useAudioEditStore.setState({
    edited: state().transcript,
    editedTouched: false,
  });
  assert.deepEqual(draft(), ["wasn't a human voice.", "in1"]);
  state().setTranscript("It was a fine day.", "in2");
  assert.deepEqual(draft(), ["It was a fine day.", "in2"]);
  state().setEdited("It was a rainy day.");
  state().setTranscript("It was a fine day!");
  assert.deepEqual(draft(), ["It was a rainy day.", "in2"]);
  state().setTranscript("A newer saved transcript.", "in2");
  assert.deepEqual(
    [state().transcript, ...draft()],
    ["A newer saved transcript.", "It was a rainy day.", "in2"],
  );
  state().setDelivery({ pitchSteps: 4 });
  assert.deepEqual(state().delivery, { speed: 1.5, pitchSteps: 4 });
  const { state: saved, version } = JSON.parse(store.get(KEY) ?? "{}");
  assert.deepEqual(
    [version, saved.edited, saved.editedTouched],
    [1, "It was a rainy day.", true],
  );
});

test("editing never touches Clone's draft", () => {
  state().setEdited("Something else.");
  state().setSource(null);
  assert.equal(useAudioCloneStore.getState().text, "Clone draft.");
});

test("Undo restores the whole persisted draft even after automatic transcription", () => {
  useAudioEditStore.setState(SAVED);
  replaceEditDraft(() => {
    state().setSource({ kind: "clip", id: "next", name: "Other", durationS: 3 });
    useAudioEditStore.setState({ editedTouched: false });
    state().setTranscript("", null);
    state().setMode("words");
    state().setDelivery({ speed: 1 });
  });
  const undo = state().undo;
  assert.ok(undo);
  state().setTranscript("Arrived later", "next", "automatic");
  assert.equal(state().edited, "Arrived later");
  undo();
  const persisted = JSON.parse(store.get(KEY) ?? "{}").state;
  for (const [key, value] of Object.entries(SAVED)) {
    assert.deepEqual(persisted[key], value, key);
  }
  assert.equal(state().undo, null);
  assert.ok(!("undo" in persisted));
});

test("new user input invalidates Undo even if the new words are reverted", () => {
  for (const change of [
    () => { state().setEdited("Later"); state().setEdited("Replacement"); },
    () => state().setMode("delivery"),
    () => state().setDelivery({ pitchSteps: 3 }),
    () => state().setTranscript("A correction", "next"),
    () => state().setSource(null),
  ]) {
    state().setEdited("Draft");
    replaceEditDraft(() => state().setEdited("Replacement"));
    const undo = state().undo;
    assert.ok(undo);
    change();
    assert.equal(state().undo, null);
    undo();
    assert.equal(state().edited, "Replacement");
  }
});

test("unchanged or blank text does not need Undo", () => {
  state().setTranscript("Original", "next");
  for (const text of ["Original", "   "]) {
    state().setEdited(text);
    replaceEditDraft(() => state().setEdited("Replacement"));
    assert.equal(state().undo, null);
  }
});

test("a typed original is recoverable even when the second box follows it", () => {
  useAudioEditStore.setState({ ...SAVED, editedTouched: false });
  state().setTranscript("I wrote this.", "in1", "manual");
  const persisted = () => JSON.parse(store.get(KEY) ?? "{}").state;
  const before = persisted();
  assert.equal(before.edited, before.transcript);
  replaceEditDraft(() => state().setTranscript("Imported", "in1"));
  assert.ok(state().undo);
  state().undo?.();
  assert.deepEqual(persisted(), before);
  assert.equal(persisted().transcriptTouched, true);

  state().setEdited("Edited");
  replaceEditDraft(() => state().setTranscript("Another original", "in1"));
  const undo = state().undo;
  assert.ok(undo);
  state().setTranscript("New typing", "in1", "manual");
  undo();
  assert.equal(state().transcript, "New typing");
  assert.equal(state().edited, "Edited");
});

test("automatic, imported and blank originals do not offer Undo", () => {
  useAudioEditStore.setState({ ...SAVED, editedTouched: false });
  for (const origin of ["automatic", undefined, "manual"] as const) {
    state().setTranscript(origin === "manual" ? "  " : "From a clip", "in1", origin);
    replaceEditDraft(() => state().setTranscript("Another clip", "in2"));
    assert.equal(state().undo, null);
  }
});
