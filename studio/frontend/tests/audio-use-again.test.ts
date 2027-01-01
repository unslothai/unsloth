// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { songRecipe } from "../src/features/audio/records/record-name.ts";
import { clipRecipe, convertRecipe, editRecipe } from "../src/features/audio/reuse-clip.ts";
import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";

installLocalStorageFake();
registerBundlerResolver();
const { useAudioConvertStore } = await import(
  "../src/features/audio/stores/audio-convert-store.ts"
);
const { useAudioEditStore } = await import(
  "../src/features/audio/stores/audio-edit-store.ts"
);

const LYRICS = "[Verse]\nThe harbour lights are low\n\n[Chorus]\nCarry me home";

test("a song gives back its lyrics, its description and its length", () => {
  assert.deepEqual(
    songRecipe({
      prompt: "Slow cumbia, brass",
      settings: { mode: "song", lyrics: LYRICS, duration_s: 42 },
    }),
    { lyrics: LYRICS, about: "Slow cumbia, brass", durationS: 42 },
  );
  const start = LYRICS.split(/\s+/).join(" ").slice(0, 30);
  assert.deepEqual(
    songRecipe({ prompt: start, settings: { lyrics: LYRICS } }),
    {
      lyrics: LYRICS,
      about: "",
      durationS: null,
    },
  );
  assert.deepEqual(songRecipe({ prompt: "Warm lo-fi piano", settings: {} }), {
    lyrics: "",
    about: "Warm lo-fi piano",
    durationS: null,
  });
  assert.deepEqual(songRecipe({ prompt: LYRICS }), {
    lyrics: LYRICS,
    about: "",
    durationS: null,
  });
});

test("an edited recording comes back with the recording, what it said and what it was to say", () => {
  const edit = useAudioEditStore.getState;
  edit().setSource({ kind: "clip", id: "other", name: "Other", durationS: 3 });
  edit().setTranscript("Something else", "other");
  const clip = {
    prompt: "I love old dogs",
    source_clip_id: "before",
    reference_name: "kettle.wav",
    settings: { mode: "words", original_text: "I like old cats" },
  };
  useAudioEditStore.setState(editRecipe(clip));
  assert.equal(edit().source?.id, "before");
  assert.equal(edit().source?.name, "kettle.wav");
  assert.equal(edit().transcript, "I like old cats");
  assert.equal(edit().transcriptFor, "before");
  assert.equal(edit().edited, "I love old dogs");
  edit().setTranscript("I like cold cats", "before");
  assert.equal(edit().edited, "I love old dogs");

  useAudioEditStore.setState(
    editRecipe({
      ...clip,
      settings: { mode: "delivery", speed: 1.2, pitch_steps: 2 },
    }),
  );
  assert.equal(edit().mode, "delivery");
  assert.deepEqual(edit().delivery, { speed: 1.2, pitchSteps: 2 });
  assert.equal(edit().transcriptFor, null);
  for (const [cut, said, of] of [[undefined, "I love old dogs", "before"], [true, "", null]] as const) {
    useAudioEditStore.setState(editRecipe({ ...clip, settings: { ...clip.settings, process: { effect: "warm" }, cut } }));
    assert.deepEqual([edit().transcript, edit().transcriptFor], [said, of]);
  }
  useAudioEditStore.setState(editRecipe({ prompt: "Hello", settings: {} }));
  assert.equal(edit().source?.id, "before");
  assert.equal(edit().edited, "Hello");
});

test("a changed voice comes back as high and in the way it was made", () => {
  const convert = useAudioConvertStore.getState;
  convert().setPitch(7);
  const again = (settings: Record<string, unknown>) => {
    useAudioConvertStore.setState(convertRecipe({ settings }));
    const { mode, pitch, pitchAuto } = convert();
    return { mode, pitch, pitchAuto };
  };
  assert.deepEqual(again({}), { mode: "speech", pitch: 7, pitchAuto: true });
  assert.deepEqual(again({ mode: "singing", pitch: -3, pitch_auto: false }), {
    mode: "singing",
    pitch: -3,
    pitchAuto: false,
  });
  assert.deepEqual(again({ mode: "speech", pitch: null, pitch_auto: true }), {
    mode: "speech",
    pitch: 0,
    pitchAuto: true,
  });
});

test("an older speech clip keeps the ready-made voice that it was made with", () => {
  const builtin = (settings: Record<string, unknown>, option: string | null = "voice") =>
    clipRecipe({ settings: { seed: 7, ...settings } }, option)?.voice;
  const dave = { source: "builtin", voiceId: null, builtin: "dave" };
  assert.deepEqual(builtin({ options: { voice_id: "dave", emotion: "happy" } }), dave);
  assert.deepEqual(builtin({ options: { speaker: "dave" } }), dave);
  assert.deepEqual(builtin({ voice: "dave", options: { voice: "dave" } }), dave);
  assert.equal(builtin({ options: { voice: "emily", voice_id: "dave" } })?.builtin, "emily");
  assert.equal(builtin({ options: { voice_id: "dave" } }, null)?.builtin, null);
  assert.equal(builtin({ options: { emotion: "happy" } })?.builtin, null);
  assert.deepEqual(
    clipRecipe({ voice_id: "mine", settings: { options: { voice_id: "dave" } } }, "voice")?.voice,
    { source: "saved", voiceId: "mine", builtin: null },
  );
});

test("history replacements offer one Undo for unsaved words, including equal words on another recording", async () => {
  const { audioPage } = await import("./helpers/audio-page.ts");
  const page = await audioPage();
  const edit = page.edits.getState;
  const step = (id: string, clip: object) =>
    page.act(() => page.find("SimplePage")[0].props.page.steps({}, clip)
      .find((one: { id: string }) => one.id === id).run());
  const first = { id: "a", prompt: "Monday", model: "m", workflow: "speak", duration_s: 4 };
  const second = { ...first, id: "b", prompt: "Tuesday" };
  const saved = {
    ...first, id: "c", workflow: "edit", source_clip_id: "b",
    settings: { original_text: "Tuesday" }, prompt: "Wednesday",
  };
  const draft = () => [edit().source?.id, edit().transcript, edit().transcriptFor, edit().edited];
  const undo = async () => {
    const action = page.world.actions.pop();
    assert.equal(action?.label, "Undo");
    await page.act(() => action?.onClick());
  };
  await step("word", first);
  edit().setEdited("Tuesday");
  await step("word", first);
  assert.deepEqual(draft(), ["a", "Monday", "a", "Tuesday"]);
  assert.equal(page.world.actions.length, 0);
  await step("word", second);
  assert.deepEqual(draft(), ["b", "Tuesday", "b", "Tuesday"]);
  await undo();
  assert.deepEqual(draft(), ["a", "Monday", "a", "Tuesday"]);
  await step("again", saved);
  assert.deepEqual(draft(), ["b", "Tuesday", "b", "Wednesday"]);
  await undo();
  assert.deepEqual(draft(), ["a", "Monday", "a", "Tuesday"]);
  await step("again", saved);
  const old = page.world.actions.pop();
  await step("word", first);
  assert.equal(page.world.actions.length, 0);
  await page.act(() => old?.onClick());
  assert.deepEqual(draft(), ["a", "Monday", "a", "Monday"]);
});

test("sending a transcript to Edit replaces an unfinished correction and lets Undo restore it", async () => {
  const { audioPage } = await import("./helpers/audio-page.ts");
  const page = await audioPage();
  const edit = page.edits.getState;
  edit().setSource({ kind: "clip", id: "a", name: "First", durationS: 4 });
  edit().setTranscript("Monday", "a");
  edit().setEdited("Tuesday");
  await page.tool("transcribe");
  const send = page.find("TranscribePage")[0].props.sendHandlersFor({
    text: " Wednesday ",
    source: { kind: "input", id: "b", name: "Second" },
    duration: 4,
  });
  await page.act(send.edit);
  const draft = () => [edit().source.id, edit().transcript, edit().transcriptFor, edit().edited];
  assert.deepEqual(draft(), ["b", "Wednesday", "b", "Wednesday"]);
  await page.act(() => page.world.actions.pop()?.onClick());
  assert.deepEqual(draft(), ["a", "Monday", "a", "Tuesday"]);
});

test("sending the same recording to Edit again keeps the Undo of the correction it replaced", async () => {
  const { audioPage } = await import("./helpers/audio-page.ts");
  const page = await audioPage();
  const edit = page.edits.getState;
  const step = (id: string, clip: object) =>
    page.act(() => page.find("SimplePage")[0].props.page.steps({}, clip)
      .find((one: { id: string }) => one.id === id).run());
  const first = { id: "a", prompt: "Monday", model: "m", workflow: "speak", duration_s: 4 };
  const second = { ...first, id: "b", prompt: "Friday" };
  const saved = {
    ...first, id: "c", workflow: "edit", source_clip_id: "b",
    settings: { original_text: "Friday" }, prompt: "Sunday",
  };
  for (const [id, clip] of [["word", second], ["again", saved]] as const) {
    await step("word", first);
    edit().setEdited("Tuesday");
    page.world.actions.length = 0;
    await step(id, clip);
    await step(id, clip);
    assert.equal(page.world.actions.length, 1, id);
    await page.act(() => page.world.actions.pop()?.onClick());
    assert.deepEqual([edit().source?.id, edit().edited], ["a", "Tuesday"], id);
  }
});

test("history restores a manually typed original without treating a reused recipe as typing", async () => {
  const { audioPage } = await import("./helpers/audio-page.ts");
  const page = await audioPage();
  const edit = page.edits.getState;
  const step = (id: string, clip: object) =>
    page.act(() => page.find("SimplePage")[0].props.page.steps({}, clip)
      .find((one: { id: string }) => one.id === id).run());
  const first = { id: "a", prompt: "Monday", model: "m", workflow: "speak", duration_s: 4 };
  const saved = {
    ...first, id: "c", workflow: "edit", source_clip_id: "b",
    settings: { original_text: "Tuesday" }, prompt: "Wednesday",
  };
  await step("word", first);
  edit().setTranscript("Friday", "a", "manual");
  await step("word", first);
  assert.equal(edit().transcript, "Friday");
  assert.equal(page.world.actions.length, 0);
  await step("again", saved);
  assert.equal(edit().transcript, "Tuesday");
  const undo = page.world.actions.pop();
  assert.equal(undo?.label, "Undo");
  await page.act(() => undo?.onClick());
  assert.deepEqual([edit().source.id, edit().transcript, edit().edited], ["a", "Friday", "Friday"]);
  await step("again", saved);
  page.world.actions.pop();
  await step("word", first);
  assert.equal(page.world.actions.length, 0);
});

test("history offers no Undo for words whose recording was removed", async () => {
  const { audioPage } = await import("./helpers/audio-page.ts");
  const page = await audioPage();
  const edit = page.edits.getState;
  const again = () =>
    page.act(() => page.find("SimplePage")[0].props.page.steps({}, {
      id: "c", workflow: "edit", source_clip_id: "b", duration_s: 4, model: "m",
      settings: { original_text: "Tuesday" }, prompt: "Wednesday",
    }).find((one: { id: string }) => one.id === "again").run());
  for (const removed of [false, true]) {
    edit().setSource({ kind: "clip", id: "a", name: "A", durationS: 4 });
    edit().setTranscript("Friday", "a", "manual");
    if (removed) edit().setSource(null);
    await again();
    assert.equal(edit().transcript, "Tuesday");
    assert.equal(page.world.actions.length, removed ? 0 : 1);
    page.world.actions.splice(0);
  }
});
