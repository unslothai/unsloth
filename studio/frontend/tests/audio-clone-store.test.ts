// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  installLocalStorageFake,
  readSrc,
  registerBundlerResolver,
} from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { handler } from "./helpers/page-code.ts";

const { store } = installLocalStorageFake();
registerBundlerResolver();

const SAVED = {
  state: {
    reference: { kind: "voice", id: "v1", name: "Narrator", durationS: 6 },
    referenceText: "Hello there.",
    text: "Read this.",
    language: "English",
    toolValues: { "m:clone:qwen3-timbre": { timbreOnly: true } },
  },
  version: 1,
};
const KEY = "unsloth_audio_clone_v1";
const CREATE = "unsloth_last_prompt:audio";
store.set(KEY, JSON.stringify(SAVED));

const { useAudioCloneStore, withoutCopiedVoices } = await import(
  "../src/features/audio/stores/audio-clone-store.ts"
);
const { toolValueKey } = await import("../src/features/audio/tools/select.ts");

test("the draft of an older build comes back, with its text in Create", () => {
  const state = useAudioCloneStore.getState();
  assert.deepEqual(state.reference, SAVED.state.reference);
  assert.equal(state.referenceText, "Hello there.");
  assert.equal(state.language, "English");
  assert.deepEqual(state.toolValues["m:clone:qwen3-timbre"], {
    timbreOnly: true,
  });
  assert.equal(state.text, "");
  assert.equal(store.get(CREATE), "Read this.");
});

test("its text moves once, and never over something written in Create", () => {
  const load = (version: number) => {
    store.set(KEY, JSON.stringify({ ...SAVED, version }));
    void useAudioCloneStore.persist.rehydrate();
    return useAudioCloneStore.getState().text;
  };
  store.set(CREATE, "Mine");
  assert.equal(load(1), "Read this.");
  assert.equal(store.get(CREATE), "Mine");
  store.delete(CREATE);
  assert.equal(load(2), "Read this.");
  assert.equal(store.get(CREATE), undefined);
});

test("edits are written through, actions are not", () => {
  const state = useAudioCloneStore.getState();
  state.setText("New line.");
  state.setReference({
    kind: "input",
    id: "abc",
    name: "take.webm",
    durationS: 4,
    expiresAt: "2026-10-04T00:00:00Z",
  });
  const saved = JSON.parse(store.get(KEY) ?? "{}");
  assert.equal(saved.state.text, "New line.");
  assert.equal(saved.state.reference.id, "abc");
  assert.deepEqual(Object.keys(saved.state).sort(), [
    "language",
    "reference",
    "referenceText",
    "text",
    "toolValues",
  ]);
});

test("tool values are kept per model, page and panel", () => {
  const state = useAudioCloneStore.getState();
  state.setToolValue(toolValueKey("a/one", "clone", "index-emotion"), {
    mode: "mixer",
  });
  state.setToolValue(toolValueKey("b/two", "clone", "index-emotion"), {
    mode: "text",
  });
  state.setToolValue(toolValueKey("a/one", "speak", "speak-voice"), {
    source: "saved",
    voiceId: "v",
  });
  const values = useAudioCloneStore.getState().toolValues;
  assert.deepEqual(values["a/one:clone:index-emotion"], { mode: "mixer" });
  assert.deepEqual(values["b/two:clone:index-emotion"], { mode: "text" });
  assert.deepEqual(values["a/one:speak:speak-voice"], {
    source: "saved",
    voiceId: "v",
  });
});

test("tool values stay bounded, oldest first", () => {
  const state = useAudioCloneStore.getState();
  for (let i = 0; i < 260; i += 1) state.setToolValue(`m${i}:clone:p`, i);
  const keys = Object.keys(useAudioCloneStore.getState().toolValues);
  assert.equal(keys.length, 200);
  assert.equal(keys.at(-1), "m259:clone:p");
  assert.ok(!keys.includes("m0:clone:p"));
});

test("a transcript lands only on the clip it was made from, and stays with it", () => {
  const state = useAudioCloneStore.getState();
  const a = { kind: "input" as const, id: "a", name: "a.wav", durationS: 3 };
  const b = { kind: "input" as const, id: "b", name: "b.wav", durationS: 3 };
  state.setReference(a);
  state.setReferenceText("");
  useAudioCloneStore.getState().applyTranscript(b, "stale words");
  assert.equal(useAudioCloneStore.getState().referenceText, "");
  useAudioCloneStore.getState().applyTranscript(a, "clip a words");
  const after = useAudioCloneStore.getState();
  assert.equal(after.referenceText, "clip a words");
  assert.equal(after.reference?.transcript, "clip a words");
});

test("another clip never keeps the last one's words, heard or typed", () => {
  const a = {
    kind: "input" as const,
    id: "a2",
    name: "a.wav",
    durationS: 3,
    transcript: "clip a words",
  };
  const b = {
    kind: "input" as const,
    id: "b2",
    name: "b.wav",
    durationS: 3,
    transcript: "clip b words",
  };
  const store = () => useAudioCloneStore.getState();
  store().setReferenceText("");
  store().adoptReference(a);
  assert.equal(store().referenceText, "clip a words");
  store().adoptReference(null);
  store().adoptReference(b);
  assert.equal(store().referenceText, "clip b words");
  store().setReferenceText("my own words");
  store().adoptReference(b);
  assert.equal(store().referenceText, "my own words");
  store().adoptReference(a);
  assert.equal(store().referenceText, "clip a words");
  store().setReferenceText("my own words");
  store().adoptReference(null);
  assert.equal(store().referenceText, "");
});

test("Add it again under Generate drops the expired clip's transcript too", () => {
  const a = {
    kind: "input" as const,
    id: "a3",
    name: "a.wav",
    durationS: 3,
    transcript: null,
  };
  const b = {
    kind: "input" as const,
    id: "b3",
    name: "b.wav",
    durationS: 3,
    transcript: null,
  };
  const store = () => useAudioCloneStore.getState();
  store().setReferenceText("");
  store().adoptReference(a);
  store().applyTranscript(a, "clip a words");
  const generation = readFileSync(
    new URL(
      "../src/features/audio/hooks/use-clone-generation.ts",
      import.meta.url,
    ),
    "utf8",
  );
  const action = generation.slice(generation.indexOf('"reference-expired": ['));
  assert.match(
    action.slice(0, 400),
    /getState\(\)\.adoptReference\(null\);\s*referenceHandle\.current\?\.browse\(\);/,
  );
  store().adoptReference(null);
  store().adoptReference(b);
  assert.equal(store().referenceText, "");
});

test("a failed voice deletion puts back only that voice", () => {
  const src = readSrc("features/audio/stores/audio-voices-store.ts");
  const body = src.slice(src.indexOf("remove: async (id) => {"));
  const handler = body.slice(0, body.indexOf("\n  },"));
  assert.doesNotMatch(handler, /set\(\{ voices: before \}\)/);
  assert.match(handler, /voices\.splice\(Math\.min\(index, voices\.length\), 0, failed\)/);
});

test("a failed voice rename puts back only that voice", () => {
  const src = readSrc("features/audio/stores/audio-voices-store.ts");
  const body = src.slice(src.indexOf("rename: async (id, patch) => {"));
  const handler = body.slice(0, body.indexOf("\n  },"));
  assert.doesNotMatch(handler, /set\(\{ voices: before \}\)/);
  assert.match(handler, /voice\.id === id \? previous : voice/);
});

test("a voice list fetched across a save, rename or delete is fetched again", () => {
  const src = readSrc("features/audio/stores/audio-voices-store.ts");
  assert.match(src, /for \(;;\) \{\s*const started = mutations;\s*const voices = await listVoices\(\);\s*if \(started === mutations\) \{/);
  for (const call of ["createVoice\\(request\\)", "updateVoice\\(id, patch\\)", "deleteVoice\\(id\\)"]) {
    assert.match(src, new RegExp(`await ${call};\\s*mutations \\+= 1;`), call);
  }
});

test("a reference longer than the 30 s cut brings no transcript, since only 30 s is sent", () => {
  const store = () => useAudioCloneStore.getState();
  store().adoptReference(null);
  store().setReferenceText("");
  store().adoptReference({
    kind: "clip" as const,
    id: "long",
    name: "A long story.",
    durationS: 45,
    transcript: "A long story.",
  });
  assert.equal(store().referenceText, "");
  store().adoptReference({
    kind: "clip" as const,
    id: "short",
    name: "Hi.",
    durationS: 4,
    transcript: "Hi.",
  });
  assert.equal(store().referenceText, "Hi.");
});

test("a transcript sent with its recording replaces words typed for it before", () => {
  const store = () => useAudioCloneStore.getState();
  const sent = {
    kind: "clip" as const,
    id: "sent1",
    name: "take.wav",
    durationS: 3,
    transcript: "the sent words",
  };
  store().adoptReference(sent);
  store().setReferenceText("typed for it before");
  store().adoptReference(sent);
  assert.equal(store().referenceText, "typed for it before");
  store().applyTranscript(sent, "the sent words");
  assert.equal(store().referenceText, "the sent words");
});

test("a sent transcript of a recording over 30 s leaves Clone's text blank", async () => {
  const { referenceTranscript } = await import(
    "../src/features/audio/stores/audio-clone-store.ts"
  );
  const store = () => useAudioCloneStore.getState();
  const long = {
    kind: "clip" as const,
    id: "long1",
    name: "talk.wav",
    durationS: 45,
    transcript: "forty five seconds of words",
  };
  store().setReferenceText("typed for the old clip");
  store().adoptReference(long);
  store().applyTranscript(long, referenceTranscript(long));
  assert.equal(store().referenceText, "");
});

test("a copied voice is not where the next visit starts", () => {
  const saved = { source: "saved", voiceId: "w", builtin: null };
  const own = { source: "builtin", voiceId: null, builtin: "eve" };
  assert.deepEqual(
    withoutCopiedVoices({ "a:speak:speak-voice": saved, "b:speak:speak-voice": own, "a:speak:other": saved }),
    { "b:speak:speak-voice": own, "a:speak:other": saved },
  );
});

test("Say something new empties the Clone box, and Undo brings the script back", () => {
  const undo: (() => void)[] = [];
  const { replaceText } = loadWithStubs<{ replaceText: unknown }>(new URL("../src/features/audio/replace-text.ts", import.meta.url), {
    "@/lib/toast": { toast: (_said: string, { action }: { action: { onClick: () => void } }) => undo.push(action.onClick) },
  });
  const sayMore = handler<(clip: object) => void>("features/audio/audio-page.tsx", "handleSayMore", {
    runBusy: () => false,
    transitionWorkflow: () => true,
    useAudioCloneStore,
    replaceText,
    clipWorkflow: () => "clone",
    clipReference: () => ({ kind: "input", id: "museum", name: "museum.wav", durationS: 4, transcript: "Museum closing time" }),
    arrive: () => {},
    focusText: () => {},
  });
  const box = () => useAudioCloneStore.getState().text;
  const draft = "Please take your seats.\nWe leave in ten minutes.";
  useAudioCloneStore.getState().setText(draft);
  sayMore({});
  assert.equal(box(), "");
  assert.equal(useAudioCloneStore.getState().reference?.id, "museum");
  undo.pop()!();
  assert.equal(box(), draft);

  useAudioCloneStore.getState().setText("");
  sayMore({});
  assert.equal(undo.length, 0, "an empty box has nothing to undo");
});
