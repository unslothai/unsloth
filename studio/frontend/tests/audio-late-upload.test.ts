// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { AudioSourceSelection } from "../src/features/audio/audio-run-request.ts";
import type { AudioSourceStatus } from "../src/features/audio/hooks/audio-source-state.ts";
import type { useAudioSource } from "../src/features/audio/hooks/use-audio-source.ts";
import { jsxRuntime, open, react, zustandCreate } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const sourceState = await import("../src/features/audio/hooks/audio-source-state.ts");

type Source = ReturnType<typeof useAudioSource>;

const uploads: { name: string; land: () => void; fail: () => void }[] = [];
const asked: string[] = [];
let alive = true;
let session = 0;
const { useAudioSource: use } = loadWithStubs<{
  useAudioSource: (host: unknown) => Source;
}>(
  new URL("../src/features/audio/hooks/use-audio-source.ts", import.meta.url),
  loose(
    {
      react: {
        ...react,
        useReducer: (
          reduce: (state: unknown, action: unknown) => unknown,
          init: unknown,
        ) => {
          const [state, set] = react.useState(init);
          return [
            state,
            (action: unknown) => set((now: unknown) => reduce(now, action)),
          ];
        },
      },
      "@/features/auth": {
        ensureAuthSessionMark: () => session,
        getAuthSessionMark: () => session,
      },
      "@/features/settings": { loadUploadLimitSettings: async () => ({}) },
      "../api": {
        uploadAudioInput: (_file: unknown, name: string) =>
          new Promise((resolve, reject) =>
            uploads.push({
              name,
              fail: () => reject(new Error("Upload failed")),
              land: () => resolve({ id: name, name, url: name, duration_s: 1 }),
            }),
          ),
        audioFileAlive: async (url: string) => {
          asked.push(url);
          return alive;
        },
      },
    },
    true,
  ),
  { relativePassthrough: true },
);

function tool(box: string) {
  const kept: { value: AudioSourceSelection | null } = { value: null };
  const draw = async () => {
    let source = {} as Source;
    const view = open(() => {
      source = use({
        value: kept.value,
        onChange: (next: AudioSourceSelection | null) => {
          kept.value = next;
        },
        keep: true,
        box,
      });
      return null;
    });
    await view.settle();
    const add = async (name: string) => {
      void source.pickFile(new File(["x"], name));
      await view.settle();
    };
    return {
      add,
      close: view.close,
      settle: view.settle,
      phase: () => source.status.phase,
      status: () => source.status,
    };
  };
  return { kept, draw };
}
const land = async (name: string) => {
  uploads.find((upload) => upload.name === name)?.land();
  await new Promise((done) => setImmediate(done));
};

test("an upload goes on while another tool is open", async () => {
  const { kept, draw } = tool("one");
  const first = await draw();
  await first.add("a.wav");
  first.close();
  await land("a.wav");
  assert.equal(kept.value?.id, "a.wav");
});

test("signing out during the file limit check stops the upload before it starts", async () => {
  const view = await tool("limits").draw();
  const adding = view.add("pending.wav");
  session++;
  await adding;
  view.close();
  assert.ok(!uploads.some(({ name }) => name === "pending.wav"));
});

test("it gives way to a recording that was added meanwhile", async () => {
  const { kept, draw } = tool("two");
  const elsewhere = tool("three");
  const other = await elsewhere.draw();
  await other.add("other.wav");
  other.close();
  const first = await draw();
  await first.add("slow.wav");
  first.close();
  const again = await draw();
  await again.add("quick.wav");
  await land("quick.wav");
  await again.settle();
  assert.equal(kept.value?.id, "quick.wav");
  assert.equal(again.phase(), "ready");
  await land("slow.wav");
  assert.equal(kept.value?.id, "quick.wav");
  await land("other.wav");
  assert.equal(elsewhere.kept.value?.id, "other.wav");
});

test("it gives way to a clip that was sent to the tool meanwhile", async () => {
  const { kept, draw } = tool("four");
  const first = await draw();
  await first.add("late.wav");
  first.close();
  kept.value = { kind: "clip", id: "song", name: "Song", durationS: 9 };
  await draw();
  await land("late.wav");
  assert.equal(kept.value?.id, "song");
});

test("a chosen recording is looked for once, and one that is gone says so", async () => {
  const clip = { kind: "clip", id: "c/1", name: "Song", durationS: 9 } as const;
  const { kept, draw } = tool("five");
  kept.value = clip;
  asked.length = 0;
  const there = await draw();
  assert.equal(there.phase(), "ready");
  await there.settle();
  assert.deepEqual(asked, ["/api/inference/audio/gallery/c%2F1/file"]);
  await there.add("new.wav");
  await land("new.wav");
  await there.settle();
  assert.deepEqual([kept.value.id, there.phase(), asked.length], ["new.wav", "ready", 1]);
  there.close();

  alive = false;
  kept.value = clip;
  assert.deepEqual((await draw()).status(), {
    phase: "error",
    message: "This clip was deleted. Pick another one.",
    gone: true,
  });
  kept.value = { ...clip, kind: "voice" };
  assert.deepEqual((await draw()).status(), {
    phase: "error",
    message: "This saved voice was deleted. Pick another one.",
    gone: true,
  });
  kept.value = { ...clip, kind: "input" };
  assert.equal((await draw()).phase(), "expired");
  alive = true;
});

test("leaving Transcribe keeps the upload unless a newer source takes its place", async () => {
  const store = zustandCreate(() => ({ source: null }));
  const { TranscribePage } = loadWithStubs<{ TranscribePage: Parameters<typeof open>[0] }>(
    new URL("../src/features/audio/pages/transcribe-page.tsx", import.meta.url),
    loose({
      react,
      "react/jsx-runtime": jsxRuntime,
      "../hooks/use-audio-source": { useAudioSource: use },
      "../stores/audio-transcribe-store": { useAudioTranscribeStore: store },
    }),
  );
  const leave = async (name: string) => {
    const view = open(TranscribePage, () => ({
      active: true,
      busy: null,
      switches: { sourceHint: "" },
      onSourceStatusChange() {},
      sendHandlersFor() {},
      transcription: {
        live: { phase: "off", stop() {}, clearError() {} },
        transcriptDetails: {},
        confirmTranscriptReplacement: () => true,
        clearTranscript() {},
        setTranscriptionStartedAt() {},
      },
    }));
    await view.settle();
    view.find("input", { type: "file" })[0].props.onChange({
      target: { files: [new File(["x"], name)] },
    });
    await view.settle();
    assert.equal(view.find("Adding").length, 1);
    view.close();
  };
  await leave("interview.wav");
  await land("interview.wav");
  assert.equal(store.getState().source?.id, "interview.wav");
  await leave("older.wav");
  await leave("newer.wav");
  await land("older.wav");
  assert.equal(store.getState().source, null);
  store.setState({ source: { kind: "input", id: "recording" } });
  await land("newer.wav");
  assert.equal(store.getState().source.id, "recording");
  await leave("last.wav");
  session++;
  await land("last.wav");
  assert.equal(store.getState().source, null);
});

async function transcribePage(source: AudioSourceSelection) {
  const store = zustandCreate(() => ({ source }));
  const statuses: AudioSourceStatus[] = [];
  const { TranscribePage } = loadWithStubs<{ TranscribePage: Parameters<typeof open>[0] }>(
    new URL("../src/features/audio/pages/transcribe-page.tsx", import.meta.url),
    loose({
      react,
      "react/jsx-runtime": jsxRuntime,
      "../hooks/audio-source-state": sourceState,
      "../hooks/use-audio-source": { useAudioSource: use },
      "../stores/audio-transcribe-store": { useAudioTranscribeStore: store },
    }),
  );
  let startedAt: number | null = null;
  const view = open(TranscribePage, () => ({
    active: true,
    busy: null,
    switches: { sourceHint: "" },
    onSourceStatusChange: (status: AudioSourceStatus) => void statuses.push(status),
    sendHandlersFor() {},
    transcription: {
      live: { phase: "off", stop() {}, clearError() {} },
      transcriptDetails: {},
      transcriptionStartedAt: startedAt,
      transcriptionFinishedAt: null,
      confirmTranscriptReplacement: () => true,
      clearTranscript() {},
      setTranscriptionStartedAt() {},
    },
  }));
  await view.settle();
  return {
    store,
    view,
    status: () => statuses.at(-1),
    add: async (file: File) => {
      view.find("input", { type: "file" })[0].props.onChange({ target: { files: [file] } });
      await view.settle();
    },
    run: async () => {
      startedAt = 1;
      store.setState({});
      await view.settle();
    },
    ways: () =>
      [...view.find("AddButton").map(({ props }) => props.label), ...view.find("PickSound").map(() => "library")],
  };
}
const oldClip = { kind: "clip", id: "old", name: "Old", durationS: 9 } as const;

test("Transcribe says that a picked clip was deleted, and offers the library again", async () => {
  alive = false;
  const { view, ways, status } = await transcribePage(oldClip);
  alive = true;
  assert.equal(view.find("Chosen").length, 0);
  assert.equal(view.find("AddHere")[0].props.problem, "This clip was deleted. Pick another one.");
  assert.deepEqual(ways(), ["Add a file", "library"]);
  assert.equal(sourceState.sourceLost(status()!), true);
  view.close();
});

test("a file Transcribe refuses says why and leaves the old one in place", async () => {
  const { view, store, add, ways, status, run } = await transcribePage(oldClip);
  const said = () => view.find("Chosen")[0].props.problem ?? null;
  assert.equal(said(), null);
  for (const [file, reason] of [
    [new File([], "empty.wav"), /empty/],
    [new File(["x"], "a.png", { type: "image/png" }), /not an audio file/],
  ] as const) {
    await add(file);
    assert.match(said(), reason);
    assert.equal(store.getState().source, oldClip);
    assert.equal(sourceState.sourceLost(status()!), false);
    assert.deepEqual(ways(), ["Use another file"]);
  }
  await run();
  assert.equal(said(), null);
  view.close();
});

test("a refused file does not make a deleted clip usable again", async () => {
  alive = false;
  const { view, add, status } = await transcribePage(oldClip);
  await add(new File([], "empty.wav"));
  alive = true;
  assert.equal(view.find("Chosen").length, 0);
  assert.match(view.find("AddHere")[0].props.problem, /empty/);
  assert.equal(sourceState.sourceLost(status()!), true);
  view.close();
});

async function editBox() {
  const { audioPage } = await import("./helpers/audio-page.ts");
  const page = await audioPage();
  const edit = page.edits.getState;
  let source = {} as Source;
  let onChange: (next: AudioSourceSelection | null) => void = () => {};
  const { EditBox } = loadWithStubs<{ EditBox: Parameters<typeof open>[0] }>(
    new URL("../src/features/audio/simple/tool-boxes.tsx", import.meta.url),
    loose({
      react,
      "react/jsx-runtime": jsxRuntime,
      "../stores/audio-edit-store": page.audio("stores/audio-edit-store.ts"),
      "../hooks/use-edit-generation": page.audio("hooks/use-edit-generation.ts"),
      "./source-box": {
        SourceBox: (props: { onChange: (next: AudioSourceSelection | null) => void }) => {
          onChange = props.onChange;
          source = use({ ...props, box: "edit" });
          return null;
        },
      },
    }),
  );
  const view = open(EditBox, () => ({
    edit: { ...edit(), transcriber: {} },
    listener: {},
    onFixing() {},
  }));
  const add = async (name: string) => {
    void source.pickFile(new File(["x"], name));
    await view.settle();
    assert.equal(edit().source, null);
    assert.equal(edit().undo, null);
  };
  const clear = () => source.clear();
  const pick = async (next: AudioSourceSelection) => {
    source.dismissError();
    onChange(next);
    await view.settle();
  };
  return { page, edit, view, add, clear, pick };
}

test("only a successful Edit upload replaces the user's words and offers Undo", async () => {
  const { page, edit, view, add, clear } = await editBox();
  for (const corrected of [false, true]) {
    const name = corrected ? "both.wav" : "original.wav";
    page.edits.setState({ source: oldClip, transcript: "", editedTouched: false });
    await view.settle();
    view.find("WriteField")[0].props.onChange("Tuesday");
    if (corrected) edit().setEdited("Friday");
    await add(name);
    await land(name);
    await view.settle();
    assert.deepEqual([edit().source.id, edit().transcript, edit().edited], [name, "", ""]);
    assert.ok(edit().undo);
    edit().undo();
    assert.deepEqual(
      [edit().source, edit().transcriptFor, edit().transcript, edit().edited],
      [oldClip, oldClip.id, "Tuesday", corrected ? "Friday" : "Tuesday"],
    );
  }
  page.edits.setState({
    source: { ...oldClip, kind: "input", id: "same.wav" },
    transcriptFor: "same.wav",
  });
  await add("same.wav");
  await land("same.wav");
  assert.deepEqual([edit().transcript, edit().edited, edit().undo], ["Tuesday", "Friday", null]);
  page.edits.setState({ source: oldClip, transcriptFor: oldClip.id });
  await add("failed.wav");
  uploads.find(({ name }) => name === "failed.wav")!.fail();
  await view.settle();
  assert.equal(edit().undo, null);
  assert.equal(edit().transcript, "Tuesday");
  await add("superseded.wav");
  await add("latest.wav");
  await land("latest.wav");
  await land("superseded.wav");
  assert.equal(edit().source.id, "latest.wav");
  edit().undo();
  assert.equal(edit().source, oldClip);
  await add("cancelled.wav");
  clear();
  await land("cancelled.wav");
  assert.equal(edit().source, null);
  assert.equal(edit().undo, null);
  assert.equal(edit().edited, "Friday");
  view.close();
});

test("Undo after removing a recording and adding another brings both the recording and its words back", async () => {
  const { page, edit, view, add, clear, pick } = await editBox();
  const other = { ...oldClip, id: "other" };
  page.edits.setState({ source: oldClip, transcript: "", editedTouched: false });
  await view.settle();
  view.find("WriteField")[0].props.onChange("Tuesday");
  clear();
  await view.settle();
  await add("after-removal.wav");
  await land("after-removal.wav");
  assert.equal(edit().source.id, "after-removal.wav");
  edit().undo();
  assert.deepEqual([edit().source, edit().transcript], [oldClip, "Tuesday"]);

  clear();
  await view.settle();
  await pick(other);
  assert.equal(edit().source.id, "other");
  edit().undo();
  assert.deepEqual([edit().source, edit().transcript], [oldClip, "Tuesday"]);

  clear();
  await view.settle();
  await pick(oldClip);
  assert.deepEqual([edit().source, edit().transcript, edit().undo], [oldClip, "Tuesday", null]);
  view.close();
});

test("Undo never joins one recording with the words of another", async () => {
  const { page, edit, view, add, clear } = await editBox();
  const other = { ...oldClip, id: "other" };
  const show = async (source: typeof other | typeof oldClip, transcript: string) => {
    page.edits.setState({
      source, transcript, transcriptFor: source.id, transcriptTouched: true, edited: transcript, editedTouched: false,
    });
    await view.settle();
  };
  await show(oldClip, "Tuesday");
  await add("refused.wav");
  uploads.find(({ name }) => name === "refused.wav")!.fail();
  await view.settle();
  await show(other, "Friday");
  clear();
  await view.settle();
  await add("next.wav");
  await land("next.wav");
  edit().undo();
  assert.deepEqual([edit().source, edit().transcript], [other, "Friday"]);

  for (const [label, nextDraft] of [
    ["matching-id", { source: other, transcript: "Friday", transcriptFor: other.id, transcriptTouched: true, edited: "Friday", editedTouched: false }],
    ["null-transcriptFor", { source: other, transcript: "", transcriptFor: null, transcriptTouched: false, edited: "Friday", editedTouched: true, recipeText: null }],
  ] as const) {
    await show(oldClip, "Tuesday");
    await add(`refused-${label}.wav`);
    uploads.find(({ name }) => name === `refused-${label}.wav`)!.fail();
    await view.settle();
    page.edits.setState(nextDraft);
    await view.settle();
    edit().setSource(null);
    await view.settle();
    await add(`unrelated-${label}.wav`);
    await land(`unrelated-${label}.wav`);
    assert.equal(edit().source.id, `unrelated-${label}.wav`, label);
    assert.equal(edit().undo, null, label);
  }
  view.close();
});
