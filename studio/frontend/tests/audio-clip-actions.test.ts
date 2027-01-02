// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { clipReference } from "../src/features/audio/audio-run-request.ts";
import type { LibraryItem } from "../src/features/library/api.ts";
import * as mediaMetadata from "../src/lib/media-metadata.ts";
import {
  type Props,
  jsxRuntime,
  open,
  react,
} from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const named = (own: object = {}) =>
  new Proxy(own, {
    get: (from, name) =>
      name in from ? Reflect.get(from, name) : String(name),
  });
const load = (path: string, stubs: Record<string, unknown>) =>
  loadWithStubs<Record<string, (props: Props) => unknown>>(
    new URL(`../src/features/${path}`, import.meta.url),
    new Proxy(
      { react, "react/jsx-runtime": jsxRuntime, ...stubs } as Record<
        string,
        unknown
      >,
      {
        has: () => true,
        get: (from, name) => (name in from ? from[String(name)] : named()),
      },
    ),
  );
const store = (state: object) =>
  Object.assign((select: (state: object) => unknown) => select(state), {
    getState: () => state,
    setState: () => undefined,
  });

const item = (id: string, more: object = {}) =>
  ({
    id: `audio:${id}`,
    name: id,
    archived: false,
    createdAt: 1,
    media: { prompt: id },
    audio: { workflow: "speak", groupId: null },
    ...more,
  }) as unknown as LibraryItem;
const take = (id: string) =>
  item(id, { audio: { workflow: "speak", groupId: "run" } });
const ids = (items: readonly LibraryItem[]) => items.map(({ id }) => id);

const library = (items: LibraryItem[]) => ({
  useLibraryStore: store({ items, status: "ready" }),
});
const runOf = (all: LibraryItem[], { audio }: LibraryItem) =>
  audio?.groupId
    ? all.filter((other) => other.audio?.groupId === audio.groupId)
    : [];
const record = { recordTitle: ({ name }: LibraryItem) => name };

async function page(
  items: LibraryItem[],
  { query = "", viewing = null as string | null } = {},
) {
  Object.assign(globalThis, {
    document: { getElementById: () => null, querySelector: () => null },
    requestAnimationFrame: () => 0,
  });
  const view = store({
    query,
    starred: false,
    picked: { on: false, ids: new Set() },
    sorts: { audio: { by: "updated", ascending: false } },
  });
  const list = load("audio/simple/clip-list.tsx", {
    "../records/use-record": named(record),
  });
  const { SimplePage } = load("audio/simple/simple-page.tsx", {
    "@/features/library/store": library(items),
    "@/features/library/audio-items": { runSiblings: runOf },
    "@/features/library/favorites-store": {
      useLibraryFavoritesStore: store({ ids: new Set() }),
    },
    "@/features/create/create-store": { useCreateView: view, panelShown: () => false },
    "@/features/create/use-wall-stacks": { useRests: () => false },
    "@/features/create/wall-sort": { inOrder: (made: object) => made },
    "@/features/settings": { prefersReducedMotion: () => true },
    "@/lib/utils": { cn: () => "" },
    "../components/with-clip": { useClip: () => null },
    "../records/use-record": record,
    "./clip-list": { ...list, ClipList: "ClipList" },
    "./examples": {
      Examples: "Examples",
      useExamples: () => ({ examples: [], removed: [] }),
    },
    "./filter": {
      SelectedClips: "SelectedClips",
      resetSimpleFilter: () => undefined,
      useSimpleFilter: store({ every: true }),
    },
    "./jobs": { toolOf: () => "speak" },
    "./tools": {
      clipGroupOf: (tool: string) => tool,
      tabOf: (tool: string) => tool,
    },
  });
  const viewed: (string | null)[] = [];
  const drawn = open(SimplePage, () => ({
    tool: "speak",
    items: items.filter(({ archived }) => !archived),
    clips: [],
    waiting: [],
    viewing,
    onView: (id: string | null) => viewed.push(id),
  }));
  await drawn.settle();
  return { ...drawn, viewed };
}

test("what is selected during a search is only what the search shows", async () => {
  const items = [item("rain"), item("a door"), item("more rain")];
  const shown = (await page(items, { query: " Rain " })).find(
    "SelectedClips",
  )[0];
  assert.deepEqual(ids(shown.props.shown), ["audio:rain", "audio:more rain"]);
  const all = (await page(items)).find("SelectedClips")[0];
  assert.equal(all.props.shown.length, 3);
});

async function card(
  items: LibraryItem[],
  shown: LibraryItem,
  more: Props = {},
) {
  const calls: unknown[] = [];
  const lib = library(items);
  const deleted = (gone: LibraryItem[]) => calls.push(["delete", ids(gone)]);
  const archived = (gone: LibraryItem[]) => calls.push(["archive", ids(gone)]);
  const wall = {
    tileMembers: (one: LibraryItem) => {
      const run = runOf(items, one);
      return run.length > 0 ? run : [one];
    },
    wallMedia: () => "audio",
  };
  const { WallTileMenu } = load("create/wall-tile-menu.tsx", {
    "@/features/library/store": lib,
    "@/features/settings": { useSettingsDialogStore: store({}) },
    "@tanstack/react-router": { useNavigate: () => undefined },
    "./wall-actions": { deleteFromWall: deleted, archiveFromWall: archived },
    "./wall-items": wall,
  });
  const { ClipDetails } = load("audio/simple/clip-details.tsx", {
    "@/features/create": { WallTileMenu },
    "@/features/create/wall-items": {
      leaving: (one: LibraryItem) => ({
        next: runOf(items, one).find(({ id }) => id !== one.id)?.id ?? null,
      }),
    },
    "@/features/library/audio-playback": {
      SKIP_S: 10,
      playbackSeconds: () => 0,
      stopLibraryAudioOf: (ids: string[]) => calls.push(["stop", ids]),
      usePlayback: () => ({ playing: false }), usePlaybackOf: () => "off",
    },
    "@/features/library/favorites-store": {
      useLibraryFavoritesStore: store({ ids: new Set() }),
    },
    "@/features/library/store": lib,
    "@/features/settings": { prefersReducedMotion: () => true },
    "@/i18n": { useLocale: () => "en-US" },
    "@/lib/media-metadata": mediaMetadata,
    "@/lib/utils": { cn: () => "" },
    "../components/waveform-peaks": { formatSeconds: String },
    "../records/record-download": { useRecordDownloads: () => [] },
    "../records/record-name": { songRecipe: () => ({}) },
    "../records/record-page": load("audio/records/record-page.ts", {
      "@/features/library/audio-playback": {
        libraryTrack: () => ({}),
        usePlayback: () => ({}),
      },
      "./record-sound": {
        useItemSound: (one: LibraryItem | null) =>
          one && { id: one.id, seconds: one.audio?.durationS },
        useBlobSound: (path: string | null) => path && { id: "file", seconds: 8 },
      },
    }),
    "../records/record-sound": {
      useItemOutline: () => null,
      useItemSound: () => null,
    },
    "../records/use-record": {
      recordTrack: () => ({}),
      useRecord: (one: LibraryItem) => ({
        split: false,
        members: runOf(items, one).length > 0 ? runOf(items, one) : [one],
        title: one.name,
        sound: { id: one.id },
        length: one.audio?.durationS,
        track: { id: one.id },
        toggle: () => undefined,
      }),
    },
    "../records/range-panel": load("audio/records/range-panel.tsx", {
      "../components/waveform-peaks": { formatSeconds: String },
      "@/features/library/store": { useLibraryStore: store({ refresh: () => undefined }) },
      "@/features/library/audio-playback": {
        getPlayback: () => ({}),
        stopLibraryAudio: () => undefined,
        playTrack: () => undefined,
      },
      "./sound-tools-api": {
        previewSound: (id: string, range: object) => {
          calls.push(["preview", id, range]);
          return new Blob();
        },
        changeSound: (id: string, range: object) => {
          calls.push(["save", id, range]);
          return { id: "new" };
        },
      },
    }),
    "./use-keeps-focus": { useKeepsFocus: () => undefined },
  });
  const drawn = open(ClipDetails, () => ({
    item: shown,
    clip: null,
    page: { steps: () => [{ id: "sound", label: "Trim and effects" }] },
    onClose: () => calls.push(["close"]),
    onOpenItem: (id: string) => calls.push(["open", id]),
    ...more,
  }));
  await drawn.settle();
  return { ...drawn, calls };
}

test("deleting or archiving an open take leaves the other, and opens it", async () => {
  const [one, two] = [take("one"), take("two")];
  const { find, calls } = await card([one, two], two);
  const menu = find("GalleryItemMenu")[0].props;
  menu.onDelete();
  menu.onToggleArchive();
  assert.deepEqual(calls, [
    ["open", "audio:one"],
    ["delete", ["audio:two"]],
    ["open", "audio:one"],
    ["archive", ["audio:two"]],
  ]);
});

test("a clip that is deleted closes, and is not drawn again while it can still be undone", async () => {
  const only = item("only");
  const { find, calls } = await card([only], only);
  find("GalleryItemMenu")[0].props.onDelete();
  assert.deepEqual(calls, [["close"], ["delete", ["audio:only"]]]);
  const gone = item("gone", { archived: true });
  const cards = async (items: LibraryItem[], viewing: string) =>
    (await page(items, { viewing })).find("ClipDetails").length;
  assert.equal(await cards([only, gone], gone.id), 0);
  assert.ok((await cards([only, gone], only.id)) > 0);
});

test("a cut clip no longer claims the words that were cut away", async () => {
  const said = item("said", { media: { prompt: "All of these words" } });
  const words = async (settings: object) =>
    (await card([said], said, { clip: { settings } })).find("RecordWords");
  assert.equal((await words({})).length, 1);
  assert.equal((await words({ cut: true })).length, 0);
  const [kept] = await words({ cut: true, lines: [{ text: "these" }] });
  assert.deepEqual(kept.props.lines, [{ text: "these" }]);
  const clip = {
    id: "said",
    prompt: "All of these words",
    duration_s: 2,
    workflow: "speak",
  };
  assert.equal(clipReference(clip).transcript, "All of these words");
  assert.equal(
    clipReference({ ...clip, settings: { cut: true } }).transcript,
    null,
  );
});

for (const tool of ["sound", "redo"]) {
  test(`${tool} edits the After waveform and time range even when comparing Before`, async () => {
    const workflow = tool === "sound" ? "speak" : "music";
    const original = item("original", { audio: { workflow, durationS: 8 } });
    const edited = item("edit", { audio: { workflow, durationS: 4 } });
    const clip = {
      id: "edit",
      settings: { process: {} },
      ...(tool === "sound" ? { source_clip_id: "original" } : { source_saved: true }),
    };
    const redo: unknown[] = [];
    const page = {
      steps: () => [{ id: tool, label: tool }],
      onRedo: (...args: unknown[]) => redo.push(...args),
    };
    const { find, settle, calls } = await card([original, edited], edited, { clip, page });
    const wave = () => find("Wave")[0].props;
    const slider = () => find("Slider", { "aria-label": "Part of the clip" })[0].props;
    const click = async (label: string) => {
      find("button", { children: label })[0].props.onClick();
      await settle();
    };
    const enter = async () => {
      find("button").find(({ key }) => key === tool)!.props.onClick();
      await settle();
    };

    // Before can still be playing after the card was closed and opened again.
    const stopped = ["stop", ["before:audio:edit"]];
    await enter();
    assert.deepEqual(calls.splice(0), [stopped]);
    slider().onValueChange([0, 2]);
    await settle();
    await click("Cancel");
    assert.equal(find("Pick", { children: "After" })[0].props.on, true);

    find("Pick", { children: "Before" })[0].props.onClick();
    await settle();
    assert.equal(wave().sound.id, tool === "sound" ? original.id : "file");
    assert.equal(wave().length, 8);
    await enter();
    assert.equal(wave().sound.id, edited.id);
    assert.equal(wave().length, 4);
    assert.equal(slider().max, 4);
    assert.equal(find("p", { children: "Editing the After clip" }).length, 1);
    assert.deepEqual(calls, [stopped]);

    assert.deepEqual(slider().value, tool === "sound" ? [0, 4] : [1.2, 1.8]);
    wave().onPick([0, 0.5]);
    await settle();
    const range = { start_s: 0, end_s: 2 };
    if (tool === "redo") {
      await click("Redo this part");
      assert.deepEqual(redo, [clip, range]);
    } else {
      await click("Listen");
      await click("Save as a new clip");
      assert.deepEqual(calls.slice(1), [
        ["preview", "edit", range],
        ["save", "edit", range],
        ["open", "audio:new"],
      ]);
    }
  });
}

test("opening a tool stops a Before whose original was deleted while it played", async () => {
  const edited = item("edit", { audio: { workflow: "speak", durationS: 4 } });
  const clip = { id: "edit", settings: { process: {} }, source_clip_id: "gone" };
  const { find, settle, calls } = await card([edited], edited, { clip });
  assert.equal(find("Pick").length, 0);
  find("button").find(({ key }) => key === "sound")!.props.onClick();
  await settle();
  assert.deepEqual(calls, [["stop", ["before:audio:edit"]]]);
});
