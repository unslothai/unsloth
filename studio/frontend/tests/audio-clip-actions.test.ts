// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { clipReference } from "../src/features/audio/audio-run-request.ts";
import type { LibraryItem } from "../src/features/library/api.ts";
import {
  type Props,
  jsxRuntime,
  open,
  react,
} from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

/** Whatever is not named here is drawn as itself, by its name. */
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
    "@/features/create/create-store": { useCreateView: view },
    "@/features/create/wall-sort": { inOrder: (made: object) => made },
    "@/features/settings": { prefersReducedMotion: () => true },
    "@/lib/utils": { cn: () => "" },
    "../components/with-clip": { useClip: () => null },
    "../records/use-record": record,
    "./clip-list": { ClipList: "ClipList", clipsFound: list.clipsFound },
    "./filter": {
      SelectedClips: "SelectedClips",
      resetSimpleFilter: () => undefined,
      useSimpleFilter: store({ every: true }),
    },
    "./jobs": { toolOf: () => "speak" },
    "./tools": { pairOf: () => null, tabOf: (tool: string) => tool },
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

/** An open clip, and what its menu did. */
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
      usePlayback: () => ({ playing: false }),
    },
    "@/features/library/favorites-store": {
      useLibraryFavoritesStore: store({ ids: new Set() }),
    },
    "@/features/library/store": lib,
    "@/features/settings": { prefersReducedMotion: () => true },
    "@/lib/utils": { cn: () => "" },
    "../components/waveform-peaks": { formatSeconds: String },
    "../records/record-download": { useRecordDownloads: () => [] },
    "../records/record-name": { isLyrics: () => false },
    "../records/record-page": {
      useBefore: () => null,
      useFullText: ({ media }: LibraryItem) => media?.prompt ?? "",
    },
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
        track: { id: one.id },
        toggle: () => undefined,
      }),
    },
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

const key = (name: string, more: object = {}) => {
  const event = {
    key: name,
    nativeEvent: { isComposing: false },
    defaultPrevented: false,
    preventDefault: () => undefined,
    stopPropagation: () => undefined,
    ...more,
  };
  return event;
};

test("Escape first leaves the tool that is open in a clip, then the clip", async () => {
  const only = item("only");
  const drawn = await card([only], only);
  const pressEscape = async () => {
    drawn.find("section")[0].props.onKeyDown(key("Escape"));
    await drawn.settle();
  };
  drawn.find("button").at(-1)?.props.onClick();
  await drawn.settle();
  assert.equal(drawn.find("RangePanel").length, 1);
  await pressEscape();
  assert.equal(drawn.find("RangePanel").length, 0);
  assert.deepEqual(drawn.calls, []);
  await pressEscape();
  assert.deepEqual(drawn.calls, [["close"]]);
});

test("the Enter that settles a word does not end the renaming", async () => {
  const only = item("only");
  const drawn = await card([only], only);
  drawn.find("h2")[0].props.onDoubleClick();
  await drawn.settle();
  let left = 0;
  const currentTarget = {
    blur: () => {
      left += 1;
    },
  };
  const { onKeyDown } = drawn.find("input")[0].props;
  onKeyDown(
    key("Enter", { currentTarget, nativeEvent: { isComposing: true } }),
  );
  assert.equal(left, 0);
  onKeyDown(key("Enter", { currentTarget }));
  assert.equal(left, 1);
});

/** The trim and effects panel, on a clip of 100 seconds of which 2 are kept. */
async function panel() {
  let playing: string | null = null;
  const sent: Record<string, number>[] = [];
  Object.assign(globalThis, {
    URL: Object.assign(URL, {
      createObjectURL: () => "blob:x",
      revokeObjectURL: () => undefined,
    }),
  });
  const { RangePanel } = load("audio/records/range-panel.tsx", {
    "@/features/library/audio-playback": {
      getPlayback: () => ({ track: playing && { id: playing } }),
      playTrack: ({ id }: { id: string }) => {
        playing = id;
      },
      stopLibraryAudio: () => {
        playing = null;
      },
    },
    "@/features/library/store": library([]),
    "../components/waveform-peaks": { formatSeconds: String },
    "./sound-tools-api": {
      previewSound: async (_id: string, change: Record<string, number>) =>
        sent.push(change),
    },
  });
  const play = (id: string) => {
    playing = id;
  };
  const drawn = open(RangePanel, () => ({
    tool: "sound",
    item: item("only"),
    length: 100,
    pick: [0.5, 0.52],
    onPick: () => undefined,
  }));
  await drawn.settle();
  const press = async (type: string, label: string) => {
    drawn
      .find(type)
      .find(({ props }) => props.children === label)
      ?.props.onClick();
    await drawn.settle();
  };
  return { drawn, sent, press, playing: () => playing, play };
}

test("fades are as long as what is kept allows", async () => {
  const { sent, press } = await panel();
  await press("Pick", "Fade in and out");
  await press("button", "Listen");
  assert.ok(
    sent[0].fade_in_s + sent[0].fade_out_s < 1,
    JSON.stringify(sent[0]),
  );
});

test("leaving the tool stops its preview, and nothing else", async () => {
  const first = await panel();
  await first.press("button", "Listen");
  assert.equal(first.playing(), "preview:audio:only");
  first.drawn.close();
  assert.equal(first.playing(), null);
  const second = await panel();
  await second.press("button", "Listen");
  second.play("another clip");
  second.drawn.close();
  assert.equal(second.playing(), "another clip");
});

test("a cut clip no longer claims the words that were cut away", async () => {
  const said = item("said", { media: { prompt: "All of these words" } });
  const words = async (settings: object) =>
    (await card([said], said, { clip: { settings } })).find("RecordWords");
  assert.equal((await words({})).length, 1);
  assert.equal((await words({ cut: true })).length, 0);
  // A story keeps count of its lines.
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
