// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LibraryItem } from "../src/features/library/api.ts";
import { formatDate } from "../src/lib/intl-cache.ts";
import * as selection from "../src/lib/strip-selection.ts";
import { TIME_ZONE_STORAGE_KEY, displayDay } from "../src/lib/time-format.ts";
import { type Props, jsxRuntime, open, react } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const named = (own: object = {}) =>
  new Proxy(own, { get: (from, name) => (name in from ? Reflect.get(from, name) : String(name)) });
const load = (path: string, stubs: Record<string, unknown>) =>
  loadWithStubs<Record<string, (props: Props) => unknown>>(
    new URL(`../src/${path}`, import.meta.url),
    new Proxy({ react, "react/jsx-runtime": jsxRuntime, ...stubs } as Record<string, unknown>, {
      has: () => true,
      get: (from, name) => (name in from ? from[String(name)] : named()),
    }),
  );
const store = (state: () => object) => (select: (state: object) => unknown) => select(state());

const settings: { clock: string; zone: string | null } = { clock: "system", zone: null };
Object.defineProperty(globalThis, "localStorage", {
  configurable: true,
  value: { getItem: (key: string) => (key === TIME_ZONE_STORAGE_KEY ? settings.zone : null) },
});
test.beforeEach(() => Object.assign(settings, { clock: "system", zone: null }));

const DAY = 86_400_000;
const items = (count: number, age: (at: number) => number) =>
  Array.from({ length: count }, (_, at) => ({ id: `audio:${at}`, name: `clip ${at}`, createdAt: Date.now() - age(at) })) as LibraryItem[];

/** The list with a page around it that hands over new functions every time, as typing does. */
function list(found: LibraryItem[], library = found) {
  const drawn: string[] = [];
  const deleted: string[][] = [];
  const memo = (component: (props: Props) => unknown) => {
    const before = new Map<string, { props: Props; out: unknown }>();
    return function Memoized(props: Props) {
      const was = before.get(props.item.id);
      if (was && Object.keys(props).every((name) => Object.is(props[name], was.props[name]))) return was.out;
      drawn.push(props.item.id);
      const out = component(props);
      before.set(props.item.id, { props, out });
      return out;
    };
  };
  let picked = selection.NO_SELECTION;
  const view = {
    query: "",
    sorts: { audio: { by: "updated" } },
    setPicked: (next: typeof picked) => {
      picked = next;
    },
  };
  const { ClipList } = load("features/audio/simple/clip-list.tsx", {
    react: { ...react, memo, Fragment: "Fragment" },
    "@/features/create/create-store": { useCreateView: store(() => ({ ...view, picked })) },
    "@/features/create/wall-actions": {
      deleteFromWall: (clips: LibraryItem[]) => deleted.push(clips.map(({ id }) => id)),
    },
    "@/features/library/audio-items": {
      runSiblings: (all: LibraryItem[], item: LibraryItem) =>
        item.audio?.groupId ? all.filter((other) => other.audio?.groupId === item.audio?.groupId) : [],
    },
    "@/features/library/audio-playback": named({ usePlaybackOf: () => "off" }),
    "@/features/library/favorites-store": { useLibraryFavoritesStore: store(() => ({ ids: new Set() })) },
    "@/features/library/format": {
      formatActivityTime: (ts: number) =>
        `${Math.floor((Date.now() - ts) / 60_000)} minutes, ${settings.clock}, ${settings.zone}`,
    },
    "@/features/library/store": { useLibraryStore: store(() => ({ items: library })) },
    "@/hooks/use-minute-clock": { useMinuteClock: () => Math.floor(Date.now() / 30_000) },
    "@/hooks/use-steady-actions": load("hooks/use-steady-actions.ts", {}),
    "@/i18n": { useLocale: () => "en", useT: () => String },
    "@/lib/intl-cache": { formatDate },
    "@/lib/strip-selection": selection,
    "@/lib/time-format": { displayDay, useTimeFormat: () => settings.clock, useTimeZone: () => settings.zone },
    "@/lib/utils": { cn: () => "" },
    "../components/waveform-peaks": { formatSeconds: () => "0:01" },
    "../records/use-record": named({
      isSplit: () => false,
      recordKind: () => "Speech",
      recordTitle: ({ name }: LibraryItem) => name,
      recordTrack: ({ id }: LibraryItem) => ({ id }),
    }),
    "./item-wave": { useSeenSound: () => [null, null] },
    "./jobs": { toolOf: () => "speak", isDesigned: () => false },
    "./look": named({ usePlainArt: () => false }),
  });
  const steps = () => [];
  const opened: string[] = [];
  let letter = 0;
  const page = open(ClipList, () => {
    const typed = ++letter;
    return {
      items: found,
      found,
      waiting: [],
      name: "your clips",
      steps,
      onOpen: ({ id }: LibraryItem) => opened.push(`${id} at ${typed}`),
      openId: null,
      details: {},
      empty: {},
    };
  });
  const row = (at: number) => page.find("button").filter(({ props }) => props["data-open"])[at].props;
  const draws = async () => {
    drawn.length = 0;
    await page.settle();
    return [...drawn];
  };
  return { ...page, deleted, draws, row, opened, letters: () => letter, picked: () => [...picked.ids], pick: view.setPicked };
}

test("Delete all confirms the full filtered list and excludes clips added after confirmation opens", async () => {
  const library = items(46, () => 0);
  const found = library.slice(0, 41);
  const page = list(found, library);
  await page.settle();
  const ask = () => page.find("button", { "aria-label": "Delete all clips in this list" })[0].props.onClick();
  ask();
  await page.settle();
  assert.equal(page.find("AlertDialogTitle")[0].props.children, "Delete all 41 clips?");
  page.find("AlertDialog")[0].props.onOpenChange(false);
  await page.settle();
  assert.equal(page.has("Delete all"), false);
  assert.deepEqual(page.deleted, []);
  ask();
  await page.settle();
  found.push(library[41]);
  await page.settle();
  await page.click("Delete all");
  assert.deepEqual(page.deleted, [library.slice(0, 41).map(({ id }) => id)]);
});

test("Delete all includes the other parts of a run and keeps archived parts", async () => {
  const library = items(3, () => 0);
  for (const item of library) Object.assign(item, { audio: { groupId: "song" } });
  library[2].archived = true;
  const page = list([library[0]], library);
  await page.settle();
  page.find("button", { "aria-label": "Delete all clips in this list" })[0].props.onClick();
  await page.settle();
  await page.click("Delete all");
  assert.deepEqual(page.deleted, [["audio:0", "audio:1"]]);
});

const lineOf = (element: { props: Props }) => JSON.stringify(element.props.children ?? "");
const headings = (page: ReturnType<typeof list>) =>
  page.find("li").map(({ props }) => props.children).filter((child) => typeof child === "string");

test("a typed letter draws no clip row again, and a click runs the newest action", async () => {
  const page = list(items(3, (at) => at * 60_000));
  assert.deepEqual(await page.draws(), ["audio:0", "audio:1", "audio:2"]);
  assert.deepEqual(await page.draws(), []);
  page.row(1).onClick();
  assert.deepEqual(page.opened, [`audio:1 at ${page.letters()}`]);
});

test("selecting draws the rows that changed, and Shift takes the range from the newest list", async () => {
  const page = list(items(5, () => 0));
  await page.draws();
  page.pick({ ...selection.NO_SELECTION, on: true });
  assert.equal((await page.draws()).length, 5);
  page.row(1).onClick({ shiftKey: false });
  assert.deepEqual(await page.draws(), ["audio:1"]);
  page.row(3).onClick({ shiftKey: true });
  assert.deepEqual(page.picked(), ["audio:1", "audio:2", "audio:3"]);
  assert.deepEqual(await page.draws(), ["audio:2", "audio:3"]);
});

test("the times and the day headings follow the clock without a new list", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: new Date(2026, 11, 28, 23, 58, 30).getTime() });
  const page = list(items(2, (at) => at * DAY));
  await page.draws();
  assert.deepEqual(headings(page), ["Today", "Yesterday"]);
  assert.match(page.find("span").map(lineOf).join(), /Speech · 0 minutes/);
  t.mock.timers.tick(60_000);
  assert.equal((await page.draws()).length, 2);
  assert.match(page.find("span").map(lineOf).join(), /Speech · 1 minutes/);
  t.mock.timers.tick(60_000);
  await page.draws();
  const sunday = new Date(2026, 11, 27).toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" });
  assert.deepEqual(headings(page), ["Yesterday", sunday]);
  settings.zone = "Asia/Tokyo";
  assert.equal((await page.draws()).length, 2);
  settings.clock = "24h";
  assert.equal((await page.draws()).length, 2);
  assert.match(page.find("span").map(lineOf).join(), /minutes, 24h, Asia\/Tokyo/);
});

test("the day headings use the time zone chosen in Settings, as the times do", async (t) => {
  t.mock.timers.enable({ apis: ["Date"], now: Date.UTC(2026, 11, 28, 12) });
  settings.zone = "UTC";
  const page = list(items(2, (at) => at * 3 * 3_600_000));
  await page.draws();
  assert.deepEqual(headings(page), ["Today"]);
  settings.zone = "Pacific/Kiritimati";
  await page.draws();
  assert.deepEqual(headings(page), ["Today", "Yesterday"]);
});

test("a day heading reads as the browser writes it", () => {
  const { dayOf } = load("features/audio/simple/clip-list.tsx", {
    "@/lib/intl-cache": { formatDate },
    "@/lib/time-format": { displayDay },
  }) as unknown as { dayOf: (ts: number) => string };
  for (let days = 2; days < 800; days += 1) {
    const at = new Date();
    at.setHours(12, 0, 0, 0);
    at.setDate(at.getDate() - days);
    assert.equal(
      dayOf(at.getTime()),
      at.toLocaleDateString(undefined, {
        weekday: days < 7 ? "long" : undefined,
        day: "numeric",
        month: "long",
      }),
    );
  }
});

test("the page hands the list the same steps while someone types", () => {
  const page = readSrc("features/audio/audio-page.tsx");
  assert.match(page, /steps=\{rowSteps\}/);
  assert.match(page, /const rowSteps = useCallback\([\s\S]{0,200}?\[clipById, clipSteps\],\s*\);/);
});

test("clip search reads a whole script once it is loaded, and its preview until then", () => {
  const { clipTexts, clipsFound } = load("features/audio/simple/clip-list.tsx", {
    react: { ...react, memo: (component: unknown) => component },
    "../records/use-record": { recordTitle: (item: LibraryItem) => item.name },
  }) as unknown as typeof import("../src/features/audio/simple/clip-list.tsx");
  const prompt = `${"orchard ".repeat(62)}bank.\n  We saw a kingfisher.`;
  const [long, short] = items(2, () => 0);
  const mine = [
    { ...long, media: { prompt: prompt.slice(0, 500), promptCut: true }, audio: { voiceName: "Alex" } },
    { ...short, media: { prompt: "A heron.", promptCut: false }, audio: { style: "Calm" } },
  ] as LibraryItem[];
  const search = (query: string, clips: { id: string; prompt: string }[]) =>
    clipsFound(mine, clipTexts(mine, clips), query).map(({ id }) => id);
  const loaded = [{ id: "0", prompt }];
  assert.deepEqual(search("orchard", []), [long.id]);
  assert.deepEqual(search("kingfisher", []), []);
  assert.deepEqual(search(" KINGFISHER ", loaded), [long.id]);
  assert.deepEqual(search("bank. We saw", loaded), [long.id]);
  assert.deepEqual(search("bank.  We saw", loaded), [long.id]);
  assert.deepEqual(search("alex", loaded), [long.id]);
  assert.deepEqual(search("calm", loaded), [short.id]);
  assert.deepEqual(search("clip 1", loaded), [short.id]);
  assert.deepEqual(search("missing", loaded), []);
  assert.equal(clipsFound(mine, [], "  "), mine);
});
