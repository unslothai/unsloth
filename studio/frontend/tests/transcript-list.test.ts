// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { TranscriptRecord } from "../src/features/audio/transcript-stream.ts";
import {
  type Element,
  jsxRuntime,
  open,
  react,
  zustandCreate,
} from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const row = (
  id: string,
  text: string,
  more: Partial<TranscriptRecord> = {},
): TranscriptRecord => ({
  id,
  title: `${id}.wav`,
  text,
  model: "m",
  language: null,
  duration: 5,
  created_at: "2026-12-28T00:00:00Z",
  archived: false,
  ...more,
});
const text = (node: unknown): string =>
  Array.isArray(node)
    ? node.map(text).join("")
    : typeof node === "string"
      ? node
      : text((node as Element | null)?.props?.children ?? "");

async function list(kept: TranscriptRecord[]) {
  let pending: (() => void) | null = null;
  let holdNext = false;
  const server = {
    kept,
    asked: [] as string[],
    holdNext: () => {
      holdNext = true;
    },
    release: () => {
      const done = pending;
      pending = null;
      done?.();
    },
  };
  const view$ = zustandCreate(() => ({
    query: "",
    sorts: { audio: { by: "updated", ascending: false } },
  }));
  const offers: {
    undo: () => Promise<void>;
    commit: (leaving: boolean) => Promise<void>;
  }[] = [];
  const menuStubs = Object.fromEntries(
    [
      "",
      "Content",
      "Item",
      "Separator",
      "Sub",
      "SubContent",
      "SubTrigger",
      "Trigger",
    ].map((part) => [`DropdownMenu${part}`, `DropdownMenu${part}`]),
  );
  const dialogStubs = Object.fromEntries(
    [
      "",
      "Action",
      "Cancel",
      "Content",
      "Description",
      "Footer",
      "Header",
      "Title",
    ].map((part) => [`AlertDialog${part}`, `AlertDialog${part}`]),
  );
  const { TranscriptGallery } = loadWithStubs<{
    TranscriptGallery: (props: unknown) => unknown;
  }>(new URL("../src/features/audio/transcript-gallery.tsx", import.meta.url), {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@hugeicons/react": { HugeiconsIcon: "Icon" },
    "@hugeicons/core-free-icons": {},
    "@/lib/hugeicons-derived": {},
    "@/lib/copy-icon": {},
    "@/components/ui/alert-dialog": dialogStubs,
    "@/components/ui/dropdown-menu": menuStubs,
    "./simple/look": { SmallButton: "SmallButton" },
    "./simple/transcript-list": { SimpleTranscripts: "SimpleTranscripts" },
    "./transcript-download": {},
    "@/lib/copy-to-clipboard": {},
    "@/lib/toast": {
      toast: { error: (message: string) => assert.fail(message) },
    },
    "@/lib/undoable-delete": {
      offerUndoDelete: (_: string, offer: (typeof offers)[number]) =>
        offers.push(offer),
    },
    "./api": {
      listTranscripts: (
        archived: boolean,
        _before: string | null,
        search = "",
      ) => {
        server.asked.push(search);
        const page = {
          transcripts: server.kept.filter(
            (item) => item.archived === archived && item.text.includes(search),
          ),
          next_cursor: null,
        };
        if (holdNext) {
          holdNext = false;
          return new Promise<typeof page>((resolve) => {
            pending = () => resolve(page);
          });
        }
        return Promise.resolve(page);
      },
      archiveTranscript: async (id: string, archived: boolean) => {
        server.kept = server.kept.map((item) =>
          item.id === id ? { ...item, archived } : item,
        );
      },
      deleteTranscript: async (id: string) => {
        server.kept = server.kept.filter((item) => item.id !== id);
      },
    },
    "./components/clip-card": { ClipSendToMenu: "ClipSendToMenu" },
    "./transcribe-api": {},
    "./transcript-export": { TRANSCRIPT_EXPORT_FORMATS: [] },
    "@/features/create/create-store": { useCreateView: view$ },
    "./simple/filter": {
      useSimpleFilter: zustandCreate(() => ({ archived: false })),
    },
  });
  const props = {
    latest: null as TranscriptRecord | null,
    currentId: null as string | null,
  };
  const selected: string[] = [];
  let focusedCurrent = 0;
  const view = open(TranscriptGallery, () => ({
    active: true,
    canSelect: () => true,
    onSelect: (record: TranscriptRecord) => selected.push(record.id),
    onFocusCurrent: () => {
      focusedCurrent += 1;
    },
    onDelete: () => {
      Object.assign(props, { latest: null, currentId: null });
    },
    sendHandlersFor: () => ({}),
    top: (menu: unknown) =>
      props.currentId ? { type: "Open", props: { menu } } : null,
    ...props,
  }));
  await view.settle();
  const shown = () => view.find("SimpleTranscripts")[0]?.props;
  const search = async (query: string) => {
    view$.setState({ query });
    await view.settle();
    await new Promise((done) => setTimeout(done, 260));
    await view.settle();
  };
  const press = async (menu: unknown, label: string) => {
    const items: Element[] = [];
    const walk = (node: unknown): void => {
      for (const child of Array.isArray(node) ? node : []) walk(child);
      const element = node as Element | null;
      if (!element?.props) return;
      if (element.type === "DropdownMenuItem") items.push(element);
      walk(element.props.children);
    };
    walk(menu);
    items.find((item) => text(item) === label)?.props.onClick();
    await view.settle();
  };
  return {
    server,
    selected,
    focusedCurrent: () => focusedCurrent,
    offers,
    view,
    setQuery: async (query: string) => {
      view$.setState({ query });
      await view.settle();
    },
    search,
    shown,
    ids: () =>
      (shown()?.records as TranscriptRecord[] | undefined)?.map(({ id }) => id),
    remove: (id: string) =>
      press(
        shown().menuOf(server.kept.find((item) => item.id === id)),
        "Delete",
      ),
    removeOpen: () => press(view.find("Open")[0].props.menu, "Delete"),
    show: async (record: TranscriptRecord) => {
      Object.assign(props, { latest: record, currentId: record.id });
      await view.settle();
    },
  };
}

test("Delete all is not offered over a search, which shows only some of them", async () => {
  const { search, shown, ids } = await list([
    row("a", "the budget"),
    row("b", "the garden"),
  ]);
  assert.ok(shown().onClear);
  await search("budget");
  assert.deepEqual(ids(), ["a"]);
  assert.equal(shown().onClear, null);
  await search("");
  assert.ok(shown().onClear);
});

test("a search stays put while what it found is deleted, brought back and corrected", async () => {
  const kept = [
    row("a", "the budget"),
    row("b", "budget two"),
    row("c", "the garden"),
  ];
  const page = await list(kept);
  await page.search("budget");
  await page.remove("a");
  assert.deepEqual(page.ids(), ["b"]);
  await page.offers[0].undo();
  await page.view.settle();
  assert.deepEqual(page.ids(), ["a", "b"]);
  page.server.kept = kept.map((item) =>
    item.id === "a" ? row("a", "the bucket") : item,
  );
  await page.show(row("a", "the bucket"));
  assert.deepEqual(page.ids(), ["b"]);
  await page.removeOpen();
  await page.offers[1].commit(false);
  assert.deepEqual(
    [page.ids(), page.server.kept.map(({ id }) => id)],
    [["b"], ["b", "c"]],
  );
  assert.equal(page.server.asked.at(-1), "budget");
  await page.remove("b");
  assert.deepEqual([page.ids(), page.shown().query], [[], "budget"]);
});

test("the last transcript deleted is gone, not archived", async () => {
  const page = await list([row("a", "Hello")]);
  await page.remove("a");
  assert.equal(page.shown(), undefined);
  await page.offers[0].undo();
  await page.view.settle();
  assert.deepEqual(page.ids(), ["a"]);
  const away = await list([
    row("a", "Hello"),
    row("b", "Kept", { archived: true }),
  ]);
  await away.remove("a");
  assert.deepEqual(away.ids(), []);
  await away.offers[0].commit(false);
  away.server.kept.push(row("c", "New"));
  await away.show(row("c", "New"));
  assert.equal(away.shown(), undefined);
});

test("search includes a matching open transcript without reopening it", async () => {
  const budget = row("a", "our budget");
  const travel = row("b", "our travel");
  const page = await list([budget, travel]);
  await page.show(budget);
  assert.deepEqual(page.ids(), ["b"]);
  await page.search("budget");
  assert.deepEqual(page.ids(), ["a"]);
  page.shown().onOpen(budget);
  assert.deepEqual([page.selected, page.focusedCurrent()], [[], 1]);
  await page.search("our");
  assert.deepEqual(page.ids(), ["a", "b"]);
  page.shown().onOpen(travel);
  assert.deepEqual([page.selected, page.focusedCurrent()], [["b"], 1]);
  await page.search("missing");
  assert.deepEqual(page.ids(), []);
  await page.search("");
  assert.deepEqual(page.ids(), ["b"]);
});

test("pending and whitespace searches do not flash stale open rows or empty states", async () => {
  const budget = row("a", "our budget");
  const travel = row("b", "our travel");
  const page = await list([budget, travel]);
  await page.show(budget);

  page.server.holdNext();
  await page.search("missing");
  assert.deepEqual(page.ids(), ["b"]);
  assert.equal(page.shown().loading, true);
  page.server.release();
  await page.view.settle();
  assert.deepEqual(page.ids(), []);
  assert.equal(page.shown().loading, false);

  await page.search("budget");
  assert.deepEqual(page.ids(), ["a"]);

  page.server.holdNext();
  await page.setQuery("");
  await new Promise((done) => setTimeout(done, 20));
  await page.view.settle();
  assert.deepEqual(page.ids(), ["a"]);
  assert.equal(page.shown().loading, true);
  assert.equal(page.shown().onClear, null);
  page.server.release();
  await page.view.settle();
  assert.deepEqual(page.ids(), ["b"]);
  assert.equal(page.shown().loading, false);
  assert.ok(page.shown().onClear);

  const solo = await list([budget]);
  await solo.show(budget);
  assert.equal(solo.shown(), undefined);
  await solo.setQuery("budget");
  assert.equal(solo.shown().loading, true);
  await new Promise((done) => setTimeout(done, 260));
  await solo.view.settle();
  assert.deepEqual(solo.ids(), ["a"]);
  assert.equal(solo.shown().loading, false);

  await solo.search("   ");
  assert.equal(solo.shown(), undefined);
});
