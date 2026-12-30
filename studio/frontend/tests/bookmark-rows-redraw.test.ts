// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as search from "../src/lib/search-match.ts";
import { type Props, jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const named = (own: object = {}) =>
  new Proxy(own, { get: (from, name) => (name in from ? Reflect.get(from, name) : String(name)) });

function load(path: string, bookmarks: { list: Props[] }) {
  const drawn: string[] = [];
  const memo = (component: (props: Props) => unknown) => {
    const before = new Map<string, { props: Props; out: unknown }>();
    return function Memoized(props: Props) {
      const was = before.get(props.bookmark.id);
      if (was && Object.keys(props).every((name) => Object.is(props[name], was.props[name]))) return was.out;
      drawn.push(props.bookmark.id);
      const out = component(props);
      before.set(props.bookmark.id, { props, out });
      return out;
    };
  };
  const store = Object.assign(() => undefined, { getState: () => ({}), subscribe: () => () => {} });
  const stubs: Record<string, unknown> = {
    react: { ...react, memo, useDeferredValue: (value: unknown) => value },
    "react/jsx-runtime": jsxRuntime,
    "@/i18n": { useLocale: () => "en", useT: () => String },
    "@/lib/utils": { cn: () => "" },
    "@/lib/search-match": search,
    "./bookmarks-store": named({
      useBrowserBookmarksStore: (select: (state: object) => unknown) => select({ bookmarks: bookmarks.list }),
    }),
    "./prefs-store": named({
      useBrowserPrefsStore: (select: (state: object) => unknown) => select({ bookmarksToolbar: "always" }),
    }),
    "./store": named({ currentEntry: () => ({ kind: "page" }), useBrowserStore: store }),
    "./bookmarks": {
      bookmarkTitle: ({ title }: Props) => title,
      BookmarkEditPopover: "Popover",
      removeBookmarkWithUndo: () => {},
    },
  };
  const mod = loadWithStubs<Record<string, (props: Props) => unknown>>(
    new URL(`../src/features/browser/${path}`, import.meta.url),
    new Proxy(stubs, { has: () => true, get: (from, name) => (name in from ? from[String(name)] : named()) }),
  );
  return { mod, drawn };
}

const saved = (count: number) =>
  Array.from({ length: count }, (_, at) => ({
    id: `b${at}`,
    title: `Page ${at}`,
    url: `https://example.com/${at}`,
    folder: "toolbar",
    addedAt: 0,
  }));

test("a loading page does not draw the bookmarks toolbar's items again", async () => {
  const bookmarks = { list: saved(4) };
  const { mod, drawn } = load("bookmarks.tsx", bookmarks);
  const page = open(mod.BookmarksBar, () => ({ tab: { id: "tab", loading: Math.random() } }));
  await page.settle();
  assert.deepEqual(drawn, ["b0", "b1", "b2", "b3"]);
  bookmarks.list = bookmarks.list.map((b) => (b.id === "b2" ? { ...b, title: "New" } : b));
  await page.settle();
  assert.deepEqual(drawn.slice(4), ["b2"]);
});

test("a letter typed in the bookmarks search draws no row again", async () => {
  const { mod, drawn } = load("internal-pages.tsx", { list: saved(12) });
  const page = open(mod.InternalPageView, () => ({ page: "bookmarks", tabId: "tab" }));
  await page.settle();
  assert.equal(drawn.length, 12);
  page.find("input")[0].props.onChange({ target: { value: "page 1" } });
  await page.settle();
  assert.equal(page.find("li").length, 3);
  assert.equal(drawn.length, 12);
});
