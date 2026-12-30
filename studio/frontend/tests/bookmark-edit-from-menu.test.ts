// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A closing menu takes the focus back: an editor opened before that closed again at once. */

import assert from "node:assert/strict";
import test from "node:test";
import * as search from "../src/lib/search-match.ts";
import { type Props, jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const named = (own: object = {}) =>
  new Proxy(own, { get: (from, name) => (name in from ? Reflect.get(from, name) : String(name)) });

const BOOKMARK = { id: "b", title: "Page", url: "https://example.com/", folder: "toolbar", addedAt: 0 };

function load(path: string) {
  const store = Object.assign(() => undefined, { getState: () => ({}), subscribe: () => () => {} });
  const stubs: Record<string, unknown> = {
    react: { ...react, memo: (component: unknown) => component, useDeferredValue: (value: unknown) => value },
    "react/jsx-runtime": jsxRuntime,
    "@/i18n": { useLocale: () => "en", useT: () => String },
    "@/lib/utils": { cn: () => "" },
    "@/lib/search-match": search,
    "./bookmarks-store": named({
      useBrowserBookmarksStore: (select: (state: object) => unknown) => select({ bookmarks: [BOOKMARK] }),
    }),
    "./prefs-store": named({
      useBrowserPrefsStore: (select: (state: object) => unknown) => select({ bookmarksToolbar: "always" }),
    }),
    "./store": named({ currentEntry: () => ({ kind: "page" }), useBrowserStore: store }),
    "./bookmarks": { bookmarkTitle: ({ title }: Props) => title, BookmarkEditPopover: "Popover" },
  };
  return loadWithStubs<Record<string, (props: Props) => unknown>>(
    new URL(`../src/features/browser/${path}`, import.meta.url),
    new Proxy(stubs, { has: () => true, get: (from, name) => (name in from ? from[String(name)] : named()) }),
  );
}

const places: [string, string, Props][] = [
  ["bookmarks.tsx", "BookmarksBar", { tab: { id: "tab" } }],
  ["internal-pages.tsx", "InternalPageView", { page: "bookmarks", tabId: "tab" }],
];

for (const [path, component, props] of places) {
  test(`${path}: Edit bookmark opens the editor once its menu is gone`, async () => {
    const page = open(load(path)[component], () => props);
    await page.settle();
    const editorOpen = () => page.find("Popover").some((popover) => popover.props.open);
    const menu = () => page.find("LinkContextMenu").at(-1)?.props as Props;
    const close = async () => {
      let kept = false;
      menu().onCloseAutoFocus({ preventDefault: () => (kept = true) });
      await page.settle();
      return kept;
    };
    // Closed without a choice: the focus goes back to the bookmark.
    assert.equal(await close(), false);
    assert.equal(editorOpen(), false);
    page.find("MenuRow", { children: "browser.bookmarks.edit" })[0].props.onSelect();
    await page.settle();
    assert.equal(editorOpen(), false);
    assert.equal(await close(), true);
    assert.equal(editorOpen(), true);
  });
}
