// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  createHaystackCache,
  haystackHasTerms,
  matchesSearch,
  searchTerms,
} from "../src/lib/search-match.ts";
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

const PROMPTS = Array.from({ length: 4 }, (_, i) => ({
  id: `p${i}`,
  name: `Prompt ${i}`,
  text: `first\n  line ${i}`,
  kind: i === 3 ? "image" : null,
  createdAt: 0,
  updatedAt: 0,
}));
const LISTS = [
  {
    id: "l0",
    name: "List",
    items: ["one\ntwo", "three"],
    createdAt: 0,
    updatedAt: 0,
  },
];

async function library() {
  const drawn: string[] = [];
  const memo = (component: (props: Props) => unknown) => {
    const before = new Map<string, { props: Props; out: unknown }>();
    return function Memoized(props: Props) {
      const key = props.id ?? "";
      const was = before.get(key);
      if (
        key &&
        was &&
        Object.keys(props).every((name) =>
          Object.is(props[name], was.props[name]),
        )
      )
        return was.out;
      if (key) drawn.push(key);
      const out = component(props);
      before.set(key, { props, out });
      return out;
    };
  };
  const pins = { pinnedPromptIds: ["p2"], pinnedListIds: [] as string[] };
  const stubs: Record<string, unknown> = {
    react: { ...react, memo, Fragment: "Fragment" },
    "react/jsx-runtime": jsxRuntime,
    "@/lib/search-match": {
      createHaystackCache,
      haystackHasTerms,
      matchesSearch,
      searchTerms,
    },
    "@/lib/utils": {
      cn: (...parts: unknown[]) => parts.filter(Boolean).join(" "),
    },
    "../stores/plus-menu-prefs-store": {
      usePlusMenuPrefsStore: (select: (s: object) => unknown) => select(pins),
    },
    "../api/prompts-api": named({
      listPromptEntries: async () => PROMPTS.map((entry) => ({ ...entry })),
      listPromptLists: async () => LISTS.map((entry) => ({ ...entry })),
    }),
    "../utils/conversation-markdown-export": named({
      createConversationMarkdownBuilder: () => null,
      createConversationMarkdownExporter: () => null,
    }),
    "../utils/ndjson": named({ canMergeConversationExport: () => true }),
    "./mutation-lock": named({ lockKey: String }),
  };
  const { PromptStorageDialog } = loadWithStubs<
    Record<string, (props: Props) => unknown>
  >(
    new URL(
      "../src/features/chat/prompt-storage/prompt-storage-dialog.tsx",
      import.meta.url,
    ),
    new Proxy(stubs, {
      has: () => true,
      get: (from, name) => (name in from ? from[String(name)] : named()),
    }),
  );
  const page = open(PromptStorageDialog, () => ({
    open: true,
    onOpenChange: () => {},
    onUse: () => {},
  }));
  await page.settle();
  await page.settle();
  const rows = () =>
    page.find("button").filter(({ props }) => "data-rail-row" in props);
  const draws = async () => {
    drawn.length = 0;
    await page.settle();
    return [...drawn];
  };
  const type = (placeholder: string, value: string) =>
    [...page.find("input"), ...page.find("textarea")]
      .find(({ props }) => props.placeholder === placeholder)!
      .props.onChange({ target: { value } });
  return {
    ...page,
    pins,
    rows,
    draws,
    type,
    click: (at: number) => rows()[at].props.onClick(),
  };
}

const has = (row: { props: Props }, text: string) =>
  JSON.stringify(row).includes(text);

test("a letter in a prompt draws only that row, and only when its dot changes", async () => {
  const page = await library();
  assert.equal(page.rows().length, 4);
  assert.ok(has(page.rows()[1], '"first line 1"'));
  await page.draws();
  assert.deepEqual(await page.draws(), []);

  page.type("Prompt name...", "New");
  assert.deepEqual(await page.draws(), ["p0"]);
  assert.ok(has(page.rows()[0], "Unsaved changes"));
  page.type("Prompt name...", "New name");
  page.type("Prompt text...", "other");
  assert.deepEqual(await page.draws(), []);
});

test("rows follow the selection, the pins, the new form and the search", async () => {
  const page = await library();
  await page.draws();
  page.click(2);
  assert.deepEqual(await page.draws(), ["p0", "p2"]);
  assert.deepEqual(
    page.rows().map(({ props }) => props["aria-current"]),
    [undefined, undefined, "true", undefined],
  );
  assert.deepEqual(
    page.rows().map(({ props }) => props.tabIndex),
    [-1, -1, 0, -1],
  );

  page.pins.pinnedPromptIds = ["p1"];
  assert.deepEqual(await page.draws(), ["p1", "p2"]);

  page
    .find("button")
    .find((button) => has(button, "New prompt"))!
    .props.onClick();
  assert.deepEqual(await page.draws(), ["p2"]);
  page.type("Prompt name (optional)...", "draft");
  assert.deepEqual(await page.draws(), []);
  page.click(2);
  assert.deepEqual(await page.draws(), ["p2"]);

  page.type("Search prompts by name or text…", "line 3");
  await page.settle();
  assert.deepEqual(
    page.rows().map(({ props }) => props["aria-current"]),
    ["true"],
  );
  assert.ok(has(page.rows()[0], '"Image"'));
});
