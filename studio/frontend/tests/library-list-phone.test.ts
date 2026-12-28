// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const { audioSummary } = await import("../src/features/library/audio-items.ts");
const named = new Proxy({}, { get: (_target, name) => String(name) });
const nothing = () => undefined;

const known: Record<string, unknown> = {
  react: { ...react, memo: (component: unknown) => component },
  "react/jsx-runtime": jsxRuntime,
  "@/features/audio/records/use-record": { itemTitle: () => "Golden Hour" },
  "@/i18n": { useT: () => String, useLocale: () => "en" },
  "@/lib/build-later": { useBuilt: () => "built" },
  "@/lib/time-format": { useTimeFormat: nothing },
  "@/lib/utils": {
    cn: (...names: unknown[]) => names.filter(Boolean).join(" "),
  },
  "../actions-context": { useLibraryActions: () => ({}) },
  "../audio-items": { audioSummary },
  "../file-kind": { fileKind: () => "audio" },
  "../file-name": { streamsPreview: () => true },
  "../format": {
    currentDay: nothing,
    formatCardTime: () => "",
    formatSize: () => "",
  },
};
const { LibraryList } = loadWithStubs<{ LibraryList: () => unknown }>(
  new URL(
    "../src/features/library/components/library-list.tsx",
    import.meta.url,
  ),
  new Proxy(known, {
    has: () => true,
    get: (_target, path: string) => known[path] ?? named,
  }),
);

/** What a row says after the title, with and without what a phone hides. */
async function row(audio: object) {
  const items = [
    { id: "audio:a", name: "a.wav", audio: { durationS: 64, ...audio } },
  ];
  const view = open(LibraryList, () => ({
    folders: [],
    items,
    counts: new Map(),
    selection: new Set(),
    sort: { key: "name", desc: false },
  }));
  await view.settle();
  const words = (node: unknown, phone: boolean): string => {
    if (Array.isArray(node))
      return node.map((child) => words(child, phone)).join("");
    if (typeof node === "string") return node;
    const props = (
      node as { props?: { className?: string; children?: unknown } } | null
    )?.props;
    if (!props || (phone && props.className?.includes("max-sm:hidden")))
      return "";
    return words(props.children, phone);
  };
  const line = view
    .find("span")
    .find(({ props }) => props.className?.includes("tabular-nums"));
  return [words(line, false), words(line, true)];
}

test("on a phone the parts of a song are told apart, and other clips say how long they are", async () => {
  assert.deepEqual(await row({ workflow: "separate", role: "vocals" }), [
    "1:04 · Vocals",
    "Vocals",
  ]);
  assert.deepEqual(await row({ workflow: "music", mode: "song" }), [
    "1:04 · Song",
    "1:04",
  ]);
});
