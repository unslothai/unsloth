// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const named = new Proxy({}, { get: (_target, name) => String(name) });
const nothing = () => undefined;

async function stepsOf(item: {
  id: string;
  archived?: boolean;
  audio?: object;
}) {
  const known: Record<string, unknown> = {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@tanstack/react-router": { useNavigate: () => nothing },
    "@/features/audio/components/with-clip": { useClip: () => null },
    "../file-kind": { fileKind: () => "audio", isDeletable: () => true },
    "../file-name": { hasOwnFile: () => true },
    "../favorites-store": { useLibraryFavoritesStore: () => false },
    "../origin": { useLibraryOrigin: () => () => null },
    "../reveal": { useRevealLabel: () => null },
    "../store": { useLibraryStore: () => nothing },
  };
  const { LibraryItemViewer } = loadWithStubs<{
    LibraryItemViewer: () => unknown;
  }>(
    new URL(
      "../src/features/library/components/library-item-viewer.tsx",
      import.meta.url,
    ),
    new Proxy(known, {
      has: () => true,
      get: (_target, path: string) => known[path] ?? named,
    }),
  );
  const view = open(LibraryItemViewer, () => ({
    item,
    pictures: [],
    onClose: nothing,
    onOpenItem: nothing,
    onDelete: nothing,
  }));
  await view.settle();
  return view
    .find("ClipDialog")[0]
    .props.page.steps(item)
    .map(({ id }: { id: string }) => id);
}

test("a clip leads to the Audio page unless it is archived, which that page does not list", async () => {
  const audio = { workflow: "speak" };
  assert.deepEqual(await stepsOf({ id: "audio:a", audio }), ["chat", "audio"]);
  assert.deepEqual(await stepsOf({ id: "audio:a", audio, archived: true }), [
    "chat",
  ]);
  assert.deepEqual(await stepsOf({ id: "upload:a" }), ["chat"]);
});
