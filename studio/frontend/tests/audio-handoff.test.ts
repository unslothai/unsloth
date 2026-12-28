// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

/** Follows one address, and says how the page was asked to turn. */
async function follow(search: Record<string, string>) {
  const turned: unknown[][] = [];
  const { useAudioHandoff } = loadWithStubs<{
    useAudioHandoff: (host: unknown) => unknown;
  }>(
    new URL(
      "../src/features/audio/hooks/use-audio-handoff.ts",
      import.meta.url,
    ),
    loose(
      {
        react,
        "@tanstack/react-router": {
          useNavigate: () => () => undefined,
          useSearch: () => search,
        },
        "../stores/audio-workspace-store": {
          useAudioWorkspaceStore: () => "speak",
        },
      },
      true,
    ),
    { relativePassthrough: true },
  );
  const openAddress = (...asked: unknown[]) => {
    turned.push(asked);
    return true;
  };
  const view = open(() => {
    useAudioHandoff({
      active: true,
      busy: null,
      busyRef: { current: null },
      openAddress,
    });
    return null;
  });
  await view.settle();
  return turned[0];
}

test("a link to a task opens the tool itself; the page's own address, as it was left", async () => {
  assert.deepEqual(await follow({ task: "text-to-speech" }), [
    "speak",
    undefined,
    false,
  ]);
  assert.deepEqual(await follow({ workflow: "speak" }), [
    "speak",
    undefined,
    true,
  ]);
  assert.deepEqual(
    await follow({ workflow: "speak", task: "text-to-speech" }),
    ["speak", undefined, true],
  );
});
