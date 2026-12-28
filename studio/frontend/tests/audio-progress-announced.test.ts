// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

Object.assign(globalThis, { document: { activeElement: null, body: {} } });

const load = (file: string) =>
  loadWithStubs<Record<string, (props: Record<string, unknown>) => unknown>>(
    new URL(`../src/features/audio/simple/${file}`, import.meta.url),
    loose({
      react,
      "react/jsx-runtime": jsxRuntime,
      "../records/getting-ready": { modelLabel: (id: string) => id },
    }),
  );

const words = (node: unknown): string =>
  Array.isArray(node)
    ? node.map(words).join("")
    : typeof node === "string" || typeof node === "number"
      ? `${node}`
      : words(
          (node as { props?: { children?: unknown } } | null)?.props
            ?.children ?? "",
        );

/** What a screen reader is told of by itself, and all there is to see. */
async function drawn(
  component: (props: Record<string, unknown>) => unknown,
  props: Record<string, unknown>,
) {
  const view = open(component, () => props);
  await view.settle();
  const told = ["p", "span"].flatMap((tag) =>
    view.find(tag, { role: "status" }),
  );
  return {
    told: told.map(({ props: { children } }) => words(children)).join("|"),
    seen: words(component(props)),
  };
}

test("a download is left to its own box, and a pressed clip says it waits", async () => {
  const { Getting } = load("box.tsx");
  const at = (waits: boolean, now: object) =>
    drawn(Getting, {
      waits,
      getting: { id: "Pocket", since: 1, opening: false, line: "Looking it up", onStop: null, ...now },
    });
  assert.equal((await at(false, { downloading: true })).seen, "");
  assert.match((await at(true, { downloading: true })).told, /starts by itself/);
  assert.equal((await at(false, { downloading: false })).told, "Looking it up…");
});

test("neither is the percent of a transcript being written", async () => {
  const { Box } = load("box.tsx");
  const at = (percent: number | null) =>
    drawn(Box, {
      run: {
        verb: "Write it down",
        ready: true,
        making: { status: "Writing it down", percent, onStop: null },
      },
      asked: null,
      getting: null,
    });
  for (const percent of [null, 4, 41.6])
    assert.equal((await at(percent)).told, "Writing it down");
  assert.match((await at(41.6)).seen, /Writing it down, 42%/);
});
