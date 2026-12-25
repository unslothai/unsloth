// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { calls } from "./helpers/toast-stub.mjs";

register("./helpers/toast-resolver.mjs", import.meta.url);
const listeners = new Map<string, () => void>();
Object.assign(globalThis, { window: { addEventListener: (name: string, run: () => void) => listeners.set(name, run) } });
const { offerUndoDelete, UNDO_DELETE_MS } = await import("../src/lib/undoable-delete.ts");
const { extended, kept, neighbour, NO_SELECTION, toggled } = await import("../src/lib/strip-selection.ts");
const { editStacks, stackMoves } = await import("../src/features/images/lib/edit-stacks.ts");

const { widened, windowAround, windowHolding } = await import("../src/lib/rail-window.ts");

const image = (id: string, source?: string) => ({ id, sources: source ? { init: { id: source } } : null }) as never as {
  id: string;
  sources: null;
};
const shape = (stacks: { image: { id: string }; versions: { id: string }[] }[]) =>
  stacks.map((stack) => [stack.image.id, stack.versions.map((version) => version.id).join("")]);

test("edits stack under the newest version, without their original too, and a loop of sources ends", () => {
  const images = [image("c", "b"), image("x"), image("b", "a"), image("a"), image("d", "a")];
  assert.deepEqual(shape(editStacks(images, true)), [["c", "cbad"], ["x", "x"]]);
  assert.equal(editStacks(images, false).length, 5);
  assert.deepEqual(shape(editStacks([image("c", "gone"), image("b", "gone")], true)), [["c", "cb"]]);
  assert.ok(editStacks([image("a", "b"), image("b", "a")], true));
});

test("a stack moved right takes along the versions it would leave in front", () => {
  const images = [image("c", "b"), image("b", "a"), image("x"), image("y"), image("a")];
  const moved = (after: string | null) => stackMoves(editStacks(images, true)[0], after, ["c", "b", "x", "y", "a"]);
  assert.deepEqual([moved("y"), moved(null)], [[["c", "y"], ["b", "c"]], [["c", null]]]);
});

test("Shift adds the tiles in between, tiles that left are dropped, and arrows stop at the ends", () => {
  const order = ["a", "b", "c", "d"];
  const range = extended(NO_SELECTION, "c", order, "a");
  assert.deepEqual([...range.ids], ["a", "b", "c"]);
  assert.deepEqual([...toggled(range, "b").ids], ["a", "c"]);
  assert.deepEqual([...kept(range, ["a", "d"]).ids], ["a"]);
  assert.deepEqual([neighbour(order, "a", 1), neighbour(order, "d", 1), neighbour(order, "a", -1)], ["b", null, null]);
});

test("a delete goes through after Undo or as the page closes, never after Undo, and is taken back if it fails", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const remove = (fail = false) => {
    const ran: string[] = [];
    offerUndoDelete("Image deleted", {
      undo: async () => void ran.push("undo"),
      commit: async (leaving) => {
        ran.push(leaving ? "leaving" : "commit");
        if (fail) throw new Error("disk full");
      },
    });
    const undo = calls.filter((call) => call.kind === "default").at(-1)?.options?.action?.onClick;
    return { ran, undo: () => undo?.() };
  };
  const undone = remove();
  undone.undo();
  const failed = remove(true);
  t.mock.timers.tick(UNDO_DELETE_MS);
  const closing = remove();
  listeners.get("pagehide")?.();
  await new Promise((done) => setImmediate(done));
  assert.deepEqual([undone.ran, failed.ran, closing.ran], [["undo"], ["commit", "undo"], ["leaving"]]);
});

test("the viewer's thumbnails open a page around the picture, grow by a page and follow a jump", () => {
  const open = windowAround(50, 100);
  assert.deepEqual([open, windowAround(99, 100), windowAround(3, 7)], [{ from: 40, to: 60 }, { from: 80, to: 100 }, { from: 0, to: 7 }]);
  assert.deepEqual(widened(open, "before", 100), { from: 20, to: 60 });
  assert.equal(windowHolding(open, 59, 100), open);
  assert.deepEqual([windowHolding(open, 80, 100), windowHolding(open, 2, 10)], [{ from: 70, to: 90 }, { from: 0, to: 10 }]);
});
