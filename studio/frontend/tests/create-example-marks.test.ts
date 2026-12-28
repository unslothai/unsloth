// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";

import type * as Marks from "../src/features/create/example-marks.ts";
import { installLocalStorageFake } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { fireWindowEvent } = installLocalStorageFake();
const SIGNED_OUT = "unsloth:auth-session-cleared";

type Toast = { message: string; action?: { onClick: () => void } };

function page(stored: Record<string, string> = {}) {
  const server = { stored, broken: false, empty: false };
  const toasts: Toast[] = [];
  const toast = Object.assign(
    (message: string, options: object = {}) =>
      void toasts.push({ message, ...options }),
    { error: (message: string) => void toasts.push({ message }) },
  );
  const authFetch = async (_url: string, init?: RequestInit) => {
    await Promise.resolve();
    if (server.broken) return new Response("", { status: 500 });
    if (server.empty) return Response.json({});
    if (init?.body)
      for (const [id, mark] of Object.entries(
        JSON.parse(String(init.body)).examples as Record<string, string | null>,
      )) {
        if (mark === null) delete server.stored[id];
        else server.stored[id] = mark;
      }
    return Response.json({ examples: { ...server.stored } });
  };
  const marks = loadWithStubs<typeof Marks>(
    new URL("../src/features/create/example-marks.ts", import.meta.url),
    {
      react: { useEffect: () => undefined },
      zustand,
      "@/features/auth": { AUTH_SESSION_CLEARED_EVENT: SIGNED_OUT, authFetch },
      "@/lib/toast": { toast },
    },
  );
  return {
    ...marks,
    server,
    toasts,
    now: () => marks.useExampleMarks.getState().marks,
  };
}
const settled = () => new Promise((resolve) => setTimeout(resolve, 5));

test("Undo brings back only the example it is for, with its star", async () => {
  const { loadExampleMarks, removeExample, markExamples, toasts, now, server } =
    page({ fox: "starred" });
  await loadExampleMarks();
  await removeExample("fox");
  await removeExample("cat");
  await markExamples({ cake: "starred" });
  toasts[0].action?.onClick();
  await settled();
  const expected = { fox: "starred", cat: "removed", cake: "starred" };
  assert.deepEqual(now(), expected);
  assert.deepEqual(server.stored, expected);
});

test("many go at once, and one Undo brings them all back as they were", async () => {
  const { loadExampleMarks, removeExamples, toasts, now, server } = page({
    fox: "starred",
  });
  await loadExampleMarks();
  await removeExamples([]);
  assert.equal(toasts.length, 0);
  await removeExamples(["fox", "cat", "cake"]);
  assert.deepEqual(now(), { fox: "removed", cat: "removed", cake: "removed" });
  assert.deepEqual(
    toasts.map(({ message }) => message),
    ["3 images deleted"],
  );
  toasts[0].action?.onClick();
  await settled();
  assert.deepEqual(now(), { fox: "starred" });
  assert.deepEqual(server.stored, { fox: "starred" });
});

test("a change the server refuses is taken back, and nothing else is", async () => {
  const { loadExampleMarks, markExamples, server, now, toasts } = page({
    fox: "starred",
  });
  await loadExampleMarks();
  await markExamples({ cat: "starred" });
  server.broken = true;
  assert.equal(await markExamples({ fox: null }), false);
  assert.deepEqual(now(), { fox: "starred", cat: "starred" });
  assert.match(toasts[0].message, /Could not save/);
});

test("an answer without examples keeps the marks, and the page can draw", async () => {
  const { loadExampleMarks, markExamples, server, now } = page({});
  server.empty = true;
  await loadExampleMarks();
  assert.deepEqual(now(), {});
  assert.equal(await markExamples({ fox: "starred" }), false);
  assert.deepEqual(now(), {});
  server.empty = false;
  assert.equal(await markExamples({ fox: "starred" }), true);
  assert.deepEqual(now(), { fox: "starred" });
});

test("signing out leaves no stars for the next account", async () => {
  const { loadExampleMarks, useExampleMarks, now } = page({ fox: "starred" });
  await loadExampleMarks();
  assert.deepEqual(now(), { fox: "starred" });
  fireWindowEvent(SIGNED_OUT, {});
  assert.deepEqual(useExampleMarks.getState(), { marks: {}, loaded: false });
});
