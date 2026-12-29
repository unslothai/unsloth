// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

const START = "const refreshStatus = useCallback(";
const readers = (["images", "video"] as const).map((name) => {
  const page = readSrc(`features/${name}/${name}-page.tsx`);
  const from = page.indexOf(START) + START.length;
  return [name, stripTypeScriptTypes(`(${page.slice(from, page.indexOf("}, [setStatusIfNewest]);", from))}})`)] as const;
});

/** The page's own status read, against a server that gives these answers in turn. */
function open(reader: string, answers: (string | null | Error)[]) {
  const shown: (string | null)[] = [];
  const waits: (() => void)[] = [];
  let asked = 0;
  const statusTicket = { current: 0 };
  const isMounted = { current: true };
  const pageActive = { current: true };
  const getStatus = async () => {
    const answer = answers[Math.min(asked++, answers.length - 1)];
    if (answer instanceof Error) throw answer;
    return answer;
  };
  const world = {
    pendingUnload: { current: null },
    statusTicket,
    isMounted,
    pageActive,
    STATUS_RETRY_MS: 1000,
    ownDiffusionStatus: (status: unknown) => status,
    setStatusIfNewest: (ticket: number, model: string | null) => {
      if (ticket === statusTicket.current) shown.push(model);
    },
    getDiffusionStatus: getStatus,
    getVideoStatus: getStatus,
    setTimeout: (again: () => void) => waits.push(again),
  };
  const refresh = new Function(...Object.keys(world), `return ${reader}`)(...Object.values(world)) as () => Promise<unknown>;
  const later = async () => {
    for (const again of waits.splice(0)) again();
    await new Promise((done) => setImmediate(done));
  };
  return { refresh, later, shown, waits, isMounted, pageActive, asked: () => asked };
}

const DOWN = new Error("Failed to fetch");

for (const [name, reader] of readers) {
  test(`${name}: the status is asked again until Studio is back, then the page shows that no model is loaded`, async () => {
    const tab = open(reader, [DOWN, DOWN, null]);
    await tab.refresh();
    assert.deepEqual(tab.shown, []);
    await tab.later();
    await tab.later();
    assert.deepEqual(tab.shown, [null]);
    assert.equal(tab.waits.length, 0);
    assert.equal(tab.asked(), 3);
  });

  test(`${name}: a status that was answered is not asked again`, async () => {
    const tab = open(reader, ["klein"]);
    await tab.refresh();
    assert.deepEqual([tab.shown, tab.waits.length], [["klein"], 0]);
  });

  test(`${name}: a newer read ends the older one's asking`, async () => {
    const tab = open(reader, [DOWN, "klein"]);
    await tab.refresh();
    await tab.refresh();
    await tab.later();
    assert.deepEqual([tab.shown, tab.asked()], [["klein"], 2]);
  });

  test(`${name}: a page that is left or closed stops asking`, async () => {
    for (const gone of ["isMounted", "pageActive"] as const) {
      const tab = open(reader, [DOWN]);
      await tab.refresh();
      tab[gone].current = false;
      await tab.later();
      assert.deepEqual([tab.asked(), tab.waits.length], [1, 0]);
    }
  });
}
