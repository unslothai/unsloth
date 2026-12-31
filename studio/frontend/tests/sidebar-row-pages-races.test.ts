// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import type * as RowPagesModule from "../src/features/chat/hooks/use-sidebar-row-pages.ts";
import { RowPager } from "../src/features/chat/utils/sidebar-row-pager.ts";
import * as rowQuery from "../src/features/chat/utils/sidebar-row-query.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { readSrc } from "./helpers/kit.ts";

type Row = { id: string; projectId?: string | null; updatedAt: number };
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

function offsetPage<T>(list: T[], limit: number, cursor: string | null) {
  const offset = cursor ? Number(cursor) : 0;
  const end = offset + limit;
  return {
    rows: list.slice(offset, end),
    nextCursor: end < list.length ? String(end) : null,
    hasMore: end < list.length,
    total: list.length,
  };
}

test("a retry after a failed query change re-reads the new query from the top", async () => {
  const lists: Record<string, Row[]> = {
    a: Array.from({ length: 100 }, (_, i) => ({ id: `a${i}`, updatedAt: 0 })),
    b: Array.from({ length: 100 }, (_, i) => ({ id: `b${i}`, updatedAt: 0 })),
  };
  let failNext = false;
  const pager = new RowPager<string, Row>(
    async (query, limit, cursor) => {
      if (failNext) {
        failNext = false;
        throw new Error("offline");
      }
      return offsetPage(lists[query], limit, cursor);
    },
    "a",
    "a",
    { initialLimit: 20, pageSize: 20 },
  );
  await pager.start();
  failNext = true;
  await pager.setQuery("b", "b");
  assert.ok(pager.getState().error);
  await pager.retry();
  const ids = pager.getState().rows.map((row) => row.id);
  assert.equal(ids[0], "b0");
  assert.ok(ids.every((id) => id.startsWith("b")), "rows mix the old and new query");
});

test("a read replaced by a refresh stops asking the server", async () => {
  const all = Array.from({ length: 2000 }, (_, i) => ({ id: `c${i}`, updatedAt: 0 }));
  const calls: (string | null)[] = [];
  const pager = new RowPager<unknown, Row>(
    async (_query, limit, cursor) => {
      calls.push(cursor);
      await tick();
      return offsetPage(all, limit, cursor);
    },
    {},
    "q",
    { initialLimit: 20, pageSize: 20 },
  );
  await pager.start();
  calls.length = 0;
  const selectAll = pager.loadAll();
  await tick();
  void pager.refresh();
  await selectAll;
  assert.ok(calls.length <= 12, `the list was walked twice: ${calls.length} requests`);
});

/** The hook under a minimal React: state cells by call order, effects re-run on changed deps. */
function hookHarness(
  fetchSidebarRows: (request: { limit: number; cursor: string | null } & rowQuery.SidebarRowQuery) => unknown,
  slots: Record<string, { query: rowQuery.SidebarRowQuery }> = { recents: { query: rowQuery.sidebarRowQuery({}) } },
) {
  (globalThis as { window?: unknown }).window = new EventTarget();
  const cells: { v: unknown }[] = [];
  let at = 0;
  const cell = <T>(init: () => T): { v: T } => {
    const i = at++;
    if (!(i in cells)) cells[i] = { v: init() };
    return cells[i] as { v: T };
  };
  const react = {
    useRef: (value: unknown) => cell(() => ({ current: value })).v,
    useReducer: () => [0, () => {}],
    useMemo: (fn: () => unknown) => fn(),
    useEffect: (fn: () => unknown, deps?: unknown[]) => {
      const c = cell<{ deps?: unknown[] } | null>(() => null);
      const same =
        c.v?.deps && deps && deps.every((dep, k) => Object.is(dep, c.v?.deps?.[k]));
      if (!same) {
        c.v = { deps };
        fn();
      }
    },
  };
  const mod = loadWithStubs<typeof RowPagesModule>(
    new URL("../src/features/chat/hooks/use-sidebar-row-pages.ts", import.meta.url),
    {
      react,
      "@/features/auth": { getAuthSessionEpoch: () => 0 },
      "../api/chat-api": { CHAT_HISTORY_UPDATED_EVENT: "history", fetchSidebarRows },
      "../utils/chat-history-storage": {
        listStoredChatThreads: async () => [],
        settleLegacyChatImport: async () => true,
      },
      "../utils/repair-legacy-chat-titles": { repairLegacyChatTitles: async () => 0 },
      "../utils/chat-thread-tombstones": { isChatThreadDeleted: () => false, noteThreadsListed: () => {} },
      "../utils/remote-history-watch": { watchRemoteHistory: () => () => {} },
      "../utils/sidebar-row-pager": { RowPager },
      "../utils/sidebar-row-query": rowQuery,
      "./use-chat-sidebar-items": { groupThreads: () => [] },
    },
  );
  const render = () => {
    at = 0;
    return mod.useSidebarRowPages(slots, true).lists.recents;
  };
  return { render, onSidebarRowsDrawn: mod.onSidebarRowsDrawn };
}

function sidebarRows(ids: string[]) {
  return ids.map((id) => ({
    id,
    type: "single",
    threadIds: [id],
    title: "",
    createdAt: 0,
    updatedAt: 0,
  }));
}

test("an empty first page can recover from the sidebar without a history event", async () => {
  let attempts = 0;
  const { render } = hookHarness(async () => {
    if (++attempts === 1) throw new TypeError("Failed to fetch");
    return offsetPage(sidebarRows(["saved"]), 20, null);
  });
  render();
  await tick();
  const failed = render();
  assert.ok(failed.error);
  assert.equal(failed.hasMore, false);
  await failed.retry();
  assert.equal(render().error, null);
  assert.deepEqual(render().rows.map((row) => row.id), ["saved"]);
  const sidebar = readSrc("components/app-sidebar.tsx");
  assert.ok(sidebar.includes("renderChatListStatus(recentsPages)"));
  assert.ok(sidebar.includes("onClick={pages.retry}"));
  assert.ok(sidebar.includes("onClick={retryProjects}"));
});

test("a history change during a list's first load is not lost", async () => {
  let server = ["old"];
  let release = () => {};
  let gate: Promise<void> | null = new Promise((resolve) => {
    release = resolve;
  });
  const { render } = hookHarness(async () => {
    const snapshot = sidebarRows(server);
    if (gate) await gate;
    return { rows: snapshot, nextCursor: null, hasMore: false, total: snapshot.length };
  });
  render();
  await tick();
  server = ["new", "old"];
  window.dispatchEvent(new Event("history"));
  await new Promise((resolve) => setTimeout(resolve, 350));
  gate = null;
  release();
  await new Promise((resolve) => setTimeout(resolve, 50));
  assert.deepEqual(
    render().rows.map((row) => row.id),
    ["new", "old"],
  );
});

test("a scroll after one failed page asks for that page again", async () => {
  let failNext = false;
  const { render } = hookHarness(async ({ limit, cursor }) => {
    if (failNext) {
      failNext = false;
      throw new Error("offline");
    }
    const offset = cursor ? Number(cursor) : 0;
    const end = offset + limit;
    return {
      rows: sidebarRows(Array.from({ length: limit }, (_, i) => `c${offset + i}`)),
      nextCursor: String(end),
      hasMore: end < 100,
      total: 100,
    };
  });
  render();
  await new Promise((resolve) => setTimeout(resolve, 10));
  failNext = true;
  await render().loadMore();
  await render().loadMore();
  assert.equal(render().rows.length, 40);
});

test("Select All's full read rejects when a page fails, so no partial list is taken for all", async () => {
  let calls = 0;
  const { render } = hookHarness(async ({ limit, cursor }) => {
    calls += 1;
    if (calls === 2) throw new Error("offline");
    const offset = cursor ? Number(cursor) : 0;
    const end = offset + limit;
    return {
      rows: sidebarRows(Array.from({ length: limit }, (_, i) => `c${offset + i}`)),
      nextCursor: String(end),
      hasMore: end < 100,
      total: 100,
    };
  });
  render();
  await new Promise((resolve) => setTimeout(resolve, 10));
  await assert.rejects(render().loadAll());
});

for (const outcome of ["answers", "fails"]) {
  test(`a reload waits for the sidebar's lists, until the read ${outcome}`, async () => {
    let settle = () => {};
    const gate = new Promise<void>((resolve) => {
      settle = resolve;
    });
    const { render, onSidebarRowsDrawn } = hookHarness(async () => {
      await gate;
      if (outcome === "fails") throw new Error("offline");
      return offsetPage(sidebarRows(["saved"]), 20, null);
    });
    render();
    const calls: string[] = [];
    onSidebarRowsDrawn(() => calls.push("shown"));
    onSidebarRowsDrawn(() => calls.push("cancelled"))();
    await new Promise((resolve) => setTimeout(resolve, 100));
    assert.deepEqual(calls, []);
    settle();
    await new Promise((resolve) => setTimeout(resolve, 150));
    assert.deepEqual(calls, ["shown"]);
  });
}

test("a chat that moves up the list leaves the other rows' objects as they were", async () => {
  let server = sidebarRows(["a", "b", "c"]);
  const pager = new RowPager<unknown, Row>(async (_query, limit, cursor) => offsetPage(structuredClone(server), limit, cursor), {}, "q", {
    initialLimit: 20,
    pageSize: 20,
  });
  await pager.start();
  const [a, b, c] = pager.getState().rows;
  server = [{ ...server[2], updatedAt: 9 }, server[0], server[1]];
  await pager.refresh();
  const rows = pager.getState().rows;
  assert.deepEqual(rows.map((row) => row.id), ["c", "a", "b"]);
  assert.ok(rows[1] === a && rows[2] === b, "an unchanged chat has a new object, so its row is drawn again");
  assert.ok(rows[0] !== c && rows[0].updatedAt === 9);
});

test("a saved message asks again only for the lists that can hold its chat", async () => {
  const chats = [
    ...sidebarRows(["plain", "pinned", "filed", "napping"]),
    { ...sidebarRows(["inA"])[0], projectId: "A" },
    { ...sidebarRows(["inB"])[0], projectId: "B" },
    { ...sidebarRows(["pair"])[0], type: "compare", threadIds: ["left", "right"] },
  ].map((row) => (row.id === "napping" ? { ...row, sleepEvent: "run" } : row));
  const q = rowQuery.sidebarRowQuery;
  const excludeIds = ["pinned", "filed"];
  const slots = {
    recents: { query: q({ unfiledOnly: true, excludeIds }) },
    pinned: { query: q({ includeIds: ["pinned"] }) },
    active: { query: q({ includeIds: ["inA"] }) },
    sleeping: { query: q({ sleeping: true }) },
    "section:s": { query: q({ includeIds: ["filed"] }) },
    "folder:A": { query: q({ projectId: "A", excludeIds }) },
    "folder:B": { query: q({ projectId: "B", excludeIds }) },
  };
  const nameOf = new Map(Object.entries(slots).map(([name, { query }]) => [rowQuery.sidebarRowQueryKey(query), name]));
  let asked: string[] = [];
  const { render } = hookHarness(async ({ limit, cursor, ...query }) => {
    asked.push(nameOf.get(rowQuery.sidebarRowQueryKey(query)) ?? "?");
    return offsetPage(rowQuery.applySidebarRowQuery(chats, query), limit, cursor);
  }, slots);
  render();
  await tick();
  const after = async (...saved: (string | undefined)[]) => {
    asked = [];
    for (const savedMessageThreadId of saved) {
      window.dispatchEvent(new CustomEvent("history", { detail: { savedMessageThreadId } }));
    }
    await new Promise((resolve) => setTimeout(resolve, 330));
    return asked.sort();
  };
  const all = [...nameOf.values()].sort();
  assert.deepEqual(asked.sort(), all);
  assert.deepEqual(await after("plain"), ["recents"]);
  assert.deepEqual(await after("inA"), ["active", "folder:A"]);
  assert.deepEqual(await after("inB", "pinned"), ["folder:B", "pinned"]);
  assert.deepEqual(await after("filed"), ["section:s"]);
  assert.deepEqual(await after("napping"), ["recents", "sleeping"], "a message wakes a sleeping chat");
  // A chat no list holds, a compare pane, and any other change: everything is asked again.
  for (const saved of [["new"], ["left"], [undefined], ["plain", undefined], [undefined, "plain"]]) {
    assert.deepEqual(await after(...saved), all, JSON.stringify(saved));
  }
});
