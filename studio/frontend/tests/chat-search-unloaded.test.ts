// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";

import * as tabs from "../src/features/chat/utils/chat-search-tabs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Chat = tabs.SearchableChat & { id: string };
type Found = { answer: tabs.UnloadedChatMatches; loading: boolean };

const chat = (id: string, title = "", unloadedThreadIds = [id]): Chat => ({
  id,
  userSearchText: title,
  searchText: title,
  unloadedThreadIds,
});

/** The hook over a server that holds `texts`, one per chat. */
function searcher(texts: Record<string, string>) {
  const slots: { deps?: unknown[]; value?: unknown }[] = [];
  let at = 0;
  const stale = (deps: unknown[]) => {
    const slot = (slots[at++] ??= {});
    const same = slot.deps && deps.every((dep, i) => Object.is(dep, slot.deps?.[i]));
    slot.deps = deps;
    return { slot, changed: !same };
  };
  const react = {
    useState: () => {
      const slot = (slots[at++] ??= {});
      return [slot.value, (next: unknown) => { slot.value = next; }];
    },
    useMemo: (make: () => unknown, deps: unknown[]) => {
      const { slot, changed } = stale(deps);
      if (changed) slot.value = make();
      return slot.value;
    },
    useEffect: (run: () => unknown, deps: unknown[]) => {
      const { slot, changed } = stale(deps);
      if (!changed) return;
      (slot.value as (() => void) | undefined)?.();
      slot.value = run();
    },
  };
  const asked: { terms: string[]; threadIds: string[] }[] = [];
  const state = { failures: 0 };
  const { useUnloadedChatMatches: matches } = loadWithStubs<{
    useUnloadedChatMatches: (search: string, chats: Chat[]) => Found;
  }>(new URL("../src/features/chat/hooks/use-unloaded-chat-matches.ts", import.meta.url), {
    react,
    "../api/chat-api": {
      searchChatMessages: async (terms: string[], _signal: AbortSignal, threadIds: string[]) => {
        asked.push({ terms, threadIds });
        if (state.failures-- > 0) throw new TypeError("Failed to fetch");
        return terms.map((term) => ({
          userThreadIds: threadIds.filter((id) => texts[id]?.includes(term)),
          otherThreadIds: [],
        }));
      },
    },
    "../utils/chat-search-tabs": tabs,
  });
  const render = (search: string, chats: Chat[]) => {
    at = 0;
    return matches(search, chats);
  };
  const shown = (search: string, chats: Chat[]) => {
    const { answer, loading } = render(search, chats);
    assert.equal(loading, false, search);
    return tabs.selectVisibleChats(chats, search, answer).flat().map(({ id }) => id);
  };
  return { asked, state, render, shown };
}

const pass = async (timers: TestContext["mock"]["timers"], ms: number) => {
  timers.tick(ms);
  await new Promise(setImmediate);
};
const clock = (t: TestContext) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  return t.mock.timers;
};

test("each letter typed searches only the chats that still match", async (t) => {
  const timers = clock(t);
  const chats = [chat("a"), chat("b"), chat("c", "lisbon notes"), chat("d"), { ...chat("e"), unloadedThreadIds: undefined }];
  const { asked, render, shown } = searcher({ a: "lisbon tram", b: "lists", c: "tram", d: "paris tram" });
  const seen: Record<string, string[]> = {};
  for (const search of ["lis", "lisb", "lisbon t", "lisbon tram", "tram lisbon", "tram lisbonx", "tram lisbonxy", "tram"]) {
    render(search, chats);
    await pass(timers, 150);
    seen[search] = shown(search, chats);
  }
  assert.deepEqual(seen, {
    lis: ["a", "b", "c"],
    lisb: ["a", "c"],
    "lisbon t": ["a", "c"],
    "lisbon tram": ["a", "c"],
    "tram lisbon": ["a", "c"],
    "tram lisbonx": [],
    "tram lisbonxy": [],
    tram: ["a", "c", "d"],
  });
  // Nothing is left to ask for "lisbonxy", and a word taken away widens the search again.
  assert.deepEqual(asked.map(({ threadIds }) => threadIds.join("")), ["abcd", "abc", "ac", "ac", "ac", "ac", "abcd"]);
});

test("a compare chat keeps both sides while its words are spread over them", async (t) => {
  const timers = clock(t);
  const chats = [chat("pair", "", ["left", "right"]), chat("a")];
  const { asked, render, shown } = searcher({ left: "lisbon", right: "tram", a: "lisbon" });
  for (const search of ["lisbon", "lisbon tram"]) {
    render(search, chats);
    await pass(timers, 150);
  }
  assert.deepEqual(shown("lisbon tram", chats), ["pair"]);
  assert.deepEqual(asked[1]?.threadIds, ["left", "right", "a"]);
});

test("only a whole and recent answer for the same chats narrows the next one", async (t) => {
  const timers = clock(t);
  const texts = { a: "lisbon", b: "parks" };
  const chats = [chat("a"), chat("b")];
  const { asked, state, render, shown } = searcher(texts);
  const asksAll = () => assert.deepEqual(asked.at(-1)?.threadIds, ["a", "b"]);
  render("lis", chats);
  await pass(timers, 100);
  render("lisb", chats);
  await pass(timers, 150);
  assert.equal(asked.length, 1, "a search typed over is not asked");
  asksAll();

  state.failures = 1;
  render("lisbo", chats);
  await pass(timers, 150);
  render("park", chats);
  await pass(timers, 150);
  asksAll();
  assert.deepEqual(shown("park", chats), ["b"]);

  texts.a = "lisbon parks";
  render("parks", chats);
  await pass(timers, 150);
  assert.deepEqual(asked.at(-1)?.threadIds, ["b"]);
  render("parks", [...chats]);
  await pass(timers, 150);
  asksAll();

  texts.b = "lisbon";
  const rebuilt = [...chats];
  render("li", rebuilt);
  await pass(timers, 30_000);
  render("lis", rebuilt);
  await pass(timers, 150);
  asksAll();
});

test("a word the saved text may escape twice does not narrow the next search", () => {
  const chats = [chat("a"), chat("b")];
  const none = { user: new Set<string>(), other: new Set<string>() };
  for (const word of ['say"hi', "a/b", "c:\\dir"])
    assert.equal(tabs.chatsLeftToSearch(chats, `${word} t`, { terms: [word], byTerm: [none] }), chats);
  assert.deepEqual(tabs.chatsLeftToSearch(chats, "words t", { terms: ["word"], byTerm: [none] }), []);
});
