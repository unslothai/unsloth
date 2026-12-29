// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as zustand from "zustand";
import * as middleware from "zustand/middleware";

import * as sideChat from "../src/features/chat/lib/side-chat.ts";
import * as history from "../src/features/chat/stores/side-chat-history.ts";
import { ACCOUNT_DATABASES, BROWSER_ACCOUNT_KEY, sameBrowserAccount } from "../src/lib/account-transition.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { bindSideChatTab: bind, releaseSideChatTab: release, restoreSideChatTab: restore, useSideChatHistory: store } = history;
const save = (id: string, chat: string, extra = {}) => history.saveSideChat({ id, chat, title: id, updatedAt: 1, repo: { messages: [] }, ...extra });
const ids = (sessions: { id: string }[]) => sessions.map(({ id }) => id);
const closed = (chat: string) => ids(history.closedSideChats(store.getState(), chat));
const stored = () => history.storedSideChats(store.getState());

test.beforeEach(() => store.setState({ sessions: [], open: {} }));

test("side chats are offered only in their own chat, newest first, up to ten, and not while a tab shows them", () => {
  for (let index = 0; index < 12; index++) save(`s${index}`, "single:a");
  bind("tab1", "s11");
  assert.deepEqual(closed("single:a"), Array.from({ length: 9 }, (_, index) => `s${10 - index}`));
});

test("deleting the last turn cannot restore the old session and leaves siblings alone", () => {
  save("s1", "single:a");
  save("s2", "single:a");
  bind("tab", "s1");
  history.clearSideChatMessages("tab", () => assert.equal(store.getState().open.tab, undefined));
  assert.deepEqual(closed("single:a"), ["s2"]);
  assert.deepEqual(ids(stored().sessions), ["s2"]);
});

test("a failed clear keeps the side chat bound and saved", () => {
  save("s1", "single:a");
  bind("tab", "s1");
  assert.throws(() => history.clearSideChatMessages("tab", () => { throw Error("import failed"); }));
  assert.equal(store.getState().open.tab, "s1");
  assert.deepEqual(ids(stored().sessions), ["s1"]);
});

test("a reopened tab takes back its side chat, unless another tab shows it", () => {
  save("s1", "single:a");
  bind("tab1", "s1");
  release("tab1");
  for (const tab of ["tab2", "tab3"]) restore(tab, "tab1");
  assert.deepEqual(store.getState().open, { tab2: "s1" });
});

test("side chats follow a new chat to its saved id and go when it is deleted", () => {
  save("n1", "new:x");
  history.adoptSideChats("new:x", "single:x");
  assert.deepEqual([closed("new:x"), closed("single:x")], [[], ["n1"]]);
  history.forgetSideChats("single:x");
  assert.deepEqual(closed("single:x"), []);
});

test("a temporary chat's side chats never reach storage, even when one save is temporary and others are not", () => {
  save("kept", "single:kept");
  for (const extra of [{}, { temporary: true }, {}]) save("n1", "new:x", extra);
  bind("tab", "n1");
  assert.equal(history.tabSideChatTemporary("tab"), true);
  assert.deepEqual([ids(stored().sessions), Object.keys(stored())], [["kept"], ["sessions"]]);
});

test("another window's saves and deletions arrive, and this window's unsaved side chats stay", () => {
  save("mine", "single:a");
  save("temp", "single:t", { temporary: true });
  const { sessions } = store.getState();
  assert.deepEqual(ids(history.mergeSideChats([{ ...sessions[1], id: "theirs", updatedAt: 5 }], sessions)), ["theirs", "temp"]);
});

test("a deleted side chat leaves storage, and Undo puts it back in place", () => {
  ["old", "mid", "new"].forEach((id, updatedAt) => save(id, "single:a", { updatedAt }));
  const undo = history.deleteSideChat("mid");
  assert.deepEqual(ids(stored().sessions), ["new", "old"]);
  undo();
  assert.deepEqual(closed("single:a"), ["new", "mid", "old"]);
});

type Session = history.SideChatSession;
type Row = { id: string };
const KEY = "unsloth_side_chat_history";
const SIDE_CHATS_DATABASE = "unsloth-side-chats";
const photo = (text: string, chars = 3_400_000) => ({ messages: [{ message: { id: text, content: [{ type: "text", text }, { type: "image", image: "x".repeat(chars) }] } }] });
const settle = async () => {
  for (let turn = 0; turn < 50; turn++) await new Promise(setImmediate);
};

function browser() {
  const disk = { sessions: new Map<string, Row>(), repos: new Map<string, Row>() };
  const local = new Map<string, string>();
  const state = { database: "works" as "works" | "missing" | "stuck" | "full", switching: false, reading: Promise.resolve() };
  const channels = new Set<{ onmessage?: (event: { data: unknown }) => void }>();
  const answer = async <T>(read: () => T, writes = false): Promise<T> => {
    if (state.database === "stuck") return new Promise<never>(() => {});
    if (state.database === "missing" || (writes && state.database === "full")) throw new Error(state.database);
    return structuredClone(read());
  };
  const table = (rows: Map<string, Row>) => ({
    toArray: () => answer(() => [...rows.values()]),
    get: (id: string) => answer(() => rows.get(id)),
    bulkGet: (ids: string[]) => answer(() => ids.map((id) => rows.get(id))),
    put: (row: Row) => answer(() => void rows.set(row.id, row), true),
    bulkDelete: (ids: string[]) => answer(() => ids.forEach((id) => rows.delete(id)), true),
  });
  class Dexie {
    sessions = { ...table(disk.sessions), bulkGet: (ids: string[]) => state.reading.then(() => answer(() => ids.map((id) => disk.sessions.get(id)))) };
    repos = { ...table(disk.repos), get: (id: string) => state.reading.then(() => answer(() => disk.repos.get(id))) };
    version = () => ({ stores() {} });
    transaction = (_mode: string, _one: unknown, _two: unknown, run: () => unknown) => run();
  }
  class Channel {
    onmessage?: (event: { data: unknown }) => void;
    constructor() {
      channels.add(this);
    }
    postMessage(data: unknown) {
      for (const other of channels) if (other !== this) setImmediate(() => other.onmessage?.({ data }));
    }
  }
  const storage = (rows: Map<string, string>) => ({
    getItem: (key: string) => rows.get(key) ?? null,
    setItem: (key: string, value: string) => void rows.set(key, value),
    removeItem: (key: string) => void rows.delete(key),
  });
  const open = (tabs = new Map<string, string>()) => {
    const listeners = new Map<string, ((event: unknown) => void)[]>();
    Object.assign(globalThis, {
      localStorage: storage(local),
      sessionStorage: storage(tabs),
      BroadcastChannel: Channel,
      addEventListener: (type: string, run: (event: unknown) => void) => listeners.set(type, [...(listeners.get(type) ?? []), run]),
    });
    const page = loadWithStubs<typeof history>(new URL("../src/features/chat/stores/side-chat-history.ts", import.meta.url), {
      dexie: { default: Dexie },
      zustand,
      "zustand/middleware": middleware,
      "../../../lib/account-transition.ts": {
        BROWSER_ACCOUNT_KEY,
        SIDE_CHATS_DATABASE,
        accountTransitionPending: () => state.switching,
        sameBrowserAccount: (since: string | null) => sameBrowserAccount(since, localStorage),
      },
      "../lib/side-chat.ts": sideChat,
    });
    return {
      ...page,
      add: (id: string, extra: Partial<Session> = {}) => page.saveSideChat({ id, chat: "single:a", title: id, updatedAt: 1, repo: { messages: [] }, ...extra }),
      ids: () => ids(page.useSideChatHistory.getState().sessions),
      fire: (type: string, event = {}) => listeners.get(type)?.forEach((run) => run(event)),
      close: () => channels.clear(),
    };
  };
  const start = async (tabs?: Map<string, string>) => {
    const page = open(tabs);
    await settle();
    return page;
  };
  return { disk, local, state, open, start };
}

const globals = ["localStorage", "sessionStorage", "BroadcastChannel", "addEventListener"].map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const);
test.afterEach(() => {
  for (const [name, before] of globals) {
    if (before) Object.defineProperty(globalThis, name, before);
    else delete (globalThis as Record<string, unknown>)[name];
  }
});

test("side chats with photos are all there after a reload, with what was already saved", async () => {
  const { start } = browser();
  const page = await start();
  page.add("photo", { repo: { messages: [] }, updatedAt: 1 });
  await settle();
  page.add("photo", { repo: photo("what is this"), updatedAt: 9 });
  for (let index = 0; index < 5; index++) page.add(`shot${index}`, { chat: "single:b", repo: photo("shot", 515_000), updatedAt: index });
  await settle();
  const again = await start();
  assert.deepEqual(again.ids(), ["photo", "shot4", "shot3", "shot2", "shot1", "shot0"]);
  assert.equal(again.useSideChatHistory.getState().sessions[0]?.repo, undefined, "read when it is opened");
  assert.deepEqual((await again.loadSideChat("photo"))?.repo, photo("what is this"));
});

test("side chats saved by an earlier version move over once, newer ones win, and a deleted one comes back only with Undo", async () => {
  const { disk, local, state, start } = browser();
  const old = (id: string, updatedAt: number, text: string) => ({ id, chat: "single:a", title: id, updatedAt, repo: { messages: [{ message: { content: [{ type: "text", text }] } }] } });
  const sessions = [old("a", 3, "a"), old("b", 2, "b")];
  local.set(KEY, JSON.stringify({ state: { sessions }, version: 0 }));
  state.database = "full";
  const stopped = await start();
  assert.deepEqual([stopped.ids(), JSON.parse(local.get(KEY)!).state.sessions], [["a", "b"], sessions], "nothing is lost when they cannot move");
  state.database = "works";
  disk.sessions.set("b", { ...old("b", 1, "older"), repo: undefined } as Row);
  const page = await start();
  assert.deepEqual([page.ids(), local.has(KEY)], [["a", "b"], false]);
  assert.deepEqual((await page.loadSideChat("b"))?.repo, old("b", 2, "b").repo);
  const undo = page.deleteSideChat("a");
  await settle();
  assert.deepEqual((await start()).ids(), ["b"]);
  undo();
  await settle();
  const again = await start();
  assert.deepEqual([again.ids(), (await again.loadSideChat("a"))?.repo], [["a", "b"], old("a", 3, "a").repo]);
});

test("without a database, side chats stay in localStorage as before", async (t) => {
  const { local, state, open, start } = browser();
  state.database = "missing";
  const [page, other] = [await start(), await start()];
  page.add("one");
  page.add("big", { repo: photo("too big for localStorage") });
  other.fire("storage", { key: KEY });
  assert.deepEqual([page.ids(), other.ids()], [["big", "one"], ["one"]]);
  assert.deepEqual((await start()).ids(), ["one"]);
  page.forgetSideChats("single:a");
  other.fire("storage", { key: KEY });
  assert.deepEqual([local.has(KEY), other.ids()], [false, []]);

  other.add("two");
  state.database = "stuck";
  t.mock.timers.enable({ apis: ["setInterval"] });
  const waiting = open();
  assert.equal(waiting.useSideChatHistory.getState().ready, false);
  t.mock.timers.tick(10_000);
  assert.deepEqual([waiting.useSideChatHistory.getState().ready, waiting.ids()], [true, ["two"]]);
});

test("two windows keep each other's side chats and follow each other's changes", async () => {
  const { start } = browser();
  const [one, two] = [await start(), await start()];
  one.add("mine", { updatedAt: 1 });
  two.add("theirs", { updatedAt: 2, repo: photo("theirs") });
  two.add("temp", { chat: "single:t", temporary: true, updatedAt: 3 });
  await settle();
  assert.deepEqual([one.ids(), two.ids()], [["theirs", "mine"], ["temp", "theirs", "mine"]]);
  one.deleteSideChat("mine");
  one.adoptSideChats("single:a", "single:b");
  await settle();
  assert.deepEqual(two.useSideChatHistory.getState().sessions.map(({ id, chat }) => [id, chat]), [["temp", "single:t"], ["theirs", "single:b"]]);
  const later = await start();
  assert.deepEqual(later.ids(), ["theirs"], "a temporary side chat is never written");
  assert.deepEqual((await later.loadSideChat("theirs"))?.repo, photo("theirs"));
});

test("a chat deleted while its side chats are still being read takes them with it, and the others stay", async () => {
  const { open, start } = browser();
  const page = await start();
  page.add("gone", { chat: "single:gone" });
  page.add("kept", { chat: "single:kept" });
  await settle();
  const early = open();
  early.forgetSideChats("single:gone");
  await settle();
  assert.deepEqual([early.ids(), (await start()).ids()], [["kept"], ["kept"]]);
});

test("closing the page keeps what the database had no time for, also beside a photo", async () => {
  const { disk, local, state, start } = browser();
  const [asked] = photo("what is this").messages;
  const question = { ...asked, message: { ...asked.message, id: "q" } };
  const answer = { message: { id: "a", content: [{ type: "text", text: "It is a" }] } };
  const page = await start();
  page.add("photo", { repo: { messages: [question] } });
  page.add("deleted");
  await settle();
  const leave = async (updatedAt: number) => {
    state.database = "stuck";
    page.deleteSideChat("deleted");
    page.fire("pagehide");
    page.add("photo", { repo: { messages: [question, answer] }, updatedAt });
    page.add("half", { updatedAt: updatedAt + 1 });
    await settle();
    page.close();
    state.database = "works";
    const next = await start();
    assert.equal(local.has(KEY), false);
    return next;
  };
  const next = await leave(2);
  assert.deepEqual(next.ids(), ["half", "photo"]);
  assert.deepEqual((await next.loadSideChat("photo"))?.repo, { messages: [question, answer] });

  disk.repos.clear();
  disk.sessions.clear();
  assert.deepEqual((await leave(3)).ids(), ["half"], "one deleted in another window stays deleted");
});

test("a reloaded tab shows its side chat, whatever the page it left still did", async () => {
  const { start } = browser();
  const tabs = new Map<string, string>();
  const page = await start(tabs);
  page.add("photo", { repo: photo("mine") });
  page.bindSideChatTab("tab", "photo");
  await settle();
  page.fire("pagehide");
  page.releaseSideChatTab("tab");
  const { open, sessions } = (await start(tabs)).useSideChatHistory.getState();
  assert.deepEqual([open, sessions[0]?.repo], [{ tab: "photo" }, photo("mine")]);
});

test("a full database keeps the version it had, and the next account gets no side chats", async () => {
  const { disk, state, start } = browser();
  const page = await start();
  page.add("photo", { repo: { messages: [] } });
  await settle();
  state.database = "full";
  page.add("photo", { repo: photo("no room"), updatedAt: 2 });
  await settle();
  assert.deepEqual([page.ids(), (await start()).ids()], [["photo"], ["photo"]]);
  state.database = "works";
  state.switching = true;
  page.add("late", { updatedAt: 3 });
  await settle();
  assert.deepEqual([...disk.sessions.keys()], ["photo"]);
  assert.ok((ACCOUNT_DATABASES as readonly string[]).includes(SIDE_CHATS_DATABASE));
});

test("a window left open across an account switch writes nothing for the next account", async () => {
  const { disk, local, state, start } = browser();
  local.set(BROWSER_ACCOUNT_KEY, "account:a1:alice");
  const page = await start();
  state.database = "full";
  page.add("secret");
  await settle();
  local.clear();
  local.set(BROWSER_ACCOUNT_KEY, "account:b1:bob");
  state.database = "works";
  page.add("late", { updatedAt: 2 });
  await settle();
  page.fire("pagehide");
  page.add("leaving", { updatedAt: 3 });
  await settle();
  assert.deepEqual([[...disk.sessions.keys()], local.has(KEY)], [[], false]);
  page.close();
  assert.deepEqual((await start()).ids(), []);
});

test("an answer and a delete the database could not take outlast reloads until it can", async () => {
  const { local, state, start } = browser();
  const [asked] = photo("what is this").messages;
  const question = { ...asked, message: { ...asked.message, id: "q" } };
  const answer = { message: { id: "a", content: [{ type: "text", text: "A cat" }] } };
  const page = await start();
  page.add("photo", { repo: { messages: [question] } });
  page.add("deleted");
  await settle();
  state.database = "full";
  page.add("photo", { repo: { messages: [question, answer] }, updatedAt: 2 });
  page.deleteSideChat("deleted");
  await settle();
  const [reloaded, beside] = [await start(), await start()];
  for (const window of [reloaded, beside]) {
    assert.deepEqual(window.ids(), ["photo"]);
    assert.deepEqual((await window.loadSideChat("photo"))?.repo, { messages: [question, answer] });
  }
  reloaded.add("next", { updatedAt: 3 });
  await settle();
  beside.fire("storage", { key: KEY });
  await settle();
  beside.add("other", { updatedAt: 4 });
  await settle();
  state.database = "missing";
  const without = await start();
  assert.deepEqual(without.ids(), ["other", "next"], "its photo cannot be read now");
  without.add("last", { updatedAt: 5 });
  state.database = "works";
  const next = await start();
  assert.deepEqual([next.ids(), local.has(KEY)], [["last", "other", "next", "photo"], false]);
  assert.deepEqual((await next.loadSideChat("photo"))?.repo, { messages: [question, answer] });
});

const text = (id: string, said: string) => ({ parentId: null, message: { id, createdAt: new Date(1), content: [{ type: "text", text: said }] } });
const picture = (id: string, fill = "x") => ({ parentId: null, message: { id, createdAt: new Date(1), content: [{ type: "image", image: fill.repeat(3_400_000) }] } });
const said = (repo: unknown) => (repo as { messages: { message: { id: string; content: { image?: string; text?: string }[] } }[] }).messages.map(({ message }) => [message.id, message.content[0].text ?? message.content[0].image?.[0]]);

test("a photo chat reopened with a full database keeps its new answers, and an edited message as edited", async () => {
  const { local, state, start } = browser();
  const page = await start();
  page.add("photo", { repo: { messages: [picture("q"), text("a", "A cat")] } });
  await settle();
  state.database = "full";
  let answers = 0;
  for (const bound of [true, false]) {
    const reopened = await start(new Map(bound ? [["unsloth_side_chat_tabs", '{"tab":"photo"}']] : []));
    if (!bound) reopened.adoptSideChats("single:a", "single:b");
    const saved = await reopened.loadSideChat("photo");
    const { messages } = sideChat.repoWithDates<{ messages: unknown[] }>(saved?.repo);
    const [question] = messages;
    answers += 1;
    reopened.add("photo", { chat: saved?.chat, repo: { messages: [question, text("a", "A dog"), text(`new${answers}`, "More")] }, updatedAt: answers + 1 });
    await settle();
    assert.ok(local.get(KEY)!.length < 10_000, "the photo is not copied");
    const next = await start();
    assert.deepEqual(said((await next.loadSideChat("photo"))?.repo), [["q", "x"], ["a", "A dog"], [`new${answers}`, "More"]]);
  }
  state.database = "works";
  const last = await start();
  const session = await last.loadSideChat("photo");
  assert.deepEqual([session?.chat, said(session?.repo)], ["single:b", [["q", "x"], ["a", "A dog"], ["new2", "More"]]]);
  state.database = "full";
  last.add("photo", { repo: { messages: [picture("q", "y")] }, updatedAt: 9 });
  await settle();
  assert.equal(local.get(KEY)?.includes('"message":"q"') ?? false, false, "a changed photo is not taken for the saved one");
});

test("side chats are shown only once the backup is merged in, and wait no longer than before for a stuck database", async (t) => {
  const { local, state, open, start } = browser();
  const page = await start();
  page.add("photo", { repo: { messages: [picture("q")] } });
  await settle();
  state.database = "full";
  page.add("photo", { repo: { messages: [picture("q"), text("a", "A cat")] }, updatedAt: 2 });
  await settle();
  page.close();
  const tabs = () => new Map([["unsloth_side_chat_tabs", '{"tab":"photo"}']]);
  const shown = (from: typeof page) => from.useSideChatHistory.getState().sessions.map(({ id, repo }) => [id, repo && said(repo)]);
  const whole = [["photo", [["q", "x"], ["a", "A cat"]]]];

  const early = open(tabs());
  const first: unknown[] = [];
  early.useSideChatHistory.subscribe(({ ready }) => ready && first.length === 0 && first.push(shown(early)));
  await settle();
  assert.deepEqual(first, [whole]);
  early.close();

  let release = () => {};
  state.reading = new Promise((resolve) => (release = resolve));
  t.mock.timers.enable({ apis: ["setInterval"] });
  const slow = open(tabs());
  await settle();
  t.mock.timers.tick(9_500);
  assert.equal(slow.useSideChatHistory.getState().ready, false);
  t.mock.timers.tick(500);
  assert.deepEqual([slow.useSideChatHistory.getState().ready, shown(slow)], [true, []], "not the older one, which a save would put over the backup");
  slow.add("other", { updatedAt: 3 });
  slow.fire("pagehide");
  assert.deepEqual(JSON.parse(local.get(KEY)!).state.sessions.map(({ id }: Row) => id).sort(), ["other", "photo"]);
  assert.deepEqual(JSON.parse(local.get(KEY)!).state.gone, []);
  release();
  await settle();
  assert.deepEqual(shown(slow), [["other", []], ...whole]);
  slow.close();
  const before = local.get(KEY)!;
  state.reading = new Promise((resolve) => (release = resolve));
  const deleting = open(tabs());
  await settle();
  t.mock.timers.tick(10_000);
  deleting.forgetSideChats("single:a");
  release();
  await settle();
  assert.deepEqual([shown(deleting), JSON.parse(local.get(KEY)!).state], [[], { sessions: [], gone: ["photo"] }]);
  deleting.close();
  local.set(KEY, before);
  state.database = "works";
  const next = await start(tabs());
  assert.deepEqual([shown(next)[1], local.has(KEY)], [whole[0], false]);
});

test("an older version still waiting its turn never replaces a newer one from another window", async () => {
  const { disk, start } = browser();
  const [one, two] = [await start(), await start()];
  one.add("shared", { repo: { messages: [text("q", "Hi")] } });
  await settle();
  one.add("shared", { repo: { messages: [text("q", "Hi"), text("old", "Old")] }, updatedAt: 2 });
  for (let index = 0; index < 5; index++) one.add(`busy${index}`, { updatedAt: 1, repo: photo("busy", 10) });
  two.add("shared", { repo: { messages: [text("q", "Hi"), text("new", "New")] }, updatedAt: 3 });
  await settle();
  const newer = [["q", "Hi"], ["new", "New"]];
  assert.equal((disk.sessions.get("shared") as unknown as Session).updatedAt, 3);
  for (const window of [one, two, await start()]) assert.deepEqual(said((await window.loadSideChat("shared"))?.repo), newer);
  one.add("shared", { repo: { messages: [text("q", "Hi"), text("last", "Last")] }, updatedAt: 4 });
  await settle();
  assert.deepEqual(said((await two.loadSideChat("shared"))?.repo), [["q", "Hi"], ["last", "Last"]]);
});

test("an answer recovered on a page load reaches a window that is already open", async () => {
  const { state, start } = browser();
  const [one, two] = [await start(), await start()];
  one.add("shared", { repo: { messages: [text("q", "Hi")] } });
  await settle();
  assert.deepEqual(said((await two.loadSideChat("shared"))?.repo), [["q", "Hi"]]);
  state.database = "full";
  one.add("shared", { repo: { messages: [text("q", "Hi"), text("a", "Answer")] }, updatedAt: 2 });
  await settle();
  one.fire("pagehide");
  state.database = "works";
  await start();
  await settle();
  assert.deepEqual(said((await two.loadSideChat("shared"))?.repo), [["q", "Hi"], ["a", "Answer"]]);
});

test("a side chat deleted while another window's change to it is read stays deleted, unless undone", async () => {
  const { state, start } = browser();
  const [one, two] = [await start(), await start()];
  for (const id of ["gone", "undone"]) one.add(id, { repo: { messages: [text("q", "Hi")] } });
  await settle();
  let release = () => {};
  state.reading = new Promise((resolve) => (release = resolve));
  for (const id of ["gone", "undone"]) two.add(id, { repo: { messages: [text("q", "Hi"), text("a", "Answer")] }, updatedAt: 2 });
  await settle();
  one.deleteSideChat("gone");
  one.deleteSideChat("undone")();
  release();
  await settle();
  for (const window of [one, two, await start()]) assert.deepEqual(window.ids(), ["undone"]);
  assert.deepEqual(said((await one.loadSideChat("undone"))?.repo), [["q", "Hi"], ["a", "Answer"]]);
});

test("Undo brings a side chat back at once, whenever it is clicked and even if the page closes", async () => {
  const { local, state, start } = browser();
  const page = await start();
  page.add("photo", { repo: photo("mine") });
  await settle();
  const kept = async () => (await (await start()).loadSideChat("photo"))?.repo;

  const slow = await start();
  let release = () => {};
  state.reading = new Promise((resolve) => (release = resolve));
  const undoSlow = slow.deleteSideChat("photo");
  await settle();
  undoSlow();
  assert.deepEqual(slow.ids(), ["photo"]);
  slow.fire("pagehide");
  assert.equal(local.has(KEY), false);
  release();
  await settle();
  assert.deepEqual(await kept(), photo("mine"));

  const busy = await start();
  for (const id of ["one", "two"]) busy.add(id, { chat: "single:b" });
  const undoBusy = busy.deleteSideChat("photo");
  await settle();
  assert.deepEqual((await start()).ids().sort(), ["one", "two"]);
  undoBusy();
  await settle();
  assert.deepEqual(await kept(), photo("mine"));
});
