// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { stripTypeScriptTypes } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

type Search = { q?: string; thread?: string; compare?: string; new?: string; project?: string; live?: true };

const page = readSrc("features/chat/chat-page.tsx");
const between = (from: string, to: string, source = page) => {
  const start = source.indexOf(from);
  const end = source.indexOf(to, start);
  assert.ok(start >= 0 && end > start, from);
  return source.slice(start, end);
};
const shown = stripTypeScriptTypes(
  [
    between("const newChatIdentityBlankedRef", "const modelOperationInProgress"),
    between("const newChatsShown", "const hydratePersistedSettings"),
    `useEffect(() => {\n    ${between("const onFreshSingleChat", "const browserOpen = useBrowserStore")}`,
    `useEffect(() => {\n    ${between("if (!active || !search.live", "const showSidebarForTour")}`,
  ].join("\n"),
);
const root = readSrc("app/routes/__root.tsx");
const leaveChat = `${stripTypeScriptTypes(
  `function leave() {${between("if (isChatRoute) return;\n    const chatRuntime", "}, [isChatRoute]);", root)}}`,
)}\nleave();`;

function openChat(first: Search, temporary: string[], startsTemporary = false, onScreen = true, link: object | null = null) {
  let active = onScreen;
  const state = { incognito: startsTemporary, activeThreadId: null as string | null, runningByThreadId: {} };
  let search = first;
  let view: { of: string; mode: string; threadId?: string; newThreadNonce?: string } | null = null;
  const previews: (string | undefined)[] = [];
  let sharedLink = link;
  const slots: { current: unknown }[] = [];
  const deps: unknown[][] = [];
  const setIncognito = (on: boolean) => {
    state.incognito = on;
  };
  const render = () => {
    for (let pass = 0; pass < 9; pass++) {
      const before = JSON.stringify([state, search]);
      let ref = 0;
      let effect = 0;
      const due: (() => void)[] = [];
      const of = JSON.stringify(search);
      const address = search.new;
      if (view?.of !== of) {
        view = { of, mode: search.compare ? "compare" : "single", threadId: search.thread, newThreadNonce: search.new };
      }
      const scope = {
        useRef: (value: unknown) => (slots[ref++] ??= { current: value }),
        useLayoutEffect: (run: () => void, next: unknown[]) => scope.useEffect(run, next),
        useChatRuntimeStore: { getState: () => state },
        newChatsStartTemporary: () => startsTemporary,
        isPendingNewThread: () => false,
        useEffect: (run: () => void, next: unknown[]) => {
          const at = effect++;
          if (deps[at] && next.every((dep, i) => Object.is(dep, deps[at][i]))) return;
          deps[at] = next;
          due.push(run);
        },
        navigate: (to: { search: Search }) => {
          search = to.search;
        },
        active,
        search,
        view,
        isMobile: false,
        runConfigInbox: { getSnapshot: () => sharedLink },
        createThreadNonce: () => "nonce",
        crypto: {},
        useBrowserStore: { getState: () => ({ openInternal: () => previews.push(address) }) },
        incognito: state.incognito,
        activeThreadId: state.activeThreadId,
        setIncognito,
        isThreadIncognito: (id: string) => temporary.includes(id),
      };
      new Function(...Object.keys(scope), shown)(...Object.values(scope));
      for (const run of due) run();
      if (JSON.stringify([state, search]) === before) return;
    }
    assert.fail("the page did not settle");
  };
  const show = (threadId: string | null, to: Search = search) => {
    search = to;
    render();
    state.activeThreadId = null;
    render();
    state.activeThreadId = threadId;
    render();
  };
  render();
  return {
    show,
    open(id: string) {
      state.activeThreadId = id;
      search = { thread: id };
      render();
    },
    compare() {
      search = { compare: "pair" };
      state.activeThreadId = null;
      render();
    },
    leave() {
      const store = {
        getState: () => ({
          ...state,
          setActiveProjectId() {},
          setActiveThreadId: (id: string | null) => {
            state.activeThreadId = id;
          },
          setIncognito,
        }),
      };
      new Function("isChatRoute", "useChatRuntimeStore", "newChatsStartTemporary", leaveChat)(false, store, () => false);
      render();
    },
    newChat(nonce: string) {
      state.activeThreadId = null;
      setIncognito(false);
      show(null, { new: nonce });
    },
    set: setIncognito,
    goTo(to: boolean) {
      active = to;
      render();
    },
    render,
    read: () => state.incognito,
    address: () => search,
    previews,
    shareLink(link: object | null) {
      sharedLink = link;
      render();
    },
  };
}

const chats: [string, Search][] = [["a new chat", { new: "n" }], ["the first page", {}]];
for (const [name, address] of chats) {
  test(`a temporary chat on ${name} is temporary again after every way back`, () => {
    const chat = openChat(address, ["t"]);
    chat.set(true);
    chat.show("t");
    const ways: [string, () => void][] = [
      ["another page", () => chat.leave()],
      ["an older chat", () => chat.open("older")],
      ["Compare", () => chat.compare()],
      ["another page again", () => chat.leave()],
    ];
    for (const [way, go] of ways) {
      go();
      assert.equal(chat.read(), false, `${way} starts new chats as ordinary ones`);
      chat.show("t", { ...address });
      assert.equal(chat.read(), true, `Back from ${way}`);
    }
  });

  test(`an ordinary chat on ${name} stays ordinary`, () => {
    const chat = openChat(address, ["t"]);
    chat.show("plain");
    for (const go of [() => chat.leave(), () => chat.open("older"), () => chat.compare()]) {
      go();
      chat.show("plain", { ...address });
      assert.equal(chat.read(), false);
    }
  });
}

test("Back from a saved chat keeps the unsent chat temporary while the saved id is still active", () => {
  const chat = openChat({ new: "a" }, []);
  chat.set(true);
  chat.render();
  chat.open("saved");
  assert.equal(chat.read(), false);
  chat.show(null, { new: "a" });
  assert.equal(chat.read(), true);
});

test("a new chat opened from a temporary one is ordinary, also while the last id is still set", () => {
  const chat = openChat({ new: "n" }, ["t"]);
  chat.set(true);
  chat.show("t");
  chat.newChat("n2");
  assert.equal(chat.read(), false);
  chat.show("t", { new: "n" });
  assert.equal(chat.read(), true);
  chat.leave();
  chat.newChat("n3");
  assert.equal(chat.read(), false);
});

test("a question from a link stays in a temporary chat, and Back finds the chat it was opened from", () => {
  for (const temporary of [true, false]) {
    const chat = openChat({ new: "n" }, []);
    chat.set(temporary);
    chat.render();
    chat.show(null, { q: "question" });
    assert.equal(chat.read(), temporary);
    chat.show(null, { new: "query-1" });
    assert.equal(chat.read(), temporary);
    chat.show(null, { new: "n" });
    assert.equal(chat.read(), temporary);
  }
});

test("a chat Studio opens as temporary gets an address to come back to, and a saved chat keeps its own", () => {
  assert.ok(openChat({}, [], true).address().new);
  assert.equal(openChat({}, []).address().new, undefined);
  assert.deepEqual(openChat({ new: "n" }, [], true).address(), { new: "n" });
  assert.deepEqual(openChat({ thread: "older" }, [], true).address(), { thread: "older" });
});

const provider = readSrc("features/chat/runtime-provider.tsx");
const fn = (name: string) => `${between(`function ${name}(`, "\n}\n", provider)}\n}\n`;
const switching = stripTypeScriptTypes(
  ["getAttachmentDraft", "createStudioDbAdapter", "ThreadAutoSwitch", "ThreadNewChatSwitch"].map(fn).join("\n"),
);

function chatThreads() {
  const sent = new Set(["older"]);
  const ended = new Set<string>();
  let main = "unsent-1";
  let made = 1;
  let slow = false;
  let arrive = () => {};
  const store = {
    params: {},
    activeThreadId: null,
    contextUsage: null,
    draftMemoryOff: [],
    draftEpoch: 0,
    giveUpDraft: () => void (store.draftEpoch += 1),
    setActiveThreadId() {},
    resetDraftChatSettings() {},
    adoptDefaultThreadRun() {},
  };
  const threads = {
    getState: () => ({ mainThreadId: main, isLoading: false }),
    switchToThread: async (id: string) => {
      if (slow) await new Promise<void>((resolve) => (arrive = resolve));
      main = id;
    },
    switchToNewThread: async () => {
      if (sent.has(main)) main = `unsent-${++made}`;
      slow = false;
      arrive();
    },
    __internal_getAssistantRuntime: () => ({
      threads: {
        getItemById: (id: string) => ({ getState: () => ({ remoteId: sent.has(id) ? id : undefined }) }),
      },
    }),
  };
  const threadListItem = () => ({ getState: () => ({ remoteId: sent.has(main) ? main : undefined }) });
  const aui = { threads: () => threads, threadListItem, composer: () => ({ clearAttachments: async () => {} }) };
  let deps: unknown[][] = [];
  let effect = 0;
  let stops = 0;
  const scope = {
    useAui: () => aui,
    useAuiState: (select: (state: object) => unknown) => select({ threads: threads.getState() }),
    useChatActive: () => true,
    useChatRuntimeStore: Object.assign((select: (state: object) => unknown) => select({ ...store, runningByThreadId: {} }), {
      getState: () => store,
    }),
    useEffect: (run: () => void, next: unknown[]) => {
      const at = effect++;
      if (deps[at] && next.every((dep, i) => Object.is(dep, deps[at][i]))) return;
      deps[at] = next;
      run();
    },
    requestTemporaryPromptQueueStop: () => void (stops += 1),
    endTemporaryChat(id: string) {
      if (sent.has(id)) ended.add(id);
    },
    isChatThreadDeleted: () => false,
    takeCarriedDraft: () => false,
    isCarriedDraftChat: () => false,
    awaitsTemporaryCharacterChat: () => false,
    takeServerForNewChat: () => null,
    isQueryDraftId: () => false,
    composerDraftKey: String,
    NEW_CHAT_DRAFT_ID: "new",
    keepDraftFiles: async () => {},
    openTemporaryCharacterChat: async () => {},
    refreshContextUsage: async () => {},
    readThreadCreationClaim: () => undefined,
    trackStoredChatThreadRecord() {},
    MAX_PENDING_SAVED_THREAD_SWITCHES: 16,
  };
  const { ThreadAutoSwitch, ThreadNewChatSwitch, createStudioDbAdapter } = new Function(
    ...Object.keys(scope),
    `${switching}\nreturn { ThreadAutoSwitch, ThreadNewChatSwitch, createStudioDbAdapter };`,
  )(...Object.values(scope));
  const newThreadSwitchStateRef = {
    current: {
      activeNonce: null, hasSwitched: false, attempt: 0, draftAttempt: 0, plainDraft: null,
      pendingSavedThreadIds: [], nonceThread: null, landedAttempt: 0,
    },
  };
  const adapter = createStudioDbAdapter("base", undefined, null, false, newThreadSwitchStateRef);
  let last = "";
  const go = async (search: Search) => {
    if (last !== (search.thread ? "saved" : "new")) deps = [];
    last = search.thread ? "saved" : "new";
    for (let pass = 0; pass < 4; pass++) {
      effect = 0;
      if (search.thread) ThreadAutoSwitch({ threadId: search.thread, paused: false, newThreadSwitchStateRef });
      else ThreadNewChatSwitch({ nonce: search.new, projectId: null, paused: false, newThreadSwitchStateRef });
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    return main;
  };
  return {
    go,
    ended,
    stops: () => stops,
    slowly: () => void (slow = true),
    late: (id: string) => adapter.initialize(id),
    async send() {
      await adapter.initialize(main);
      sent.add(main);
      return main;
    },
  };
}

test("Back finds a temporary chat again when its address came after its thread", async () => {
  for (const addresses of [["n1"], ["n1", "n2"]]) {
    const chats = chatThreads();
    for (const nonce of addresses) await chats.go({ new: nonce });
    const chat = await chats.send();
    const address = { new: addresses.at(-1) };
    const before = chats.stops();
    for (let visit = 0; visit < 2; visit++) {
      assert.equal(await chats.go({ thread: "older" }), "older");
      assert.equal(await chats.go(address), chat);
    }
    assert.equal(chats.stops(), before, "what waits in the queue is still sent");
    assert.equal(chats.ended.has(chat), false);
    assert.notEqual(await chats.go({ new: "n9" }), chat, "a new chat is another one");
    assert.equal(chats.ended.has(chat), true);
    assert.equal(chats.stops(), before + 1);
  }
});

test("a first message that arrives late does not take the address of the chat opened since", async () => {
  for (const addresses of [["b"], ["b", "c"]]) {
    for (const lateFirst of [false, true]) {
      const chats = chatThreads();
      await chats.go({ new: "a" });
      const left = await chats.send();
      await chats.go({ thread: "older" });
      for (const nonce of addresses) await chats.go({ new: nonce });
      if (lateFirst) await chats.late(left);
      const open = await chats.send();
      assert.notEqual(open, left);
      if (!lateFirst) await chats.late(left);
      await chats.go({ thread: "older" });
      assert.equal(await chats.go({ new: addresses.at(-1) }), open);
    }
  }
});

test("a saved chat that arrives after New chat was pressed does not take its place", async () => {
  const chats = chatThreads();
  await chats.go({ new: "a" });
  await chats.send();
  chats.slowly();
  await chats.go({ thread: "older" });
  const open = await chats.go({ new: "b" });
  assert.notEqual(open, "older");
  await chats.send();
  await chats.go({ thread: "older" });
  assert.equal(await chats.go({ new: "b" }), open);
});

test("a page that loads after Chat was left does not go back to it", () => {
  const chat = openChat({}, [], true, false);
  assert.deepEqual(chat.address(), {});
  chat.goTo(true);
  assert.ok(chat.address().new);
});

test("an address that opens the editor preview opens it once, in the chat it finds", () => {
  for (const temporary of [true, false]) {
    const chat = openChat({ live: true }, [], temporary);
    assert.deepEqual([chat.address(), chat.previews], [{ live: true }, [undefined]]);
  }
});

test("a chat gets no address while a shared link opens, nor later, when something may be typed in it", () => {
  const followed = openChat({}, [], true, true, { id: "shared" });
  assert.deepEqual(followed.address(), {});
  followed.show(null, { new: "shared" });
  followed.shareLink(null);
  assert.deepEqual(followed.address(), { new: "shared" });
  for (const thread of [null, "t"]) {
    const dismissed = openChat({}, ["t"], true, true, { id: "shared" });
    dismissed.show(thread);
    dismissed.shareLink(null);
    dismissed.goTo(false);
    dismissed.goTo(true);
    assert.deepEqual(dismissed.address(), {});
  }
});
