// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import {
  ACCOUNT_CHROME_KEYS,
  ACCOUNT_DATABASES,
  ACCOUNT_KEYED_PREFIXES,
  BROWSER_ACCOUNT_FENCE_KEY,
  BROWSER_ACCOUNT_KEY,
  accountDatabaseName,
  browserAccountKey,
  accountTransitionPending,
  browserAccountMarker,
  installAccountTransitionListener,
  normalizeAccountUsername,
  resetFullAccessForMultiUser,
  transitionBrowserAccount,
} from "../src/lib/account-transition.ts";
import { RUNTIME_REPAIR_KEY } from "../src/hooks/runtime-repair-history.ts";
import { SEEN_KEY_PREFIX, UNSEEN_KEY_PREFIX } from "../src/features/scheduled-tasks/results.ts";

function browserWith(
  values: Record<string, string> = {},
  databaseResult = "success",
  sessionValues: Record<string, string> = {},
) {
  const data = new Map(Object.entries(values));
  const sessionData = new Map(Object.entries(sessionValues));
  const removed: string[] = [];
  const deleted: string[] = [];
  const replaced: string[] = [];
  let reloads = 0;
  const listeners: ((event: Partial<StorageEvent>) => void)[] = [];
  const storage = {
    get length() {
      return data.size;
    },
    key: (index: number) => [...data.keys()][index] ?? null,
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => {
      data.set(key, value);
    },
    removeItem: (key: string) => {
      removed.push(key);
      data.delete(key);
    },
  } as Storage;
  const sessionStorage = {
    get length() {
      return sessionData.size;
    },
    key: (index: number) => [...sessionData.keys()][index] ?? null,
    getItem: (key: string) => sessionData.get(key) ?? null,
    setItem: (key: string, value: string) => {
      sessionData.set(key, value);
    },
    removeItem: (key: string) => {
      sessionData.delete(key);
    },
  } as Storage;
  const browser = {
    localStorage: storage,
    sessionStorage,
    indexedDB: {
      deleteDatabase: (name: string) => {
        deleted.push(name);
        const request = {} as IDBOpenDBRequest;
        queueMicrotask(() => {
          const callback =
            databaseResult === "blocked"
              ? request.onblocked
              : databaseResult === "error"
                ? request.onerror
                : request.onsuccess;
          callback?.call(request, {} as IDBVersionChangeEvent);
        });
        return request;
      },
    },
    location: {
      replace: (route: string) => {
        replaced.push(route);
      },
      reload: () => {
        reloads++;
      },
    },
    addEventListener: (
      _type: string,
      listener: (event: Partial<StorageEvent>) => void,
    ) => {
      listeners.push(listener);
    },
  } as unknown as Window;
  return {
    browser,
    data,
    sessionData,
    removed,
    deleted,
    replaced,
    listeners,
    reloads: () => reloads,
  };
}

for (const marker of [undefined, "unsloth"]) {
  test(`single-user login never purges, marker ${marker ?? "absent"}`, async () => {
    const b = browserWith({
      unsloth_chat_permission_mode: "full",
      "chat-draft:1": "keep",
      ...(marker ? { [BROWSER_ACCOUNT_KEY]: marker } : {}),
    });
    let committed = 0;
    assert.equal(
      await transitionBrowserAccount(
        " UNSLOTH ",
        "/chat",
        () => {
          committed++;
        },
        b.browser,
      ),
      false,
    );
    assert.equal(committed, 1);
    assert.deepEqual(b.removed, []);
    assert.deepEqual(b.deleted, []);
    assert.deepEqual(b.replaced, []);
    assert.equal(b.data.get("unsloth_chat_permission_mode"), "full");
  });
}

test("switch removes every content prefix and preserves only listed chrome and unrelated keys", async () => {
  const chrome = Object.fromEntries(
    [...ACCOUNT_CHROME_KEYS].map((key) => [key, "chrome"]),
  );
  const content = [
    "unsloth_auth_token",
    "unsloth_hf_token",
    "unsloth_new_feature",
    "unsloth_chat_permission_mode",
    "unsloth-profile",
    "chat-draft:1",
    "chat-draft-pastes:2",
  ];
  const b = browserWith({
    ...chrome,
    ...Object.fromEntries(content.map((key) => [key, "private"])),
    unrelated: "keep",
    "unsloth_web_update_dismissed:pip:1": "keep",
    [`${SEEN_KEY_PREFIX}unsloth`]: "keep",
    [`${UNSEEN_KEY_PREFIX}unsloth`]: "keep",
    [BROWSER_ACCOUNT_KEY]: "unsloth",
  });
  const changed = await transitionBrowserAccount(
    "Alice",
    "/change-password",
    () => {
      assert.deepEqual(b.deleted, [...ACCOUNT_DATABASES]);
      assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), "unsloth");
      b.data.set("unsloth_auth_token", "alice-token");
    },
    b.browser,
  );
  assert.equal(changed, true);
  assert.deepEqual(b.removed.sort(), [...content, BROWSER_ACCOUNT_FENCE_KEY].sort());
  for (const key of ACCOUNT_CHROME_KEYS)
    assert.equal(b.data.get(key), "chrome");
  // A Windows spell check language outlives the account, so its saved system languages do too.
  assert.ok(ACCOUNT_CHROME_KEYS.has("unsloth_system_languages"));
  assert.equal(b.data.get("unrelated"), "keep");
  assert.equal(b.data.get("unsloth_web_update_dismissed:pip:1"), "keep");
  for (const prefix of [SEEN_KEY_PREFIX, UNSEEN_KEY_PREFIX]) {
    assert.equal(b.data.get(`${prefix}unsloth`), "keep");
    assert.ok(ACCOUNT_KEYED_PREFIXES.some((kept) => prefix.startsWith(kept)));
  }
  assert.equal(b.data.get("unsloth_auth_token"), "alice-token");
  assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), "alice");
  assert.deepEqual(b.replaced, ["/change-password"]);
});

test("only a switch clears the desktop browser's site data, before the new session", async () => {
  const events: string[] = [];
  const clear = async () => {
    events.push("clear");
  };
  const b = browserWith({ [BROWSER_ACCOUNT_KEY]: "alice" });
  await transitionBrowserAccount("alice", "/chat", () => events.push("same"), b.browser, clear);
  await transitionBrowserAccount("bob", "/chat", () => events.push("bob"), b.browser, clear);
  assert.deepEqual(events, ["same", "clear", "bob"]);
  const failing = browserWith({ [BROWSER_ACCOUNT_KEY]: "bob", "unsloth-draft": "kept" });
  await assert.rejects(
    transitionBrowserAccount("carol", "/chat", () => events.push("carol"), failing.browser, () =>
      Promise.reject(new Error("clear failed")),
    ),
  );
  assert.equal(events.includes("carol"), false);
  assert.equal(failing.browser.localStorage.getItem("unsloth-draft"), "kept");
});

test("a switch keeps the machine's llama.cpp runtime repair record", async () => {
  const b = browserWith({ [RUNTIME_REPAIR_KEY]: "repaired", unsloth_auth_token: "owner" });
  assert.equal(await transitionBrowserAccount("alice", "/chat", () => {}, b.browser), true);
  assert.equal(b.data.get(RUNTIME_REPAIR_KEY), "repaired");
  assert.equal(b.data.has("unsloth_auth_token"), false);
});

test("a first managed login clears legacy owner data even without a marker", async () => {
  const b = browserWith({ "unsloth-old-content": "owner" });
  assert.equal(
    await transitionBrowserAccount("alice", "/chat", () => {}, b.browser),
    true,
  );
  assert.deepEqual(b.removed, ["unsloth-old-content", BROWSER_ACCOUNT_FENCE_KEY]);
});

test("same managed account keeps content and avoids IndexedDB work", async () => {
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: "alice",
    "chat-draft:1": "alice",
  });
  await transitionBrowserAccount("ALICE", "/chat", () => {}, b.browser);
  assert.deepEqual(b.removed, []);
  assert.deepEqual(b.deleted, []);
  assert.deepEqual(b.replaced, []);
});

test("a username created again as a different account inherits nothing", async () => {
  const b = browserWith({});
  await transitionBrowserAccount(
    { username: "alice", accountId: "a1" },
    "/chat",
    () => {},
    b.browser,
  );
  b.data.set("chat-draft:1", "first alice");
  b.data.set("unsloth_hf_token", "first alice");
  b.data.set("unsloth_sidebar_collapse", '{"state":{"collapsedKeys":["project:private"]}}');
  const deletedOnFirstLogin = b.deleted.length;
  const changed = await transitionBrowserAccount(
    { username: "alice", accountId: "a2" },
    "/chat",
    () => {},
    b.browser,
  );
  assert.equal(changed, true);
  assert.equal(b.data.has("chat-draft:1"), false);
  assert.equal(b.data.has("unsloth_hf_token"), false);
  assert.equal(b.data.has("unsloth_sidebar_collapse"), false);
  assert.deepEqual(b.deleted.slice(deletedOnFirstLogin), [
    ...ACCOUNT_DATABASES,
  ]);
  assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), "account:a2:alice");
});

test("one account keeps its data across a rename", async () => {
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: browserAccountMarker({
      username: "alice",
      accountId: "a1",
    }),
    "chat-draft:1": "alice",
  });
  assert.equal(
    await transitionBrowserAccount(
      { username: "Alice2", accountId: "a1" },
      "/chat",
      () => {},
      b.browser,
    ),
    false,
  );
  assert.deepEqual(b.removed, []);
  assert.deepEqual(b.deleted, []);
  assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), "account:a1:alice2");
});

test("a marker written before account ids upgrades in place", async () => {
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: "alice",
    "chat-draft:1": "alice",
  });
  assert.equal(
    await transitionBrowserAccount(
      { username: "alice", accountId: "a1" },
      "/chat",
      () => {},
      b.browser,
    ),
    false,
  );
  assert.deepEqual(b.removed, []);
  assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), "account:a1:alice");
});

test("a server that sends no account id keeps the session on the username", async () => {
  for (const account of [
    "alice",
    { username: "alice", accountId: null },
  ] as const) {
    const b = browserWith({
      [BROWSER_ACCOUNT_KEY]: "account:a1:alice",
      "chat-draft:1": "alice",
    });
    assert.equal(
      await transitionBrowserAccount(account, "/chat", () => {}, b.browser),
      false,
    );
    assert.deepEqual(b.removed, []);
    assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), "alice");
  }
});

for (const marker of [undefined, "unsloth"]) {
  test(`an owner-only install never purges when ids arrive, marker ${marker ?? "absent"}`, async () => {
    const b = browserWith({
      "chat-draft:1": "keep",
      ...(marker ? { [BROWSER_ACCOUNT_KEY]: marker } : {}),
    });
    assert.equal(
      await transitionBrowserAccount(
        { username: "unsloth", accountId: "owner" },
        "/chat",
        () => {},
        b.browser,
      ),
      false,
    );
    assert.deepEqual(b.removed, []);
    assert.deepEqual(b.deleted, []);
    assert.deepEqual(b.replaced, []);
    assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), "account:owner:unsloth");
  });
}

test("a marker no build wrote can only compare as a different account", async () => {
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: "account:",
    "unsloth-private": "x",
  });
  assert.equal(
    await transitionBrowserAccount(
      { username: "alice", accountId: "a1" },
      "/chat",
      () => {},
      b.browser,
    ),
    true,
  );
  assert.equal(b.data.has("unsloth-private"), false);
});

test("returning to the owner clears the previous managed account", async () => {
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: "alice",
    "unsloth-private": "alice",
  });
  assert.equal(
    await transitionBrowserAccount("unsloth", "/chat", () => {}, b.browser),
    true,
  );
  assert.equal(b.data.has("unsloth-private"), false);
});

for (const failure of ["blocked", "error"]) {
  test(`IndexedDB ${failure} prevents new session publication and navigation`, async () => {
    const b = browserWith({ [BROWSER_ACCOUNT_KEY]: "unsloth" }, failure);
    let committed = false;
    await assert.rejects(
      transitionBrowserAccount(
        "alice",
        "/chat",
        () => {
          committed = true;
        },
        b.browser,
      ),
    );
    assert.equal(committed, false);
    assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), "unsloth");
    assert.deepEqual(b.replaced, []);
  });
}

test("cross-tab switches reload once, ignoring initial owner markers, removals and unrelated storage", () => {
  const b = browserWith();
  installAccountTransitionListener(b.browser);
  installAccountTransitionListener(b.browser);
  assert.equal(b.listeners.length, 1);
  const send = b.listeners[0];
  send({ key: BROWSER_ACCOUNT_KEY, oldValue: null, newValue: "unsloth" });
  send({ key: "unrelated", oldValue: "a", newValue: "b" });
  send({ key: BROWSER_ACCOUNT_KEY, oldValue: "alice", newValue: null });
  send({ key: BROWSER_ACCOUNT_KEY, oldValue: "alice", newValue: "ALICE" });
  send({
    key: BROWSER_ACCOUNT_KEY,
    oldValue: "unsloth",
    newValue: "alice",
    storageArea: {} as Storage,
  });
  assert.equal(b.reloads(), 0);
  send({
    key: BROWSER_ACCOUNT_KEY,
    oldValue: "unsloth",
    newValue: "alice",
    storageArea: b.browser.localStorage,
  });
  send({ key: BROWSER_ACCOUNT_KEY, oldValue: "alice", newValue: "bob" });
  assert.equal(b.reloads(), 1);
});

test("a switch fences peers before the new tokens and lifts the fence after the marker", async () => {
  const b = browserWith({ [BROWSER_ACCOUNT_KEY]: "unsloth", unsloth_auth_token: "alice-token" });
  let fenceAtCommit: string | null = null;
  await transitionBrowserAccount(
    { username: "bob", accountId: "b1" },
    "/chat",
    () => {
      fenceAtCommit = b.data.get(BROWSER_ACCOUNT_FENCE_KEY) ?? null;
      b.data.set("unsloth_auth_token", "bob-token");
    },
    b.browser,
  );
  assert.equal(fenceAtCommit, "account:b1:bob");
  assert.equal(b.data.has(BROWSER_ACCOUNT_FENCE_KEY), false);
  assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), "account:b1:bob");
});

test("a peer holds requests from the fence until the marker reloads it", () => {
  const b = browserWith({ [BROWSER_ACCOUNT_KEY]: "unsloth" });
  installAccountTransitionListener(b.browser);
  const send = b.listeners[0];
  assert.equal(accountTransitionPending(), false);
  send({ key: BROWSER_ACCOUNT_FENCE_KEY, oldValue: null, newValue: "unsloth" });
  assert.equal(accountTransitionPending(), false);
  send({ key: BROWSER_ACCOUNT_FENCE_KEY, oldValue: null, newValue: "account:b1:bob" });
  assert.equal(accountTransitionPending(), true);
  assert.equal(b.reloads(), 0);
  send({ key: BROWSER_ACCOUNT_KEY, oldValue: "unsloth", newValue: "account:b1:bob" });
  assert.equal(b.reloads(), 1);
  send({ key: BROWSER_ACCOUNT_FENCE_KEY, oldValue: "account:b1:bob", newValue: null });
  assert.equal(b.reloads(), 1);
});

test("cross-tab reloads follow the account id, not the name", () => {
  const upgrade = browserWith();
  installAccountTransitionListener(upgrade.browser);
  upgrade.listeners[0]({
    key: BROWSER_ACCOUNT_KEY,
    oldValue: "alice",
    newValue: "account:a1:alice",
    storageArea: upgrade.browser.localStorage,
  });
  assert.equal(upgrade.reloads(), 0);
  const recreated = browserWith();
  installAccountTransitionListener(recreated.browser);
  recreated.listeners[0]({
    key: BROWSER_ACCOUNT_KEY,
    oldValue: "account:a1:alice",
    newValue: "account:a2:alice",
    storageArea: recreated.browser.localStorage,
  });
  assert.equal(recreated.reloads(), 1);
});

test("a marker carries the account id and the normalized name", () => {
  assert.equal(browserAccountMarker(" ALICE "), "alice");
  assert.equal(
    browserAccountMarker({ username: " ALICE ", accountId: "a1" }),
    "account:a1:alice",
  );
  assert.throws(() =>
    browserAccountMarker({ username: "  ", accountId: "a1" }),
  );
});

test("multi-user policy resets full while preserving other permission modes", () => {
  const b = browserWith({ unsloth_chat_permission_mode: "full" });
  resetFullAccessForMultiUser(b.browser.localStorage);
  assert.equal(b.data.get("unsloth_chat_permission_mode"), "auto");
  for (const mode of ["ask", "auto", "off"]) {
    b.data.set("unsloth_chat_permission_mode", mode);
    resetFullAccessForMultiUser(b.browser.localStorage);
    assert.equal(b.data.get("unsloth_chat_permission_mode"), mode);
  }
});

test("username normalization matches the ASCII names the backend can store", () => {
  for (const [input, expected] of [
    [" UNSLOTH ", "unsloth"],
    ["Alice_01", "alice_01"],
    ["BOB-2", "bob-2"],
    [" Straße ", "straße"],
  ])
    assert.equal(normalizeAccountUsername(input), expected);
});

test("a legacy marker still compares on the name when neither side has an id", async () => {
  const same = browserWith({
    [BROWSER_ACCOUNT_KEY]: "alice",
    "unsloth-private": "alice",
  });
  assert.equal(
    await transitionBrowserAccount(" ALICE ", "/chat", () => {}, same.browser),
    false,
  );
  assert.equal(same.data.get("unsloth-private"), "alice");
  const other = browserWith({
    [BROWSER_ACCOUNT_KEY]: "alice",
    "unsloth-private": "alice",
  });
  assert.equal(
    await transitionBrowserAccount("bob", "/chat", () => {}, other.browser),
    true,
  );
  assert.equal(other.data.has("unsloth-private"), false);
});

test("switching accounts clears the legacy browser-only chat store", async () => {
  const b = browserWith({ [BROWSER_ACCOUNT_KEY]: "unsloth" });
  await transitionBrowserAccount("alice", "/chat", () => {}, b.browser);
  assert.ok(b.deleted.includes("unsloth-chat"));
});

test("the owner's own first login keeps the legacy chat store to import", async () => {
  const b = browserWith({});
  await transitionBrowserAccount("unsloth", "/chat", () => {}, b.browser);
  assert.deepEqual(b.deleted, []);
});

test("switching accounts clears session content and keeps neutral session flags", async () => {
  const b = browserWith({ [BROWSER_ACCOUNT_KEY]: "alice" }, "success", {
    "chat:training-compare-handoff:v1": JSON.stringify({
      intent: "compare",
      baseModel: "alice-private/base",
      requestedAt: Date.now(),
    }),
    "unsloth.reload-snapshot.v1": "<div>alice</div>",
    "data-recipes:open-learning-recipes": "1",
    // USER_STOPPED_KEY is neutral: clearing it would restart a server the user stopped.
    unsloth_server_user_stopped: "1",
  });
  assert.equal(
    await transitionBrowserAccount("bob", "/chat", () => {}, b.browser),
    true,
  );
  assert.equal(b.sessionData.has("chat:training-compare-handoff:v1"), false);
  assert.equal(b.sessionData.has("unsloth.reload-snapshot.v1"), false);
  assert.equal(b.sessionData.has("data-recipes:open-learning-recipes"), false);
  assert.equal(b.sessionData.get("unsloth_server_user_stopped"), "1");
});

test("the same account keeps a pending compare handoff", async () => {
  const b = browserWith({ [BROWSER_ACCOUNT_KEY]: "alice" }, "success", {
    "chat:training-compare-handoff:v1": "pending",
  });
  assert.equal(
    await transitionBrowserAccount("ALICE", "/chat", () => {}, b.browser),
    false,
  );
  assert.equal(
    b.sessionData.get("chat:training-compare-handoff:v1"),
    "pending",
  );
});

test("unreadable session storage never fails a sign-in", async () => {
  const b = browserWith({ [BROWSER_ACCOUNT_KEY]: "alice" });
  Object.defineProperty(b.browser, "sessionStorage", {
    get() {
      throw new Error("blocked");
    },
  });
  assert.equal(
    await transitionBrowserAccount("bob", "/chat", () => {}, b.browser),
    true,
  );
});

test("saved recipes live in a per-account store and are never purged", () => {
  assert.equal(
    ACCOUNT_DATABASES.includes("unsloth-data-recipes" as never),
    false,
  );
  const stored = (marker: string | null) => ({ getItem: () => marker });
  assert.equal(
    accountDatabaseName("unsloth-data-recipes", stored(null)),
    "unsloth-data-recipes",
  );
  assert.equal(
    accountDatabaseName("unsloth-data-recipes", stored("unsloth")),
    "unsloth-data-recipes",
  );
  assert.equal(
    accountDatabaseName(
      "unsloth-data-recipes",
      stored("account:owner:unsloth"),
    ),
    "unsloth-data-recipes",
  );
  assert.equal(
    accountDatabaseName("unsloth-data-recipes", stored("account:a1:alice")),
    "unsloth-data-recipes:a1",
  );
  assert.equal(
    accountDatabaseName("unsloth-data-recipes", stored("alice")),
    "unsloth-data-recipes:alice",
  );
});

test("an account's key is its id where the marker has one, so a reused username starts afresh", () => {
  const stored = (marker: string | null) => ({ getItem: () => marker });
  assert.equal(browserAccountKey(stored(null)), "owner");
  assert.equal(browserAccountKey(stored("unsloth")), "owner");
  assert.equal(browserAccountKey(stored("account:owner:unsloth")), "owner");
  assert.equal(browserAccountKey(stored("account:a1:alice")), "a1");
  assert.equal(browserAccountKey(stored("account:a2:alice")), "a2");
  assert.equal(browserAccountKey(stored("alice")), "alice");
});

test("transcript recovery survives reauthentication but is cleared on account changes", async () => {
  const { readTranscriptDraft, transcriptDraftKey, writeTranscriptDraft } =
    await import("../src/features/audio/transcript-draft.ts");
  const b = browserWith({ [BROWSER_ACCOUNT_KEY]: "account:alice-id:alice" });
  const originals = ["window", "sessionStorage"].map((name) => [
    name, Object.getOwnPropertyDescriptor(globalThis, name),
  ] as const);
  Object.defineProperty(globalThis, "window", { configurable: true, value: b.browser });
  Object.defineProperty(globalThis, "sessionStorage", {
    configurable: true, value: b.browser.sessionStorage,
  });
  try {
    const key = transcriptDraftKey();
    const draft = { text: "keep this transcript", title: "speech.wav", model: "tiny" };
    assert.equal(writeTranscriptDraft(key, draft), true);
    b.data.delete("unsloth_auth_token");
    await transitionBrowserAccount(
      { username: "alice", accountId: "alice-id" }, "/chat", () => {}, b.browser,
    );
    assert.deepEqual(readTranscriptDraft(transcriptDraftKey()), draft);
    await transitionBrowserAccount(
      { username: "bob", accountId: "bob-id" }, "/chat", () => {}, b.browser,
    );
    assert.notEqual(transcriptDraftKey(), key);
    assert.equal(readTranscriptDraft(key), null);
    assert.equal(readTranscriptDraft(transcriptDraftKey()), null);
  } finally {
    for (const [name, descriptor] of originals) {
      if (descriptor) Object.defineProperty(globalThis, name, descriptor);
      else Reflect.deleteProperty(globalThis, name);
    }
  }
});

test("chat preferences survive account switches without being shared", async () => {
  const alice = { username: "alice", accountId: "alice-id" };
  const bob = { username: "bob", accountId: "bob-id" };
  const b = browserWith({ [BROWSER_ACCOUNT_KEY]: browserAccountMarker(alice) });
  const originalWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
  Object.defineProperty(globalThis, "window", { configurable: true, value: b.browser });
  const load = async (name: string) => {
    const { useChatPreferencesStore } = await import(
      `../src/features/chat/stores/chat-preferences-store.ts?account-test=${name}`
    );
    return useChatPreferencesStore;
  };
  const choices = (store: Awaited<ReturnType<typeof load>>) => {
    const state = store.getState();
    return [state.sendShortcut, state.autoScrollWhileGenerating, state.thinkingVisibility];
  };
  try {
    const a = await load("alice");
    a.getState().setSendShortcut("mod-enter");
    a.getState().setAutoScrollWhileGenerating(false);
    a.getState().setThinkingVisibility("collapsed");
    assert.deepEqual(choices(await load("alice-reload")), ["mod-enter", false, "collapsed"]);
    await transitionBrowserAccount(bob, "/chat", () => {}, b.browser);
    const other = await load("bob");
    assert.deepEqual(choices(other), ["enter", true, "auto"]);
    other.getState().setThinkingVisibility("expanded");
    await transitionBrowserAccount(alice, "/chat", () => {}, b.browser);
    assert.deepEqual(choices(await load("alice-return")), ["mod-enter", false, "collapsed"]);
    await transitionBrowserAccount(bob, "/chat", () => {}, b.browser);
    assert.deepEqual(choices(await load("bob-return")), ["enter", true, "expanded"]);
    // Reset preferences removes the active entry; the old snapshot must not resurrect it.
    b.data.delete("unsloth_chat_preferences");
    await transitionBrowserAccount(alice, "/chat", () => {}, b.browser);
    await transitionBrowserAccount(bob, "/chat", () => {}, b.browser);
    assert.deepEqual(choices(await load("bob-reset")), ["enter", true, "auto"]);
  } finally {
    if (originalWindow) Object.defineProperty(globalThis, "window", originalWindow);
    else Reflect.deleteProperty(globalThis, "window");
  }
});

test("an account's global system prompt is not kept in the browser after switching away", async () => {
  const { GLOBAL_SYSTEM_PROMPT_KEY } = await import(
    "../src/features/chat/stores/global-system-prompt-store.ts"
  );
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: browserAccountMarker({ username: "alice", accountId: "alice-id" }),
    [GLOBAL_SYSTEM_PROMPT_KEY]: JSON.stringify({ state: { systemPrompt: "SECRET" }, version: 0 }),
  });
  await transitionBrowserAccount({ username: "bob", accountId: "bob-id" }, "/chat", () => {}, b.browser);
  assert.ok([...b.data.values()].every((value) => !value.includes("SECRET")));
});

test("Reset preferences clears the global system prompt", async () => {
  const { GLOBAL_SYSTEM_PROMPT_KEY } = await import(
    "../src/features/chat/stores/global-system-prompt-store.ts"
  );
  const source = readFileSync(new URL("../src/features/settings/tabs/general-tab.tsx", import.meta.url), "utf8");
  const start = source.indexOf("const PREFS_KEYS");
  assert.ok(source.slice(start, source.indexOf("];", start)).includes(`"${GLOBAL_SYSTEM_PROMPT_KEY}"`));
});

test("chat preference snapshots follow account IDs, including rename and recreation", async () => {
  const saved = JSON.stringify({ state: { sendShortcut: "mod-enter" }, version: 1 });
  const alice = { username: "alice", accountId: "alice-id" };
  const bob = { username: "bob", accountId: "bob-id" };
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: browserAccountMarker(alice),
    unsloth_chat_preferences: saved,
  });
  await transitionBrowserAccount(bob, "/chat", () => {}, b.browser);
  await transitionBrowserAccount({ username: "renamed", accountId: "alice-id" }, "/chat", () => {}, b.browser);
  assert.equal(b.data.get("unsloth_chat_preferences"), saved);
  await transitionBrowserAccount(bob, "/chat", () => {}, b.browser);
  await transitionBrowserAccount({ username: "alice", accountId: "new-alice-id" }, "/chat", () => {}, b.browser);
  assert.equal(b.data.has("unsloth_chat_preferences"), false);
});

test("owner preferences survive the legacy marker upgrade", async () => {
  const saved = JSON.stringify({ state: { thinkingVisibility: "collapsed" }, version: 1 });
  const b = browserWith({ unsloth_chat_preferences: saved });
  await transitionBrowserAccount("alice", "/chat", () => {}, b.browser);
  await transitionBrowserAccount({ username: "unsloth", accountId: "owner" }, "/chat", () => {}, b.browser);
  assert.equal(b.data.get("unsloth_chat_preferences"), saved);
});

test("failed account cleanup leaves chat preferences available for a retry", async () => {
  const saved = JSON.stringify({ state: { sendShortcut: "mod-enter" }, version: 1 });
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: "account:alice-id:alice",
    unsloth_chat_preferences: saved,
  }, "blocked");
  await assert.rejects(transitionBrowserAccount(
    { username: "bob", accountId: "bob-id" }, "/chat", () => {}, b.browser,
  ));
  assert.equal(b.data.get("unsloth_chat_preferences"), saved);
});

test("a failed session publication keeps each account's chat preferences its own", async () => {
  const alicePrefs = JSON.stringify({ state: { sendShortcut: "mod-enter" }, version: 1 });
  const bobPrefs = JSON.stringify({ state: { sendShortcut: "mod-enter-multiline" }, version: 1 });
  const alice = { username: "alice", accountId: "alice-id" };
  const bob = { username: "bob", accountId: "bob-id" };
  const b = browserWith({ [BROWSER_ACCOUNT_KEY]: browserAccountMarker(alice) });
  await transitionBrowserAccount(bob, "/chat", () => {}, b.browser);
  b.data.set("unsloth_chat_preferences", bobPrefs);
  await transitionBrowserAccount(alice, "/chat", () => {}, b.browser);
  b.data.set("unsloth_chat_preferences", alicePrefs);
  await assert.rejects(transitionBrowserAccount(bob, "/chat", () => {
    throw new Error("token storage failed");
  }, b.browser));
  assert.equal(b.data.get("unsloth_chat_preferences"), alicePrefs);
  await transitionBrowserAccount(bob, "/chat", () => {}, b.browser);
  assert.equal(b.data.get("unsloth_chat_preferences"), bobPrefs);
  await transitionBrowserAccount(alice, "/chat", () => {}, b.browser);
  assert.equal(b.data.get("unsloth_chat_preferences"), alicePrefs);
});

test("a full storage never blocks an account switch or leaks preferences", async () => {
  const alicePrefs = JSON.stringify({ state: { sendShortcut: "mod-enter" }, version: 1 });
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: "account:alice-id:alice",
    unsloth_chat_preferences: alicePrefs,
  });
  const setItem = b.browser.localStorage.setItem;
  b.browser.localStorage.setItem = (key: string, value: string) => {
    if (key.startsWith("unsloth.account-chat-preferences.v1:"))
      throw new DOMException("full", "QuotaExceededError");
    setItem(key, value);
  };
  assert.equal(
    await transitionBrowserAccount({ username: "bob", accountId: "bob-id" }, "/chat", () => {}, b.browser),
    true,
  );
  assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), "account:bob-id:bob");
  assert.equal(b.data.has("unsloth_chat_preferences"), false);
});
