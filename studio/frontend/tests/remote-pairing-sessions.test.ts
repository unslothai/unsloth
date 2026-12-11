// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { beforeEach, test } from "node:test";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./helpers/vite-env-loader.mjs", import.meta.url);
registerBundlerResolver();

const { fireWindowEvent, store, storage } = installLocalStorageFake();
Object.assign(window, {
  dispatchEvent: () => true,
  navigator: {},
  setInterval: globalThis.setInterval.bind(globalThis),
  clearInterval: globalThis.clearInterval.bind(globalThis),
});
Object.assign(window.location, {
  href: "http://localhost/chat",
  pathname: "/chat",
  search: "",
});
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: { platform: "Win32", userAgent: "Windows" },
});

const {
  clearProfileSession,
  PROFILE_SESSION_STORAGE_PREFIX,
  readProfileSession,
  writeProfileSession,
} = await import("../src/features/auth/profile-sessions.ts");
const {
  CONNECTION_PROFILES_STORAGE_KEY,
  saveConnectionProfiles,
  selectConnectionProfile,
} = await import("../src/features/auth/connection-profiles.ts");
const {
  resetApiBase,
} = await import("../src/lib/api-base.ts");
const { setRemoteApiBase } = await import("../src/lib/api-target.ts");
const session = await import("../src/features/auth/session.ts");
const auth = await import("../src/features/auth/api.ts");
const {
  accountDatabaseName,
  BROWSER_ACCOUNT_KEY,
  browserAccountKey,
  browserAccountMarker,
  clearProfileAccountState,
  PROFILE_ACCOUNT_MARKER_PREFIX,
  sameBrowserAccount,
  switchBrowserAccountProfile,
  transitionBrowserAccount,
} = await import("../src/lib/account-transition.ts");
const { fetchDeviceType } = await import("../src/config/env.ts");
const {
  resetHfEndpoints,
  setHfEndpoints,
} = await import("../src/lib/hf-endpoint.ts");
const { fetchHub, resetHubRateLimits } = await import("../src/lib/hub-fetch.ts");

const EMPTY_SESSION = {
  accessToken: null,
  refreshToken: null,
  sessionMark: null,
  mustChangePassword: false,
};

beforeEach(() => {
  store.clear();
  resetApiBase();
  resetHfEndpoints();
  resetHubRateLimits();
});

test("profile sessions preserve legacy local keys and isolate remote reads and clears", () => {
  writeProfileSession(null, {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
    mustChangePassword: true,
  });
  writeProfileSession("office-hub", {
    accessToken: "remote-access",
    refreshToken: "remote-refresh",
    sessionMark: "remote-mark",
    mustChangePassword: false,
  });

  assert.deepEqual(readProfileSession(null), {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
    mustChangePassword: true,
  });
  assert.deepEqual(readProfileSession("office-hub"), {
    accessToken: "remote-access",
    refreshToken: "remote-refresh",
    sessionMark: "remote-mark",
    mustChangePassword: false,
  });
  assert.equal(storage.getItem(session.AUTH_TOKEN_KEY), "local-access");
  assert.equal(storage.getItem(session.AUTH_REFRESH_TOKEN_KEY), "local-refresh");
  assert.equal(storage.getItem(session.AUTH_SESSION_MARK_KEY), "local-mark");
  assert.equal(storage.getItem(session.AUTH_MUST_CHANGE_PASSWORD_KEY), "1");

  clearProfileSession("office-hub");
  assert.deepEqual(readProfileSession("office-hub"), EMPTY_SESSION);
  assert.equal(readProfileSession(null).accessToken, "local-access");
});

test("the session facade activates a saved remote only with its hydrated API target", () => {
  saveConnectionProfiles([
    { id: "office-hub", name: "Office", hubUrl: "https://studio.example.com" },
  ]);
  selectConnectionProfile("office-hub");
  writeProfileSession(null, {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
  });
  writeProfileSession(
    "office-hub",
    {
      accessToken: "remote-access",
      refreshToken: "remote-refresh",
      sessionMark: "remote-mark",
    },
    undefined,
    "https://studio.example.com",
  );

  assert.equal(session.getAuthToken(), "local-access");
  assert.equal(session.getRefreshToken(), "local-refresh");
  assert.equal(session.getAuthSessionMark(), "local-mark");

  setRemoteApiBase("office-hub", "https://studio.example.com");
  assert.equal(session.getAuthToken(), "remote-access");
  assert.equal(session.getRefreshToken(), "remote-refresh");
  assert.equal(session.getAuthSessionMark(), "remote-mark");
  const epoch = session.getAuthSessionEpoch();
  session.storeAuthTokens("rotated-access", "rotated-refresh", true);
  session.setMustChangePassword(true);

  assert.equal(session.getAuthSessionEpoch(), epoch);
  assert.equal(session.getAuthSessionMark(), "remote-mark");
  assert.equal(readProfileSession("office-hub").accessToken, "rotated-access");
  assert.equal(readProfileSession("office-hub").refreshToken, "rotated-refresh");
  assert.equal(readProfileSession("office-hub").mustChangePassword, true);
  assert.deepEqual(readProfileSession(null), {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
    mustChangePassword: false,
  });

  session.clearAuthTokens();
  assert.deepEqual(readProfileSession("office-hub"), EMPTY_SESSION);
  assert.equal(readProfileSession(null).accessToken, "local-access");
});

test("profile session persistence drops password fields", () => {
  const withPassword = {
    accessToken: "remote-access",
    refreshToken: "remote-refresh",
    sessionMark: "remote-mark",
    password: "never-persist-this",
  };
  writeProfileSession("office-hub", withPassword);
  for (const value of store.values()) {
    assert.equal(value.includes("never-persist-this"), false);
  }
  assert.equal("password" in readProfileSession("office-hub"), false);
});

test("a bound session is empty when the same profile moves to another hub URL", () => {
  writeProfileSession(
    "office-hub",
    {
      accessToken: "remote-access",
      refreshToken: "remote-refresh",
      sessionMark: "remote-mark",
    },
    undefined,
    "https://studio.example.com/",
  );

  // The trailing slash is normalized away at write time.
  assert.deepEqual(
    readProfileSession("office-hub", undefined, "https://studio.example.com"),
    {
      accessToken: "remote-access",
      refreshToken: "remote-refresh",
      sessionMark: "remote-mark",
      mustChangePassword: false,
    },
  );
  assert.deepEqual(
    readProfileSession("office-hub", undefined, "https://other.example.com"),
    EMPTY_SESSION,
  );

  // The facade reads through the same binding: the moved hub sees no tokens.
  setRemoteApiBase("office-hub", "https://other.example.com");
  assert.equal(session.getAuthToken(), null);
  assert.equal(session.getRefreshToken(), null);

  setRemoteApiBase("office-hub", "https://studio.example.com");
  assert.equal(session.getAuthToken(), "remote-access");
  assert.equal(session.getRefreshToken(), "remote-refresh");
  resetApiBase();
});

test("a legacy record with no stored origin is empty for a remote profile", () => {
  // Written before origin binding, so no origin was recorded.
  writeProfileSession("office-hub", {
    accessToken: "legacy-access",
    refreshToken: "legacy-refresh",
    sessionMark: "legacy-mark",
  });

  assert.deepEqual(
    readProfileSession("office-hub", undefined, "https://studio.example.com"),
    EMPTY_SESSION,
  );
  setRemoteApiBase("office-hub", "https://studio.example.com");
  assert.equal(session.getAuthToken(), null);
  assert.equal(session.getRefreshToken(), null);
  resetApiBase();

  // The unbound direct read still exposes the stored record; only bound
  // reads (every production call site) refuse to reuse it.
  assert.equal(readProfileSession("office-hub").accessToken, "legacy-access");
});

test("rebinding a profile stores the new origin and drops the old one", () => {
  writeProfileSession("office-hub", {
    accessToken: "legacy-access",
    refreshToken: "legacy-refresh",
    sessionMark: "legacy-mark",
  });
  writeProfileSession(
    "office-hub",
    {
      accessToken: "new-access",
      refreshToken: "new-refresh",
      sessionMark: "new-mark",
    },
    undefined,
    "https://new.example.com",
  );

  assert.equal(
    readProfileSession("office-hub", undefined, "https://new.example.com")
      .accessToken,
    "new-access",
  );
  assert.deepEqual(
    readProfileSession("office-hub", undefined, "https://studio.example.com"),
    EMPTY_SESSION,
  );
  // Local sessions are never origin-bound.
  writeProfileSession(null, {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
  });
  assert.equal(readProfileSession(null).accessToken, "local-access");
});

test("profile saves reject empty IDs without replacing valid records", () => {
  const profile = {
    id: "office-hub",
    name: "Office",
    hubUrl: "https://studio.example.com",
  };
  saveConnectionProfiles([profile]);
  const before = store.get(CONNECTION_PROFILES_STORAGE_KEY);
  for (const id of ["", "   "]) {
    assert.throws(
      () => saveConnectionProfiles([{ ...profile, id }]),
      /profile ID/i,
    );
    assert.equal(store.get(CONNECTION_PROFILES_STORAGE_KEY), before);
  }
});

test("profile saves reject duplicate IDs without replacing valid records", () => {
  const profile = {
    id: "office-hub",
    name: "Office",
    hubUrl: "https://studio.example.com",
  };
  saveConnectionProfiles([profile]);
  const before = store.get(CONNECTION_PROFILES_STORAGE_KEY);
  assert.throws(
    () => saveConnectionProfiles([
      profile,
      { ...profile, name: "Duplicate", hubUrl: "https://other.example.com" },
    ]),
    /duplicate.*profile ID/i,
  );
  assert.equal(store.get(CONNECTION_PROFILES_STORAGE_KEY), before);
});

function storageOf(data: Map<string, string>): Storage {
  return {
    get length() {
      return data.size;
    },
    key: (index) => [...data.keys()][index] ?? null,
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => {
      data.set(key, String(value));
    },
    removeItem: (key) => {
      data.delete(key);
    },
    clear: () => data.clear(),
  };
}

function browserWith(values: Record<string, string>) {
  const data = new Map(Object.entries(values));
  const sessionData = new Map<string, string>();
  const deleted: string[] = [];
  const replaced: string[] = [];
  const browser = {
    localStorage: storageOf(data),
    sessionStorage: storageOf(sessionData),
    indexedDB: {
      deleteDatabase(name: string) {
        deleted.push(name);
        const request = {} as IDBOpenDBRequest;
        queueMicrotask(() => request.onsuccess?.call(request, {} as Event));
        return request;
      },
    },
    location: {
      replace(route: string) {
        replaced.push(route);
      },
    },
  } as unknown as Window;
  return { browser, data, deleted, replaced };
}

const hubA = { profileId: "hub-a", accountId: "owner", username: "unsloth" };
const hubB = { profileId: "hub-b", accountId: "owner", username: "unsloth" };

test("profile switch retires scoped data and reloads while keeping the destination session", async () => {
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: browserAccountMarker(hubA),
    [CONNECTION_PROFILES_STORAGE_KEY]: JSON.stringify({
      version: 1,
      profiles: [
        { id: "hub-a", name: "A", hubUrl: "https://a.example.com" },
        { id: "hub-b", name: "B", hubUrl: "https://b.example.com" },
      ],
      selectedProfileId: "hub-a",
    }),
    "unsloth-private": "hub-a-private",
    "chat-draft:1": "hub-a-draft",
    unsloth_chat_preferences: "hub-a-preferences",
    [PROFILE_ACCOUNT_MARKER_PREFIX + JSON.stringify("hub-b")]:
      browserAccountMarker(hubB),
  });
  writeProfileSession(null, {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
  }, b.browser.localStorage);
  writeProfileSession("hub-a", {
    accessToken: "a-access",
    refreshToken: "a-refresh",
    sessionMark: "a-mark",
  }, b.browser.localStorage);
  writeProfileSession("hub-b", {
    accessToken: "b-access",
    refreshToken: "b-refresh",
    sessionMark: "b-mark",
  }, b.browser.localStorage);

  assert.equal(
    await switchBrowserAccountProfile(
      "hub-b",
      "unsloth",
      "/login",
      b.browser,
      async () => undefined,
    ),
    true,
  );

  assert.deepEqual(b.replaced, ["/login"]);
  assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), browserAccountMarker(hubB));
  assert.equal(b.data.has("unsloth-private"), false);
  assert.equal(b.data.has("chat-draft:1"), false);
  assert.equal(b.data.has("unsloth_chat_preferences"), false);
  assert.ok(b.data.has(CONNECTION_PROFILES_STORAGE_KEY));
  assert.ok(
    b.data.has(PROFILE_ACCOUNT_MARKER_PREFIX + JSON.stringify("hub-b")),
    "the destination profile's remembered marker was lost",
  );
  assert.deepEqual(readProfileSession("hub-b", b.browser.localStorage), {
    accessToken: "b-access",
    refreshToken: "b-refresh",
    sessionMark: "b-mark",
    mustChangePassword: false,
  });
  assert.deepEqual(readProfileSession("hub-a", b.browser.localStorage), {
    accessToken: "a-access",
    refreshToken: "a-refresh",
    sessionMark: "a-mark",
    mustChangePassword: false,
  });
});

test("switching back to this computer keeps the saved local session", async () => {
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: browserAccountMarker(hubA),
    "unsloth-private": "hub-a-private",
    "chat-draft:1": "hub-a-draft",
  });
  writeProfileSession(null, {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
  }, b.browser.localStorage);
  writeProfileSession("hub-a", {
    accessToken: "a-access",
    refreshToken: "a-refresh",
    sessionMark: "a-mark",
  }, b.browser.localStorage);

  assert.equal(
    await switchBrowserAccountProfile(
      null,
      "unsloth",
      "/login",
      b.browser,
      async () => undefined,
    ),
    true,
  );

  assert.deepEqual(b.replaced, ["/login"]);
  // The hub's scoped data is retired, but no sign-in follows a profile switch,
  // so the local session it switches to must still be there afterwards.
  assert.equal(b.data.has("unsloth-private"), false);
  assert.equal(b.data.has("chat-draft:1"), false);
  assert.deepEqual(readProfileSession(null, b.browser.localStorage), {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
    mustChangePassword: false,
  });
  assert.deepEqual(readProfileSession("hub-a", b.browser.localStorage), {
    accessToken: "a-access",
    refreshToken: "a-refresh",
    sessionMark: "a-mark",
    mustChangePassword: false,
  });
});

test("changing an account keeps saved connection profiles", async () => {
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: browserAccountMarker(hubA),
    [CONNECTION_PROFILES_STORAGE_KEY]: JSON.stringify({
      version: 1,
      profiles: [
        { id: "hub-a", name: "A", hubUrl: "https://a.example.com" },
      ],
      selectedProfileId: "hub-a",
    }),
  });
  await transitionBrowserAccount(hubB, "/chat", () => undefined, b.browser, async () => undefined);
  assert.ok(b.data.has(CONNECTION_PROFILES_STORAGE_KEY));
  assert.equal(
    JSON.parse(b.data.get(CONNECTION_PROFILES_STORAGE_KEY) ?? "{}").selectedProfileId,
    "hub-a",
  );
});

test("identical owner accounts on different hubs still trigger browser cleanup", async () => {
  const firstMarker = browserAccountMarker(hubA);
  const secondMarker = browserAccountMarker(hubB);
  assert.notEqual(firstMarker, secondMarker);
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: firstMarker,
    "unsloth-private": "hub-a-private",
    "chat-draft:1": "hub-a-draft",
    unrelated: "keep",
  });

  let commits = 0;
  assert.equal(
    await transitionBrowserAccount(
      hubB,
      "/chat",
      () => {
        commits++;
      },
      b.browser,
      async () => undefined,
    ),
    true,
  );
  assert.equal(commits, 1);
  assert.equal(b.data.has("unsloth-private"), false);
  assert.equal(b.data.has("chat-draft:1"), false);
  assert.equal(b.data.get("unrelated"), "keep");
  assert.deepEqual(b.deleted, ["unsloth-chat"]);
  assert.equal(b.data.get(BROWSER_ACCOUNT_KEY), secondMarker);
  assert.equal(sameBrowserAccount(firstMarker, b.browser.localStorage), false);
  assert.equal(sameBrowserAccount(secondMarker, b.browser.localStorage), true);
  assert.deepEqual(b.replaced, ["/chat"]);
});

test("profile cleanup retires only the target session and preserves other hubs and local", async () => {
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: browserAccountMarker(hubA),
  });
  const localSession = {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
    mustChangePassword: true,
  };
  writeProfileSession(null, localSession, b.browser.localStorage);
  writeProfileSession("hub-a", {
    accessToken: "hub-a-access",
    refreshToken: "hub-a-refresh",
    sessionMark: "hub-a-mark",
  }, b.browser.localStorage);
  writeProfileSession("hub-b", {
    accessToken: "stale-hub-b-access",
    refreshToken: "stale-hub-b-refresh",
    sessionMark: "stale-hub-b-mark",
  }, b.browser.localStorage);

  await transitionBrowserAccount(
    hubB,
    "/chat",
    () => undefined,
    b.browser,
    async () => undefined,
  );
  assert.deepEqual(readProfileSession(null, b.browser.localStorage), localSession);
  assert.deepEqual(readProfileSession("hub-a", b.browser.localStorage), {
    accessToken: "hub-a-access",
    refreshToken: "hub-a-refresh",
    sessionMark: "hub-a-mark",
    mustChangePassword: false,
  });
  assert.deepEqual(
    readProfileSession("hub-b", b.browser.localStorage),
    EMPTY_SESSION,
  );

  const local = browserWith({
    [BROWSER_ACCOUNT_KEY]: browserAccountMarker({
      accountId: "owner",
      username: "unsloth",
    }),
  });
  writeProfileSession(null, localSession, local.browser.localStorage);
  writeProfileSession("hub-b", {
    accessToken: "stale-hub-b-access",
    refreshToken: "stale-hub-b-refresh",
    sessionMark: "stale-hub-b-mark",
  }, local.browser.localStorage);
  await transitionBrowserAccount(
    hubB,
    "/chat",
    () => undefined,
    local.browser,
    async () => undefined,
  );
  assert.deepEqual(
    readProfileSession(null, local.browser.localStorage),
    localSession,
  );
  assert.deepEqual(
    readProfileSession("hub-b", local.browser.localStorage),
    EMPTY_SESSION,
  );
});

test("removing a profile retires only its account marker and preference snapshots", () => {
  const snapshot = (profileId: string) =>
    `unsloth.account-chat-preferences.v1:${JSON.stringify([
      "profile",
      profileId,
      "id",
      "owner",
    ])}`;
  storage.setItem(BROWSER_ACCOUNT_KEY, browserAccountMarker(hubA));
  storage.setItem(
    PROFILE_ACCOUNT_MARKER_PREFIX + JSON.stringify("hub-a"),
    browserAccountMarker(hubA),
  );
  storage.setItem(
    PROFILE_ACCOUNT_MARKER_PREFIX + JSON.stringify("hub-b"),
    browserAccountMarker(hubB),
  );
  storage.setItem(snapshot("hub-a"), "hub-a-preferences");
  storage.setItem(snapshot("hub-b"), "hub-b-preferences");
  writeProfileSession("hub-a", {
    accessToken: "a-access",
    refreshToken: "a-refresh",
    sessionMark: "a-mark",
  });

  // The helper retires bookkeeping only; the controller clears the session
  // itself via clearProfileSession before calling it.
  clearProfileAccountState("hub-a");

  assert.equal(
    storage.getItem(PROFILE_ACCOUNT_MARKER_PREFIX + JSON.stringify("hub-a")),
    null,
  );
  assert.equal(storage.getItem(snapshot("hub-a")), null);
  assert.equal(
    storage.getItem(PROFILE_ACCOUNT_MARKER_PREFIX + JSON.stringify("hub-b")),
    browserAccountMarker(hubB),
  );
  assert.equal(storage.getItem(snapshot("hub-b")), "hub-b-preferences");
  // The current browser-account marker is left for the local-fallback
  // switch that follows a selected-profile removal.
  assert.equal(storage.getItem(BROWSER_ACCOUNT_KEY), browserAccountMarker(hubA));
  assert.equal(readProfileSession("hub-a").accessToken, "a-access");

  clearProfileSession("hub-a");
  assert.deepEqual(readProfileSession("hub-a"), EMPTY_SESSION);
  assert.equal(readProfileSession("hub-b").accessToken, null);
});

test("account-keyed browser stores include the profile but keep local owner names", () => {
  const markerStorage = (account: Parameters<typeof browserAccountMarker>[0]) => ({
    getItem: () => browserAccountMarker(account),
  });
  const localOwner = { accountId: "owner", username: "unsloth" };
  assert.equal(accountDatabaseName("unsloth-data", markerStorage(localOwner)), "unsloth-data");
  assert.equal(browserAccountKey(markerStorage(localOwner)), "owner");

  const remoteA = accountDatabaseName("unsloth-data", markerStorage(hubA));
  const remoteB = accountDatabaseName("unsloth-data", markerStorage(hubB));
  assert.notEqual(remoteA, "unsloth-data");
  assert.notEqual(remoteA, remoteB);
  assert.notEqual(
    browserAccountKey(markerStorage(hubA)),
    browserAccountKey(markerStorage(hubB)),
  );
});

test("chat preference snapshots remain separate for identical names on different hubs", async () => {
  const b = browserWith({
    [BROWSER_ACCOUNT_KEY]: browserAccountMarker(hubA),
    unsloth_chat_preferences: "hub-a-preferences",
  });
  await transitionBrowserAccount(hubB, "/chat", () => undefined, b.browser, async () => undefined);
  assert.equal(b.data.has("unsloth_chat_preferences"), false);

  b.data.set("unsloth_chat_preferences", "hub-b-preferences");
  await transitionBrowserAccount(hubA, "/chat", () => undefined, b.browser, async () => undefined);
  assert.equal(b.data.get("unsloth_chat_preferences"), "hub-a-preferences");
  await transitionBrowserAccount(hubB, "/chat", () => undefined, b.browser, async () => undefined);
  assert.equal(b.data.get("unsloth_chat_preferences"), "hub-b-preferences");
});

test("the direct env health reader uses only the active profile access token", async (t) => {
  writeProfileSession(null, {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
  });
  writeProfileSession(
    "office-hub",
    {
      accessToken: "remote-access",
      refreshToken: "remote-refresh",
      sessionMark: "remote-mark",
    },
    undefined,
    "https://studio.example.com",
  );
  const calls: { url: string; authorization: string | null }[] = [];
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    calls.push({
      url: String(input),
      authorization: new Headers(init?.headers).get("Authorization"),
    });
    return Response.json({
      device_type: "linux",
      apple_silicon: false,
      file_manager: "files",
      chat_only: false,
      chat_only_reason: null,
      version: "2026.1.1",
    });
  }) as typeof fetch;

  await fetchDeviceType({ force: true });
  setRemoteApiBase("office-hub", "https://studio.example.com");
  await fetchDeviceType({ force: true });
  assert.deepEqual(calls, [
    { url: "/api/health", authorization: "Bearer local-access" },
    {
      url: "https://studio.example.com/api/health",
      authorization: "Bearer remote-access",
    },
  ]);
});

test("the direct hub request reader uses only the active profile access token", async (t) => {
  writeProfileSession(null, {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
  });
  writeProfileSession(
    "office-hub",
    {
      accessToken: "remote-access",
      refreshToken: "remote-refresh",
      sessionMark: "remote-mark",
    },
    undefined,
    "https://studio.example.com",
  );
  const relay = "https://studio.example.com/api/hub/proxy";
  setHfEndpoints(relay, undefined, "huggingface", { endpoint: true });
  const authorizations: (string | null)[] = [];
  const previousFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });
  globalThis.fetch = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    authorizations.push(new Headers(init?.headers).get("Authorization"));
    return new Response("[]", { status: 200 });
  }) as typeof fetch;

  setRemoteApiBase("office-hub", "https://studio.example.com");
  await fetchHub(`${relay}/api/models`);
  resetApiBase();
  await fetchHub(`${relay}/api/models`);
  assert.deepEqual(authorizations, ["Bearer remote-access", "Bearer local-access"]);
});

test("session-mark backfill writes only the active remote profile", () => {
  writeProfileSession(null, {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
  });
  writeProfileSession(
    "hub-a",
    {
      accessToken: "a-access",
      refreshToken: "a-refresh",
      sessionMark: null,
    },
    undefined,
    "https://a.example.com",
  );
  setRemoteApiBase("hub-a", "https://a.example.com");

  const mark = session.ensureAuthSessionMark();
  assert.ok(mark);
  assert.equal(readProfileSession("hub-a").sessionMark, mark);
  assert.equal(session.getAuthSessionMark(), mark);
  assert.equal(readProfileSession(null).sessionMark, "local-mark");
});

test("pinned chat sync reconciles a remote cross-tab session change", async (t) => {
  const keyA = PROFILE_SESSION_STORAGE_PREFIX + JSON.stringify("hub-a");
  const keyB = PROFILE_SESSION_STORAGE_PREFIX + JSON.stringify("hub-b");
  writeProfileSession("hub-a", {
    accessToken: "a-access",
    refreshToken: "a-refresh",
    sessionMark: "a-mark",
  });
  writeProfileSession("hub-b", {
    accessToken: "b-access",
    refreshToken: "b-refresh",
    sessionMark: "b-mark",
  });
  setRemoteApiBase("hub-a", "https://a.example.com");

  const effects: Array<() => void | (() => void)> = [];
  let discards = 0;
  let resets = 0;
  const pinned = loadWithStubs<typeof import("../src/features/chat/hooks/use-pinned-chats-sync.ts")>(
    new URL("../src/features/chat/hooks/use-pinned-chats-sync.ts", import.meta.url),
    {
      react: {
        useEffect: (callback: () => void | (() => void)) => {
          effects.push(callback);
        },
      },
      "@/features/auth": session,
      "@/lib/desktop-update-activity": {
        isBackendDownForDesktopUpdate: () => false,
      },
      "../stores/pinned-chats-store": {
        PIN_JOURNAL_PREFIX: "unsloth.chat-pins.journal.",
        discardUnboundPinEdits: () => {
          discards++;
        },
      },
      "../sync-pinned-chats": {
        refreshPinnedChats: async () => undefined,
        resetPinnedChats: () => {
          resets++;
        },
      },
    },
  );
  pinned.usePinnedChatsSync();
  assert.equal(effects.length, 1);
  const cleanup = effects[0]!();
  t.after(() => {
    if (typeof cleanup === "function") cleanup();
  });

  const before = store.get(keyA) ?? null;
  writeProfileSession("hub-a", {
    accessToken: "a-rotated-access",
    refreshToken: "a-rotated-refresh",
    sessionMark: "a-mark",
  });
  fireWindowEvent("storage", {
    key: keyA,
    oldValue: before,
    newValue: store.get(keyA),
  });
  fireWindowEvent("storage", { key: keyB, oldValue: null, newValue: null });
  assert.equal(discards, 0);

  const rotated = store.get(keyA) ?? null;
  writeProfileSession("hub-a", {
    accessToken: "a-next-access",
    refreshToken: "a-next-refresh",
    sessionMark: "a-next-mark",
  });
  fireWindowEvent("storage", {
    key: keyA,
    oldValue: rotated,
    newValue: store.get(keyA),
  });
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(discards, 1);
  assert.equal(resets, 1);
});

test("session storage events follow the active profile and ignore refresh rotation", () => {
  const keyA = PROFILE_SESSION_STORAGE_PREFIX + JSON.stringify("hub-a");
  const keyB = PROFILE_SESSION_STORAGE_PREFIX + JSON.stringify("hub-b");
  writeProfileSession(null, {
    accessToken: "local-access",
    refreshToken: "local-refresh",
    sessionMark: "local-mark",
  });
  writeProfileSession("hub-a", {
    accessToken: "a-access",
    refreshToken: "a-refresh",
    sessionMark: "a-mark",
  });
  writeProfileSession("hub-b", {
    accessToken: "b-access",
    refreshToken: "b-refresh",
    sessionMark: "b-mark",
  });
  setRemoteApiBase("hub-a", "https://a.example.com");
  const oldA = store.get(keyA) ?? null;
  writeProfileSession("hub-a", {
    accessToken: "a-rotated-access",
    refreshToken: "a-rotated-refresh",
    sessionMark: "a-mark",
  });
  const rotatedA = store.get(keyA) ?? null;
  assert.equal(
    session.isAuthSessionBoundaryEvent({
      key: keyA,
      oldValue: oldA,
      newValue: rotatedA,
    }),
    false,
  );

  writeProfileSession("hub-a", {
    accessToken: "a-next-access",
    refreshToken: "a-next-refresh",
    sessionMark: "a-next-mark",
  });
  const nextA = store.get(keyA) ?? null;
  assert.equal(
    session.isAuthSessionBoundaryEvent({
      key: keyA,
      oldValue: rotatedA,
      newValue: nextA,
    }),
    true,
  );
  assert.equal(
    session.isAuthSessionBoundaryEvent({
      key: keyA,
      oldValue: nextA,
      newValue: null,
    }),
    true,
  );
  assert.equal(
    session.isAuthSessionBoundaryEvent({
      key: keyB,
      oldValue: store.get(keyB) ?? null,
      newValue: null,
    }),
    false,
  );
  assert.equal(
    session.isAuthSessionBoundaryEvent({
      key: session.AUTH_SESSION_MARK_KEY,
      oldValue: "local-mark",
      newValue: "other-local-mark",
    }),
    false,
  );

  resetApiBase();
  assert.equal(
    session.isAuthSessionBoundaryEvent({
      key: session.AUTH_SESSION_MARK_KEY,
      oldValue: "local-mark",
      newValue: "next-local-mark",
    }),
    true,
  );
  assert.equal(
    session.isAuthSessionBoundaryEvent({
      key: session.AUTH_TOKEN_KEY,
      oldValue: "local-access",
      newValue: null,
    }),
    true,
  );
  assert.equal(
    session.isAuthSessionBoundaryEvent({
      key: session.AUTH_TOKEN_KEY,
      oldValue: "local-access",
      newValue: "rotated-local-access",
    }),
    false,
  );
  assert.equal(
    session.isAuthSessionBoundaryEvent({
      key: keyA,
      oldValue: nextA,
      newValue: null,
    }),
    false,
  );
});

test("identical refresh tokens neither join nor write across profile generations", async (t) => {
  writeProfileSession(
    "hub-a",
    {
      accessToken: "a-access",
      refreshToken: "shared-opaque-refresh",
      sessionMark: "a-mark",
    },
    undefined,
    "https://a.example.com",
  );
  writeProfileSession(
    "hub-b",
    {
      accessToken: "b-access",
      refreshToken: "shared-opaque-refresh",
      sessionMark: "b-mark",
    },
    undefined,
    "https://b.example.com",
  );
  setRemoteApiBase("hub-a", "https://a.example.com");

  let answerA: ((response: Response) => void) | undefined;
  let requestStarted!: () => void;
  const started = new Promise<void>((resolve) => {
    requestStarted = resolve;
  });
  const requests: string[] = [];
  const previousFetch = globalThis.fetch;

  t.after(async () => {
    globalThis.fetch = previousFetch;
    answerA?.(Response.json({
      access_token: "cleanup-a",
      refresh_token: "cleanup-refresh",
      must_change_password: false,
    }));
    await Promise.allSettled([pendingA, pendingB]);
  });
  globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    assert.equal(init?.method, "POST");
    assert.deepEqual(JSON.parse(String(init?.body)), {
      refresh_token: "shared-opaque-refresh",
    });
    requests.push(url);
    if (url === "https://a.example.com/api/auth/refresh") {
      requestStarted();
      return new Promise<Response>((resolve) => {
        answerA = resolve;
      });
    }
    assert.equal(url, "https://b.example.com/api/auth/refresh");
    return Response.json({
      access_token: "b-rotated-access",
      refresh_token: "b-rotated-refresh",
      must_change_password: false,
    });
  }) as typeof fetch;

  let settledA = false;
  const pendingA = auth.refreshSessionOutcome();
  void pendingA.then(() => {
    settledA = true;
  });
  await started;
  setRemoteApiBase("hub-b", "https://b.example.com");
  const pendingB = auth.refreshSessionOutcome();
  await new Promise<void>((resolve) => setImmediate(resolve));

  if (requests.length === 1) {
    // The broken token-only key joins B to A. Settle both before reporting the regression.
    answerA?.(Response.json({
      access_token: "late-a-access",
      refresh_token: "late-a-refresh",
      must_change_password: false,
    }));
    await Promise.allSettled([pendingA, pendingB]);
  }
  assert.deepEqual(requests, [
    "https://a.example.com/api/auth/refresh",
    "https://b.example.com/api/auth/refresh",
  ]);
  assert.equal(await pendingB, "ok");
  assert.equal(settledA, false, "the in-flight A refresh POST was cancelled blindly");

  answerA?.(Response.json({
    access_token: "late-a-access",
    refresh_token: "late-a-refresh",
    must_change_password: false,
  }));
  assert.equal(await pendingA, "unavailable");
  assert.deepEqual(readProfileSession("hub-a"), {
    accessToken: "a-access",
    refreshToken: "shared-opaque-refresh",
    sessionMark: "a-mark",
    mustChangePassword: false,
  });
  assert.deepEqual(readProfileSession("hub-b"), {
    accessToken: "b-rotated-access",
    refreshToken: "b-rotated-refresh",
    sessionMark: "b-mark",
    mustChangePassword: false,
  });
});
