// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: provide the profile-session dependency to the session test harness.

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as profileSessions from "../src/features/auth/profile-sessions.ts";
import type * as Session from "../src/features/auth/session.ts";

test("refresh preserves a backfilled session marker when access token is missing", (t) => {
  const previousWindow = globalThis.window;
  const previousStorage = globalThis.localStorage;
  const values = new Map([["unsloth_auth_refresh_token", "old-refresh"]]);
  const storage = {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => { values.set(key, value); },
    removeItem: (key: string) => { values.delete(key); },
  } as unknown as Storage;
  globalThis.localStorage = storage;
  globalThis.window = { localStorage: storage, addEventListener() {}, dispatchEvent() {} } as unknown as Window & typeof globalThis;
  t.after(() => { globalThis.window = previousWindow; globalThis.localStorage = previousStorage; });
  const session = loadWithStubs<typeof Session>(new URL("../src/features/auth/session.ts", import.meta.url), {
    "@/lib/api-base": {
      isTauri: false,
      getApiTarget: () => ({ kind: "local", port: 0 }),
    },
    "@/lib/account-transition": { installAccountTransitionListener: () => {} },
    "./login-client": { getLoginMode: () => "single" },
    "./profile-sessions": profileSessions,
    "./session-events": { AUTH_SESSION_STORED_EVENT: "stored" },
    "./session-boundary": { isAuthSessionBoundaryEvent: () => false },
  });
  const mark = session.ensureAuthSessionMark();
  assert.ok(mark);
  session.storeAuthTokens("new-access", "new-refresh", true);
  assert.equal(session.getAuthSessionMark(), mark);
  assert.equal(session.getRefreshToken(), "new-refresh");
});

for (const [desktop, loginMode, change, expected] of [
  [true, "single", true, "/chat"],
  [true, "single", false, "/chat"],
  [true, "multi", true, "/change-password"],
  [true, "multi", false, "/chat"],
  [false, "single", true, "/change-password"],
  [false, "multi", true, "/change-password"],
] as const) {
  test(`${desktop ? "desktop" : "browser"} ${loginMode} session with change=${change} routes to ${expected}`, (t) => {
    const previousWindow = globalThis.window;
    const previousStorage = globalThis.localStorage;
    const storage = {
      getItem: () => (change ? "1" : null),
    } as unknown as Storage;
    globalThis.localStorage = storage;
    globalThis.window = {
      localStorage: storage,
      addEventListener() {},
    } as unknown as Window & typeof globalThis;
    t.after(() => {
      globalThis.window = previousWindow;
      globalThis.localStorage = previousStorage;
    });
    let listening = 0;
    const session = loadWithStubs<typeof Session>(
      new URL("../src/features/auth/session.ts", import.meta.url),
      {
        "@/lib/api-base": {
          isTauri: desktop,
          getApiTarget: () => ({ kind: "local", port: 0 }),
        },
        "@/lib/account-transition": {
          installAccountTransitionListener: () => {
            listening++;
          },
        },
        "./login-client": { getLoginMode: () => loginMode },
        "./profile-sessions": profileSessions,
        "./session-events": {},
        "./session-boundary": { isAuthSessionBoundaryEvent: () => false },
      },
    );
    assert.equal(session.getPostAuthRoute(), expected);
    assert.equal(listening, 1);
  });
}

// A session still owing a password change is refused settings (403) though it holds tokens,
// so the read gate must follow the route, not token presence.
for (const [desktop, loginMode, token, change, expected] of [
  [false, "single", false, false, false],
  [false, "single", true, true, false],
  [false, "multi", true, true, false],
  [false, "single", true, false, true],
  [true, "multi", true, true, false],
  [true, "single", true, true, true],
  [true, "single", false, false, false],
] as const) {
  test(`${desktop ? "desktop" : "browser"} ${loginMode} session with token=${token} change=${change} is settled=${expected}`, (t) => {
    const previousWindow = globalThis.window;
    const previousStorage = globalThis.localStorage;
    const storage = {
      getItem: (key: string) => {
        if (key === "unsloth_auth_token") return token ? "a.b.c" : null;
        if (key === "unsloth_auth_must_change_password") return change ? "1" : null;
        return null;
      },
    } as unknown as Storage;
    globalThis.localStorage = storage;
    globalThis.window = {
      localStorage: storage,
      addEventListener() {},
    } as unknown as Window & typeof globalThis;
    t.after(() => {
      globalThis.window = previousWindow;
      globalThis.localStorage = previousStorage;
    });
    const session = loadWithStubs<typeof Session>(
      new URL("../src/features/auth/session.ts", import.meta.url),
      {
        "@/lib/api-base": {
          isTauri: desktop,
          getApiTarget: () => ({ kind: "local", port: 0 }),
        },
        "@/lib/account-transition": { installAccountTransitionListener: () => {} },
        "./login-client": { getLoginMode: () => loginMode },
        "./profile-sessions": profileSessions,
        "./session-events": {},
        "./session-boundary": { isAuthSessionBoundaryEvent: () => false },
      },
    );
    assert.equal(session.hasSettledAuthSession(), expected);
  });
}
