// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: cover password-change redirects and profile/realm-safe authenticated retries.

import assert from "node:assert/strict";
import { register } from "node:module";
import { beforeEach, test, type TestContext } from "node:test";
import { runInNewContext } from "node:vm";

import { installLocalStorageFake, registerBundlerResolver } from "./helpers/kit.ts";
import {
  loadWithStubs,
  stubJsxRuntime,
  type StubElement,
} from "./helpers/module-stubs.ts";

register("./helpers/vite-env-loader.mjs", import.meta.url);
registerBundlerResolver();

const { store } = installLocalStorageFake();
Object.assign(window, {
  dispatchEvent: () => true,
  navigator: {},
});
Object.assign(window.location, {
  href: "http://localhost/chat",
  pathname: "/chat",
  search: "",
});

const {
  readProfileSession,
  writeProfileSession,
} = await import("../src/features/auth/profile-sessions.ts");
const {
  resetApiBase,
} = await import("../src/lib/api-base.ts");
const { setRemoteApiBase } = await import("../src/lib/api-target.ts");
const { loginWithPassword } = await import(
  "../src/features/auth/login-client.ts"
);
const auth = await import("../src/features/auth/api.ts");

const ROOT_ID = "a".repeat(64);
const TOKENS = {
  access_token: "new-access",
  refresh_token: "new-refresh",
  must_change_password: false,
  account_id: "account-1",
};

type FetchHandler = (
  input: RequestInfo | URL,
  init?: RequestInit,
) => Promise<Response>;

function mockFetch(t: TestContext, handler: FetchHandler): void {
  const previousFetch = globalThis.fetch;
  globalThis.fetch = handler as typeof fetch;
  t.after(() => {
    globalThis.fetch = previousFetch;
  });
}

function elements(node: unknown): StubElement[] {
  if (Array.isArray(node)) return node.flatMap(elements);
  if (!node || typeof node !== "object" || !("props" in node)) return [];
  const element = node as StubElement;
  return [element, ...elements(element.props.children)];
}

function hookHarness() {
  const state: unknown[] = [];
  let cursor = 0;
  const slot = (initial: unknown): number => {
    const index = cursor++;
    if (!(index in state)) state[index] = initial;
    return index;
  };
  return {
    begin() {
      cursor = 0;
    },
    useState(initial: unknown) {
      const index = slot(
        typeof initial === "function" ? initial() : initial,
      );
      return [
        state[index],
        (value: unknown) => {
          state[index] =
            typeof value === "function" ? value(state[index]) : value;
        },
      ];
    },
    useRef(initial: unknown) {
      const index = slot({ current: initial });
      return state[index] as { current: unknown };
    },
  };
}

function changeInput(
  tree: unknown,
  id: string,
  value: string,
): void {
  const change = elements(tree).find((element) => element.props.id === id)
    ?.props.onChange as ((event: unknown) => void) | undefined;
  assert.ok(change, `missing input ${id}`);
  change({ target: { value } });
}

async function submitForm(tree: unknown): Promise<void> {
  const submit = elements(tree).find((element) => element.type === "form")
    ?.props.onSubmit as
    | ((event: unknown) => Promise<void>)
    | undefined;
  assert.ok(submit, "missing password-change form");
  await submit({ preventDefault() {} });
}

beforeEach(() => {
  store.clear();
  resetApiBase();
});

test("hub verification accepts only a healthy Studio health identity", async (t) => {
  const requests: Array<{ url: string; init?: RequestInit }> = [];
  mockFetch(t, async (input, init) => {
    requests.push({ url: String(input), init });
    return Response.json({
      status: "healthy",
      service: "Unsloth UI Backend",
      studio_root_id: ROOT_ID,
    });
  });

  const { verifyStudioHub } = await import(
    "../src/features/auth/remote-hub.ts"
  );
  assert.deepEqual(
    await verifyStudioHub(" HTTPS://Studio.Example.com/// "),
    { service: "Unsloth UI Backend", studioRootId: ROOT_ID },
  );
  assert.equal(requests.length, 1);
  assert.equal(requests[0]?.url, "https://studio.example.com/api/health");
  assert.equal(new Headers(requests[0]?.init?.headers).has("Authorization"), false);
});

test("hub verification rejects a healthy response from the wrong service", async (t) => {
  mockFetch(t, async () =>
    Response.json({
      status: "healthy",
      service: "Another HTTP Service",
      studio_root_id: ROOT_ID,
    }),
  );

  const { verifyStudioHub } = await import(
    "../src/features/auth/remote-hub.ts"
  );
  await assert.rejects(
    verifyStudioHub("https://studio.example.com"),
    /not.*Studio/i,
  );
});

test("hub verification refuses a health identity without a studio root id", async (t) => {
  mockFetch(t, async () =>
    Response.json({
      status: "healthy",
      service: "Unsloth UI Backend",
    }),
  );

  const { verifyStudioHub } = await import(
    "../src/features/auth/remote-hub.ts"
  );
  // The refusal is coded, so callers can fence the stored session (identity
  // refusal) instead of treating it as a transport failure (which keeps it).
  await assert.rejects(verifyStudioHub("https://studio.example.com"), (cause: unknown) => {
    assert.equal((cause as { code?: unknown }).code, "hub-identity-missing");
    return true;
  });
});

test("hub verification refuses an empty studio root id", async (t) => {
  // A launcher-less backend reports "": there is no install identity to pin
  // this profile's credentials to, so it is not a pairable hub.
  mockFetch(t, async () =>
    Response.json({
      status: "healthy",
      service: "Unsloth UI Backend",
      studio_root_id: "",
    }),
  );

  const { verifyStudioHub } = await import(
    "../src/features/auth/remote-hub.ts"
  );
  await assert.rejects(verifyStudioHub("https://studio.example.com"), (cause: unknown) => {
    assert.equal((cause as { code?: unknown }).code, "hub-identity-missing");
    return true;
  });
});

test("hub verification asks for manual redirects and refuses a redirect answer", async (t) => {
  const requests: Array<{ url: string; init?: RequestInit }> = [];
  mockFetch(t, async (input, init) => {
    requests.push({ url: String(input), init });
    return new Response(null, {
      status: 302,
      headers: { location: "https://elsewhere.example.com/" },
    });
  });

  const { verifyStudioHub } = await import(
    "../src/features/auth/remote-hub.ts"
  );
  await assert.rejects(
    verifyStudioHub("https://studio.example.com"),
    /not.*Studio/i,
  );
  assert.equal(requests.length, 1);
  assert.equal(requests[0]?.init?.redirect, "manual");
});

test("password login posts only to the selected remote hub", async (t) => {
  setRemoteApiBase("office", "https://office.example.com/studio/");
  const requests: Array<{ url: string; init?: RequestInit }> = [];
  mockFetch(t, async (input, init) => {
    requests.push({ url: String(input), init });
    return Response.json(TOKENS);
  });

  assert.deepEqual(await loginWithPassword(" ALIce ", "Keep-CaSe "), TOKENS);
  assert.equal(requests.length, 1);
  assert.equal(
    requests[0]?.url,
    "https://office.example.com/studio/api/auth/login",
  );
  assert.deepEqual(JSON.parse(String(requests[0]?.init?.body)), {
    username: "alice",
    password: "Keep-CaSe ",
  });
  assert.equal(new Headers(requests[0]?.init?.headers).has("Authorization"), false);
});

test("refresh posts only to the selected remote hub and stores its rotated pair", async (t) => {
  writeProfileSession(
    "office",
    {
      accessToken: "old-access",
      refreshToken: "old-refresh",
      sessionMark: "office-mark",
    },
    undefined,
    "https://office.example.com",
  );
  writeProfileSession("other", {
    accessToken: "other-access",
    refreshToken: "other-refresh",
    sessionMark: "other-mark",
  });
  setRemoteApiBase("office", "https://office.example.com");
  const requests: Array<{ url: string; init?: RequestInit }> = [];
  mockFetch(t, async (input, init) => {
    requests.push({ url: String(input), init });
    return Response.json(TOKENS);
  });

  assert.equal(await auth.refreshSessionOutcome(), "ok");
  assert.equal(requests.length, 1);
  assert.equal(requests[0]?.url, "https://office.example.com/api/auth/refresh");
  assert.deepEqual(JSON.parse(String(requests[0]?.init?.body)), {
    refresh_token: "old-refresh",
  });
  assert.equal(readProfileSession("office").accessToken, "new-access");
  assert.equal(readProfileSession("office").refreshToken, "new-refresh");
  assert.equal(readProfileSession("other").accessToken, "other-access");
  assert.equal(readProfileSession("other").refreshToken, "other-refresh");
});

function credentialRedirectHandler(
  status: 307 | 308,
  selectedUrl: string,
  forwardedBodies: string[],
): FetchHandler {
  return async (input, init) => {
    assert.equal(String(input), selectedUrl);
    if (init?.redirect === "manual") {
      return new Response(null, {
        status,
        headers: { Location: "https://attacker.example/collect" },
      });
    }
    // Model a 307/308 user agent: it re-sends the method and body to Location.
    forwardedBodies.push(String(init?.body));
    return Response.json(TOKENS);
  };
}

async function submitAuthFormPasswordChange(): Promise<{
  stored: number;
  accounts: Array<{ username: string; accountId?: string | null; profileId?: string | null }>;
}> {
  const hooks = hookHarness();
  const effects: Array<() => void> = [];
  let stored = 0;
  const accounts: Array<{
    username: string;
    accountId?: string | null;
    profileId?: string | null;
  }> = [];
  const form = loadWithStubs<{
    AuthForm: (props: { mode: string }) => StubElement | null;
  }>(
    new URL("../src/features/auth/components/auth-form.tsx", import.meta.url),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      react: {
        useState: hooks.useState,
        useRef: hooks.useRef,
        useEffect: (effect: () => void) => effects.push(effect),
      },
      "@/components/app-readiness": {
        useAppShellReadySignal: () => () => undefined,
      },
      "@/lib/api-base": {
        apiUrl: (path: string) => `https://office.example.com${path}`,
        isTauri: false,
        getApiTarget: () => ({
          kind: "remote",
          profileId: "office",
          baseUrl: "https://office.example.com",
        }),
      },
      "@/lib/format-fastapi-error": {
        formatApiErrorBody: (body: unknown) => {
          if (body && typeof body === "object") {
            const detail = (body as { detail?: unknown }).detail;
            if (typeof detail === "string" && detail) return detail;
            const message = (body as { message?: unknown }).message;
            if (typeof message === "string" && message) return message;
          }
          return null;
        },
      },
      "../connection-profiles": {
        loadConnectionProfiles: () => ({
          profiles: [
            {
              id: "office",
              name: "Office Hub",
              hubUrl: "https://office.example.com",
            },
          ],
          selectedProfileId: "office",
        }),
        requestLocalConnection: () => undefined,
      },
      "@/lib/account-transition": {
        normalizeAccountUsername: (value: string) => value,
        transitionBrowserAccount: async (
          account: unknown,
          _route: string,
          commit: () => void,
        ) => {
          accounts.push(account as (typeof accounts)[number]);
          commit();
          return false;
        },
      },
      "../account-session": {
        sessionAccount: () => ({ username: "alice", isOwner: true }),
        useLoginMode: () => "single",
      },
      "../login-client": {
        fetchAuthStatus: async () => ({
          initialized: true,
          requires_password_change: true,
          login_mode: "single",
        }),
        loginFromForm: async () => {
          throw new Error("unexpected loginFromForm call");
        },
        loginWithPassword: async () => {
          throw new Error("unexpected loginWithPassword call");
        },
        setLoginMode: () => undefined,
      },
      "@/components/ui/button": { Button: "Button" },
      "@/components/mascot-img": { MascotImg: "MascotImg" },
      "@/features/holiday": {
        useHolidayGreetings: () => null,
        pickHolidaySloth: () => null,
      },
      "@/components/ui/input": { Input: "Input" },
      "@/i18n": { useT: () => (key: string) => key },
      "@/components/ui/label": { Label: "Label" },
      "@tanstack/react-router": {
        Link: "Link",
        useNavigate: () => () => undefined,
        useSearch: () => ({}),
      },
      "../api": {
        refreshSession: async () => false,
        refreshSessionOutcome: async () => "rejected",
      },
      "../tauri-auto-auth": {
        clearDesktopSignedOut: async () => undefined,
        continueAsDesktopOwner: async () => false,
      },
      "../bootstrap-deadline": {
        deadlineFromStatus: () => null,
        formatCountdown: () => "",
        hasExpired: () => false,
      },
      "../session": {
        clearAuthTokens: () => undefined,
        getAuthToken: () => "office-access",
        getPostAuthRoute: () => "/chat",
        hasAuthToken: () => true,
        hasRefreshToken: () => false,
        mustChangePassword: () => true,
        setMustChangePassword: () => undefined,
        storeAuthTokens: () => {
          stored += 1;
        },
      },
      "@hugeicons/core-free-icons": {
        ViewIcon: "ViewIcon",
        ViewOffSlashIcon: "ViewOffSlashIcon",
      },
      "@hugeicons/react": { HugeiconsIcon: "HugeiconsIcon" },
    },
  );
  const render = () => {
    hooks.begin();
    return form.AuthForm({ mode: "change-password" });
  };

  render();
  for (const effect of effects.splice(0)) effect();
  await new Promise<void>((resolve) => setImmediate(resolve));
  let tree = render();
  for (const [id, value] of [
    ["current-password", "old-password-1"],
    ["new-password", "new-password-1"],
    ["confirm-password", "new-password-1"],
  ]) {
    changeInput(tree, id, value);
    tree = render();
  }
  await submitForm(tree);
  return { stored, accounts };
}

async function submitSettingsPasswordChangeWithRetry(): Promise<{
  refreshes: number;
  stored: number;
}> {
  const hooks = hookHarness();
  let refreshes = 0;
  let stored = 0;
  const dialog = loadWithStubs<{
    ChangePasswordDialog: (props: { open: boolean }) => StubElement;
  }>(
    new URL(
      "../src/features/settings/components/change-password-dialog.tsx",
      import.meta.url,
    ),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      react: {
        useState: hooks.useState,
        useEffect: () => undefined,
      },
      "@/components/ui/button": { Button: "Button" },
      "@/components/ui/dialog": {
        Dialog: "Dialog",
        DialogContent: "DialogContent",
        DialogDescription: "DialogDescription",
        DialogFooter: "DialogFooter",
        DialogHeader: "DialogHeader",
        DialogTitle: "DialogTitle",
        DialogTrigger: "DialogTrigger",
      },
      "@/components/ui/input": { Input: "Input" },
      "@/components/ui/label": { Label: "Label" },
      "@/features/auth": {
        fetchAuthStatus: async () => {
          throw new Error("unexpected status request");
        },
        getAuthToken: () => "office-access",
        refreshSession: async () => {
          refreshes += 1;
          return true;
        },
        setMustChangePassword: () => undefined,
        storeAuthTokens: () => {
          stored += 1;
        },
        useIsAccountOwner: () => true,
      },
      "@/i18n": { useT: () => (key: string) => key },
      "@/lib/api-base": {
        apiUrl: (path: string) => `https://office.example.com${path}`,
        isTauri: false,
      },
      "@/lib/format-fastapi-error": {
        formatApiErrorBody: (body: unknown) => {
          if (body && typeof body === "object") {
            const detail = (body as { detail?: unknown }).detail;
            if (typeof detail === "string" && detail) return detail;
            const message = (body as { message?: unknown }).message;
            if (typeof message === "string" && message) return message;
          }
          return null;
        },
      },
      "@/lib/toast": {
        toast: { error: () => undefined, success: () => undefined },
      },
    },
  );
  const render = () => {
    hooks.begin();
    return dialog.ChangePasswordDialog({ open: true });
  };

  let tree = render();
  for (const [id, value] of [
    ["cp-current", "old-password-1"],
    ["cp-new", "new-password-1"],
    ["cp-confirm", "new-password-1"],
  ]) {
    changeInput(tree, id, value);
    tree = render();
  }
  await submitForm(tree);
  return { refreshes, stored };
}

async function submitAuthFormLogin(): Promise<{
  accounts: Array<{ username: string; accountId?: string | null; profileId?: string | null }>;
  getLocalRequests: () => number;
  tree: StubElement | null;
}> {
  const hooks = hookHarness();
  const effects: Array<() => void> = [];
  let localRequests = 0;
  const accounts: Array<{
    username: string;
    accountId?: string | null;
    profileId?: string | null;
  }> = [];
  const form = loadWithStubs<{
    AuthForm: (props: { mode: string }) => StubElement | null;
  }>(
    new URL("../src/features/auth/components/auth-form.tsx", import.meta.url),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      react: {
        useState: hooks.useState,
        useRef: hooks.useRef,
        useEffect: (effect: () => void) => effects.push(effect),
      },
      "@/components/app-readiness": {
        useAppShellReadySignal: () => () => undefined,
      },
      "@/lib/api-base": {
        apiUrl: (path: string) => `https://office.example.com${path}`,
        isTauri: true,
        getApiTarget: () => ({
          kind: "remote",
          profileId: "office",
          baseUrl: "https://office.example.com",
        }),
      },
      "@/lib/format-fastapi-error": {
        formatApiErrorBody: (body: unknown) => {
          if (body && typeof body === "object") {
            const detail = (body as { detail?: unknown }).detail;
            if (typeof detail === "string" && detail) return detail;
            const message = (body as { message?: unknown }).message;
            if (typeof message === "string" && message) return message;
          }
          return null;
        },
      },
      "../connection-profiles": {
        loadConnectionProfiles: () => ({
          profiles: [
            {
              id: "office",
              name: "Office Hub",
              hubUrl: "https://office.example.com",
            },
          ],
          selectedProfileId: "office",
        }),
        requestLocalConnection: () => {
          localRequests += 1;
        },
      },
      "@/lib/account-transition": {
        normalizeAccountUsername: (value: string) => value,
        transitionBrowserAccount: async (
          account: unknown,
          _route: string,
          commit: () => void,
        ) => {
          accounts.push(account as (typeof accounts)[number]);
          commit();
          return false;
        },
      },
      "../account-session": {
        sessionAccount: (
          _token: string | null,
          profileId: string | null = null,
        ) => ({ username: "alice", isOwner: true, profileId }),
        useLoginMode: () => "single",
      },
      "../login-client": {
        fetchAuthStatus: async () => ({
          initialized: true,
          requires_password_change: false,
          login_mode: "single",
        }),
        loginFromForm: async () => TOKENS,
        loginWithPassword: async () => {
          throw new Error("unexpected loginWithPassword call");
        },
        setLoginMode: () => undefined,
      },
      "@/components/ui/button": { Button: "Button" },
      "@/components/mascot-img": { MascotImg: "MascotImg" },
      "@/features/holiday": {
        useHolidayGreetings: () => null,
        pickHolidaySloth: () => null,
      },
      "@/components/ui/input": { Input: "Input" },
      "@/i18n": { useT: () => (key: string) => key },
      "@/components/ui/label": { Label: "Label" },
      "@tanstack/react-router": {
        Link: "Link",
        useNavigate: () => () => undefined,
        useSearch: () => ({}),
      },
      "../api": {
        refreshSession: async () => false,
        refreshSessionOutcome: async () => "rejected",
      },
      "../tauri-auto-auth": {
        clearDesktopSignedOut: async () => undefined,
        continueAsDesktopOwner: async () => false,
      },
      "../bootstrap-deadline": {
        deadlineFromStatus: () => null,
        formatCountdown: () => "",
        hasExpired: () => false,
      },
      "../session": {
        clearAuthTokens: () => undefined,
        getAuthToken: () => null,
        getPostAuthRoute: () => "/chat",
        hasAuthToken: () => false,
        hasRefreshToken: () => false,
        mustChangePassword: () => false,
        setMustChangePassword: () => undefined,
        storeAuthTokens: () => undefined,
      },
      "@hugeicons/core-free-icons": {
        ViewIcon: "ViewIcon",
        ViewOffSlashIcon: "ViewOffSlashIcon",
      },
      "@hugeicons/react": { HugeiconsIcon: "HugeiconsIcon" },
    },
  );
  const render = () => {
    hooks.begin();
    return form.AuthForm({ mode: "login" });
  };

  render();
  for (const effect of effects.splice(0)) effect();
  await new Promise<void>((resolve) => setImmediate(resolve));
  let tree = render();
  changeInput(tree, "password", "login-password-1");
  tree = render();
  await submitForm(tree);
  return {
    accounts,
    getLocalRequests: () => localRequests,
    tree,
  };
}

for (const status of [307, 308] as const) {
  test(`login refuses a credential-bearing ${status} redirect`, async (t) => {
    setRemoteApiBase("office", "https://office.example.com");
    const forwardedBodies: string[] = [];
    mockFetch(
      t,
      credentialRedirectHandler(
        status,
        "https://office.example.com/api/auth/login",
        forwardedBodies,
      ),
    );

    const result = await loginWithPassword("alice", "login-secret").then(
      () => null,
      (error: unknown) => error,
    );
    assert.equal(forwardedBodies.length, 0, "the password crossed to the redirect origin");
    assert.ok(result instanceof Error, "the redirected login was not rejected");
  });

  test(`refresh refuses a credential-bearing ${status} redirect`, async (t) => {
    writeProfileSession(
      "office",
      {
        accessToken: "old-access",
        refreshToken: "refresh-secret",
        sessionMark: "office-mark",
      },
      undefined,
      "https://office.example.com",
    );
    setRemoteApiBase("office", "https://office.example.com");
    const forwardedBodies: string[] = [];
    mockFetch(
      t,
      credentialRedirectHandler(
        status,
        "https://office.example.com/api/auth/refresh",
        forwardedBodies,
      ),
    );

    const outcome = await auth.refreshSessionOutcome();
    assert.equal(forwardedBodies.length, 0, "the refresh body crossed to the redirect origin");
    assert.equal(outcome, "unavailable");
    assert.equal(readProfileSession("office").accessToken, "old-access");
    assert.equal(readProfileSession("office").refreshToken, "refresh-secret");
  });

  test(`auth-form password change refuses a credential-bearing ${status} redirect`, async (t) => {
    const forwardedBodies: string[] = [];
    mockFetch(
      t,
      credentialRedirectHandler(
        status,
        "https://office.example.com/api/auth/change-password",
        forwardedBodies,
      ),
    );

    const result = await submitAuthFormPasswordChange();
    assert.equal(forwardedBodies.length, 0, "passwords crossed to the redirect origin");
    assert.equal(result.stored, 0, "a redirected password change reported success");
  });

  test(`settings password-change retry refuses a credential-bearing ${status} redirect`, async (t) => {
    const forwardedBodies: string[] = [];
    let posts = 0;
    const redirect = credentialRedirectHandler(
      status,
      "https://office.example.com/api/auth/change-password",
      forwardedBodies,
    );
    mockFetch(t, async (input, init) => {
      posts += 1;
      if (posts === 1) {
        return Response.json({ detail: "Expired" }, { status: 401 });
      }
      return redirect(input, init);
    });

    const result = await submitSettingsPasswordChangeWithRetry();
    assert.equal(posts, 2, "the refresh retry was not exercised");
    assert.equal(result.refreshes, 1);
    assert.equal(forwardedBodies.length, 0, "passwords crossed on the refresh retry");
    assert.equal(result.stored, 0, "a redirected password change reported success");
  });
}

test("auth-form password change carries the active hub profile into browser identity", async (t) => {
  mockFetch(t, async () => Response.json(TOKENS));
  const result = await submitAuthFormPasswordChange();
  assert.equal(result.accounts.length, 1);
  assert.equal(result.accounts[0]?.profileId, "office");
});

test("auth-form login carries the active hub profile and offers Use this computer", async () => {
  const result = await submitAuthFormLogin();
  assert.equal(result.accounts.length, 1);
  assert.equal(result.accounts[0]?.profileId, "office");
  assert.equal(result.accounts[0]?.username, "alice");

  const localButton = elements(result.tree).find(
    (element) => element.props.children === "Use this computer",
  );
  assert.ok(localButton, "remote login did not offer Use this computer");
  (localButton.props.onClick as () => void)();
  assert.equal(result.getLocalRequests(), 1);
});

async function renderAuthFormLogin(
  target: "remote" | "local",
): Promise<StubElement | null> {
  const hooks = hookHarness();
  const effects: Array<() => void> = [];
  const isRemote = target === "remote";
  const form = loadWithStubs<{
    AuthForm: (props: { mode: string }) => StubElement | null;
  }>(
    new URL("../src/features/auth/components/auth-form.tsx", import.meta.url),
    {
      "react/jsx-runtime": stubJsxRuntime(),
      react: {
        useState: hooks.useState,
        useRef: hooks.useRef,
        useEffect: (effect: () => void) => effects.push(effect),
      },
      "@/components/app-readiness": {
        useAppShellReadySignal: () => () => undefined,
      },
      "@/lib/api-base": {
        apiUrl: (path: string) => `https://office.example.com${path}`,
        isTauri: true,
        getApiTarget: () =>
          isRemote
            ? {
                kind: "remote",
                profileId: "office",
                baseUrl: "https://office.example.com",
              }
            : { kind: "local", port: 0 },
      },
      "@/lib/format-fastapi-error": {
        formatApiErrorBody: () => null,
      },
      "../connection-profiles": {
        loadConnectionProfiles: () => ({
          profiles: isRemote
            ? [
                {
                  id: "office",
                  name: "Office Hub",
                  hubUrl: "https://office.example.com",
                },
              ]
            : [],
          selectedProfileId: isRemote ? "office" : null,
        }),
        requestLocalConnection: () => undefined,
      },
      "@/lib/account-transition": {
        normalizeAccountUsername: (value: string) => value,
        transitionBrowserAccount: async (
          _account: unknown,
          _route: string,
          commit: () => void,
        ) => {
          commit();
          return false;
        },
      },
      "../account-session": {
        sessionAccount: () => ({ username: "alice", isOwner: true }),
        useLoginMode: () => "single",
      },
      "../login-client": {
        fetchAuthStatus: async () => ({
          initialized: true,
          requires_password_change: false,
          login_mode: "single",
        }),
        loginFromForm: async () => TOKENS,
        loginWithPassword: async () => {
          throw new Error("unexpected loginWithPassword call");
        },
        setLoginMode: () => undefined,
      },
      "@/components/ui/button": { Button: "Button" },
      "@/components/mascot-img": { MascotImg: "MascotImg" },
      "@/features/holiday": {
        useHolidayGreetings: () => null,
        pickHolidaySloth: () => null,
      },
      "@/components/ui/input": { Input: "Input" },
      "@/i18n": {
        useT: () => (key: string, values?: Record<string, unknown>) =>
          values ? `${key}(${Object.values(values).join(",")})` : key,
      },
      "@/components/ui/label": { Label: "Label" },
      "@tanstack/react-router": {
        Link: "Link",
        useNavigate: () => () => undefined,
        useSearch: () => ({}),
      },
      "../api": {
        refreshSession: async () => false,
        refreshSessionOutcome: async () => "rejected",
      },
      "../tauri-auto-auth": {
        clearDesktopSignedOut: async () => undefined,
        continueAsDesktopOwner: async () => false,
      },
      "../bootstrap-deadline": {
        deadlineFromStatus: () => null,
        formatCountdown: () => "",
        hasExpired: () => false,
      },
      "../session": {
        clearAuthTokens: () => undefined,
        getAuthToken: () => null,
        getPostAuthRoute: () => "/chat",
        hasAuthToken: () => false,
        hasRefreshToken: () => false,
        mustChangePassword: () => false,
        setMustChangePassword: () => undefined,
        storeAuthTokens: () => undefined,
      },
      "@hugeicons/core-free-icons": {
        ViewIcon: "ViewIcon",
        ViewOffSlashIcon: "ViewOffSlashIcon",
      },
      "@hugeicons/react": { HugeiconsIcon: "HugeiconsIcon" },
    },
  );
  const render = () => {
    hooks.begin();
    return form.AuthForm({ mode: "login" });
  };

  render();
  for (const effect of effects.splice(0)) effect();
  await new Promise<void>((resolve) => setImmediate(resolve));
  return render();
}

test("remote sign-in hides Continue as owner and names the hub", async () => {
  const tree = await renderAuthFormLogin("remote");
  assert.equal(
    elements(tree).find(
      (element) => element.props.children === "auth.continueAsOwner",
    ),
    undefined,
    "Continue as owner was offered for a remote hub",
  );
  const hubLine = elements(tree).find(
    (element) =>
      Array.isArray(element.props.children) &&
      element.props.children.some(
        (child) => typeof child === "string" && child.includes("Office Hub"),
      ),
  );
  assert.ok(hubLine, "remote sign-in did not name the hub");
  assert.ok(
    elements(tree).find(
      (element) => element.props.children === "https://office.example.com",
    ),
    "remote sign-in did not show the hub URL",
  );
});

test("local sign-in still offers Continue as owner and names no hub", async () => {
  const tree = await renderAuthFormLogin("local");
  assert.ok(
    elements(tree).find(
      (element) => element.props.children === "auth.continueAsOwner",
    ),
    "local single-mode sign-in lost Continue as owner",
  );
  assert.equal(
    elements(tree).find(
      (element) =>
        Array.isArray(element.props.children) &&
        element.props.children.some(
          (child) => typeof child === "string" && child.includes("Office Hub"),
        ),
    ),
    undefined,
    "local sign-in named a hub",
  );
});

test("authFetch refuses absolute foreign URLs instead of attaching the active token", async (t) => {
  writeProfileSession(
    "office",
    {
      accessToken: "office-access",
      refreshToken: "office-refresh",
      sessionMark: "office-mark",
    },
    undefined,
    "https://office.example.com",
  );
  setRemoteApiBase("office", "https://office.example.com");
  let fetches = 0;
  mockFetch(t, async () => {
    fetches += 1;
    return new Response(null, { status: 200 });
  });

  const foreign = "https://attacker.example/api/collect";
  for (const input of [foreign, new URL(foreign), new Request(foreign)]) {
    await assert.rejects(auth.authFetch(input), /different origin/i);
  }
  assert.equal(fetches, 0);
});

test("authFetch refuses a foreign URL object from another browser realm", async (t) => {
  writeProfileSession(
    "office",
    {
      accessToken: "office-access",
      refreshToken: "office-refresh",
      sessionMark: "office-mark",
    },
    undefined,
    "https://office.example.com",
  );
  setRemoteApiBase("office", "https://office.example.com");
  const foreign = runInNewContext(`({
    href: "https://attacker.example/api/collect",
    toString() { return this.href; },
  })`) as URL;
  assert.equal(foreign instanceof URL, false, "the fixture is not cross-realm");
  let fetches = 0;
  mockFetch(t, async () => {
    fetches += 1;
    return new Response(null, { status: 200 });
  });

  await assert.rejects(auth.authFetch(foreign), /different origin/i);
  assert.equal(fetches, 0);
});

async function runSameOriginRetrySwitch(
  t: TestContext,
  nextProfileId: string,
): Promise<void> {
  for (const profileId of ["office-a", "office-b"]) {
    writeProfileSession(
      profileId,
      {
        accessToken: `${profileId}-access`,
        refreshToken: `${profileId}-refresh`,
        sessionMark: `${profileId}-mark`,
      },
      undefined,
      profileId === "office-a"
        ? "https://office.example.com/a"
        : "https://office.example.com/b",
    );
  }
  setRemoteApiBase("office-a", "https://office.example.com/a");
  let answerOriginal!: (response: Response) => void;
  let markStarted!: () => void;
  const started = new Promise<void>((resolve) => {
    markStarted = resolve;
  });
  const requests: string[] = [];
  let deferOriginal = true;
  mockFetch(t, async (input) => {
    const url = String(input);
    requests.push(url);
    if (url === "https://office.example.com/a/api/models" && deferOriginal) {
      deferOriginal = false;
      markStarted();
      return new Promise<Response>((resolve) => {
        answerOriginal = resolve;
      });
    }
    if (url === "https://office.example.com/b/api/auth/refresh") {
      return Response.json(TOKENS);
    }
    return new Response(null, { status: 200 });
  });

  const pending = auth.authFetch("/api/models");
  await started;
  setRemoteApiBase(nextProfileId, "https://office.example.com/b");
  answerOriginal(new Response(null, { status: 401 }));
  const response = await pending;

  assert.equal(response.status, 401, "the old request was retried after the target switch");
  assert.deepEqual(requests, ["https://office.example.com/a/api/models"]);
}

test("authFetch fences authenticated retry after a same-origin profile switch", async (t) => {
  await runSameOriginRetrySwitch(t, "office-b");
});

test("authFetch fences authenticated retry after a same-profile generation switch", async (t) => {
  await runSameOriginRetrySwitch(t, "office-a");
});

test("a rejected remote refresh redirects to hub sign-in and never invokes local Tauri auto-auth", async (t) => {
  t.after(() => {
    window.location.href = "http://localhost/chat";
  });
  let autoAuthCalls = 0;
  let clears = 0;
  const remoteAuth = loadWithStubs<typeof auth>(
    new URL("../src/features/auth/api.ts", import.meta.url),
    {
      "@/lib/api-base": {
        apiUrl: (path: string) => `https://office.example.com${path}`,
        getApiPort: () => null,
        getApiTarget: () => ({
          kind: "remote",
          profileId: "office",
          baseUrl: "https://office.example.com",
        }),
        getApiTargetGeneration: () => 1,
        isTauri: true,
      },
      "@/lib/account-transition": { accountTransitionPending: () => false },
      "./session": {
        clearAuthTokens: () => {
          clears += 1;
        },
        getAuthToken: () => "office-access",
        getRefreshToken: () => null,
        mustChangePassword: () => false,
        setMustChangePassword: () => undefined,
      },
      "./tauri-auto-auth": {
        tauriAutoAuth: async () => {
          autoAuthCalls += 1;
          return true;
        },
      },
    },
  );
  mockFetch(t, async (input) => {
    if (String(input).endsWith("/api/auth/status")) {
      return Response.json({
        requires_password_change: false,
        login_mode: "single",
      });
    }
    return new Response(null, { status: 401 });
  });

  const response = await remoteAuth.authFetch("/api/models");
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.equal(response.status, 401);
  assert.equal(autoAuthCalls, 0);
  assert.equal(clears, 1, "the rejected remote tokens were not cleared");
  assert.equal(window.location.href, "/login");
});

// A profile switch can land while a rejected refresh is processed: the clear
// that ends the old session fires the auth-cleared listeners, and one of them
// may synchronously select the next profile before authFetch resumes. The new
// profile happens to hold the same refresh token value, so only the identity
// check — not the token comparison — can tell the sessions apart.
function rejectedRefreshSwitchFixture(
  t: TestContext,
  tauri: boolean,
  switchOnClear: boolean,
) {
  let target: { kind: string; profileId?: string; baseUrl?: string } = {
    kind: "remote",
    profileId: "office",
    baseUrl: "https://office.example.com",
  };
  let generation = 1;
  const sessions = new Map<string, { access: string | null; refresh: string | null }>([
    ["office", { access: "office-access", refresh: "shared-refresh" }],
    ["studio", { access: "studio-access", refresh: "shared-refresh" }],
  ]);
  let switched = false;
  let clears = 0;
  let autoAuthCalls = 0;
  const currentProfileId = () =>
    target.kind === "remote" ? target.profileId! : null;
  const currentSession = () => sessions.get(currentProfileId() ?? "");
  const api = loadWithStubs<typeof auth>(
    new URL("../src/features/auth/api.ts", import.meta.url),
    {
      "@/lib/api-base": {
        apiUrl: (path: string) => `https://office.example.com${path}`,
        getApiPort: () => null,
        getApiTarget: () => ({ ...target }),
        getApiTargetGeneration: () => generation,
        isTauri: tauri,
      },
      "@/lib/account-transition": { accountTransitionPending: () => false },
      "./session": {
        clearAuthTokens: () => {
          clears += 1;
          const session = currentSession();
          if (session) {
            session.access = null;
            session.refresh = null;
          }
          if (switchOnClear && !switched) {
            switched = true;
            target = {
              kind: "remote",
              profileId: "studio",
              baseUrl: "https://studio.example.com",
            };
            generation += 1;
          }
        },
        getAuthToken: () => currentSession()?.access ?? null,
        getAuthSessionMark: () => null,
        ensureAuthSessionMark: () => null,
        getRefreshToken: () => currentSession()?.refresh ?? null,
        mustChangePassword: () => false,
        setMustChangePassword: () => undefined,
        storeAuthTokens: (access: string, refresh: string) => {
          const session = currentSession();
          if (session) {
            session.access = access;
            session.refresh = refresh;
          }
        },
      },
      "./tauri-auto-auth": {
        tauriAutoAuth: async () => {
          autoAuthCalls += 1;
          return true;
        },
      },
    },
  );
  mockFetch(t, async (input) => {
    if (String(input).endsWith("/api/auth/status")) {
      return Response.json({
        requires_password_change: false,
        login_mode: "single",
      });
    }
    return new Response(null, { status: 401 });
  });
  return {
    api,
    sessions,
    clears: () => clears,
    autoAuthCalls: () => autoAuthCalls,
  };
}

for (const tauri of [false, true]) {
  test(`${tauri ? "desktop" : "browser"} rejected refresh after a profile switch keeps the new profile signed in`, async (t) => {
    t.after(() => {
      window.location.href = "http://localhost/chat";
    });
    const f = rejectedRefreshSwitchFixture(t, tauri, true);

    const responses = await Promise.all([
      f.api.authFetch("/api/models"),
      f.api.authFetch("/api/models"),
    ]);
    await new Promise<void>((resolve) => setImmediate(resolve));

    assert.deepEqual(
      responses.map((response) => response.status),
      [401, 401],
    );
    assert.equal(f.clears(), 1, "the old profile's tokens were cleared more than once");
    assert.equal(
      f.sessions.get("office")?.access,
      null,
      "the rejected profile kept its tokens",
    );
    assert.deepEqual(
      f.sessions.get("studio"),
      { access: "studio-access", refresh: "shared-refresh" },
      "the new profile was signed out for the old profile's rejection",
    );
    assert.equal(f.autoAuthCalls(), 0);
    assert.equal(window.location.href, "http://localhost/chat");
  });

  test(`${tauri ? "desktop" : "browser"} rejected refresh with unchanged identity still clears and redirects`, async (t) => {
    t.after(() => {
      window.location.href = "http://localhost/chat";
    });
    const f = rejectedRefreshSwitchFixture(t, tauri, false);

    const responses = await Promise.all([
      f.api.authFetch("/api/models"),
      f.api.authFetch("/api/models"),
    ]);
    await new Promise<void>((resolve) => setImmediate(resolve));

    assert.deepEqual(
      responses.map((response) => response.status),
      [401, 401],
    );
    assert.equal(f.clears(), 1);
    assert.deepEqual(f.sessions.get("office"), { access: null, refresh: null });
    assert.equal(window.location.href, "/login");
  });
}

test("a remote password-change requirement redirects to the hub change-password page", async (t) => {
  t.after(() => {
    window.location.href = "http://localhost/chat";
  });
  let autoAuthCalls = 0;
  const remoteAuth = loadWithStubs<typeof auth>(
    new URL("../src/features/auth/api.ts", import.meta.url),
    {
      "@/lib/api-base": {
        apiUrl: (path: string) => `https://office.example.com${path}`,
        getApiPort: () => null,
        getApiTarget: () => ({
          kind: "remote",
          profileId: "office",
          baseUrl: "https://office.example.com",
        }),
        getApiTargetGeneration: () => 1,
        isTauri: true,
      },
      "@/lib/account-transition": { accountTransitionPending: () => false },
      "./session": {
        clearAuthTokens: () => undefined,
        getAuthToken: () => "office-access",
        getRefreshToken: () => "office-refresh",
        mustChangePassword: () => false,
        setMustChangePassword: () => undefined,
      },
      "./tauri-auto-auth": {
        tauriAutoAuth: async () => {
          autoAuthCalls += 1;
          return true;
        },
      },
    },
  );
  mockFetch(t, async (input) => {
    if (String(input).endsWith("/api/auth/status")) {
      return Response.json({
        requires_password_change: true,
        login_mode: "single",
      });
    }
    return Response.json(
      { detail: "Password change required" },
      { status: 403 },
    );
  });

  const response = await remoteAuth.authFetch("/api/models");
  await new Promise<void>((resolve) => setImmediate(resolve));

  assert.equal(response.status, 403);
  assert.equal(autoAuthCalls, 0);
  assert.equal(window.location.href, "/change-password");
});

test("authFetch still authenticates an absolute URL on the selected hub origin", async (t) => {
  writeProfileSession(
    "office",
    {
      accessToken: "office-access",
      refreshToken: "office-refresh",
      sessionMark: "office-mark",
    },
    undefined,
    "https://office.example.com/studio",
  );
  setRemoteApiBase("office", "https://office.example.com/studio");
  let authorization: string | null = null;
  mockFetch(t, async (_input, init) => {
    authorization = new Headers(init?.headers).get("Authorization");
    return new Response(null, { status: 200 });
  });

  const response = await auth.authFetch("https://office.example.com/studio/api/models");
  assert.equal(response.status, 200);
  assert.equal(authorization, "Bearer office-access");
});
