// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { apiUrl } from "@/lib/api-base";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";
import {
  isOwnerBrowser,
  normalizeAccountUsername,
  resetFullAccess,
} from "@/lib/account-transition";

export type LoginMode = "single" | "multi";
export type AuthStatusResponse = {
  initialized: boolean;
  proxy_username?: string;
  requires_password_change: boolean;
  bootstrap_deadline_seconds?: number | null;
  login_mode?: LoginMode;
  /** Really "no other account exists": the owner has Full access either way. */
  full_access?: boolean;
};
export type TokenResponse = {
  access_token: string;
  refresh_token: string;
  must_change_password: boolean;
  account_id?: string | null;
};

export const LOGIN_MODE_HINT_KEY = "unsloth.auth-login-mode.v1";
function authHint(): string | null {
  try {
    return typeof window !== "undefined"
      ? window.localStorage.getItem(LOGIN_MODE_HINT_KEY)
      : null;
  } catch {
    return null;
  }
}
function initialLoginMode(): LoginMode {
  return authHint() === "multi" ? "multi" : "single";
}
let loginMode: LoginMode = initialLoginMode();
let statusKnown = false;
let inflight: Promise<AuthStatusResponse> | null = null;
const listeners = new Set<() => void>();
export const getLoginMode = (): LoginMode => loginMode;
export const getConfirmedLoginMode = (): LoginMode | null =>
  statusKnown ? loginMode : null;
export const subscribeLoginMode = (listener: () => void): (() => void) => {
  if (listeners.size === 0 && typeof window !== "undefined") {
    window.addEventListener("storage", onLoginModeStorage);
  }
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0 && typeof window !== "undefined") {
      window.removeEventListener("storage", onLoginModeStorage);
    }
  };
};
function onLoginModeStorage(event: StorageEvent): void {
  // A removed hint can be account cleanup, so relaxing policy waits for a fresh server status.
  if (
    event.key !== LOGIN_MODE_HINT_KEY ||
    (event.storageArea && event.storageArea !== window.localStorage)
  )
    return;
  if (event.newValue === "multi") setLoginMode("multi");
  else if (event.newValue === "restricted") setLoginMode(loginMode, false);
}
let onlyAccount: boolean = authHint() === null;
export const isOnlyAccount = (): boolean => onlyAccount;
export function setLoginMode(mode: LoginMode, only?: boolean): void {
  const firstAnswer = !statusKnown;
  statusKnown = true;
  const alone = only ?? (mode === "multi" ? false : onlyAccount);
  if (typeof window !== "undefined") {
    if (!isOwnerBrowser(window.localStorage)) resetFullAccess(window.localStorage);
    const hint = mode === "multi" ? "multi" : alone ? null : "restricted";
    const stored = window.localStorage.getItem(LOGIN_MODE_HINT_KEY);
    if (hint === null) {
      if (stored !== null) window.localStorage.removeItem(LOGIN_MODE_HINT_KEY);
    } else if (stored !== hint) {
      window.localStorage.setItem(LOGIN_MODE_HINT_KEY, hint);
    }
  }
  const changed =
    firstAnswer || loginMode !== mode || onlyAccount !== alone;
  loginMode = mode;
  onlyAccount = alone;
  if (changed) listeners.forEach((listener) => listener());
}
export async function fetchAuthStatus(): Promise<AuthStatusResponse> {
  if (inflight) return inflight;
  inflight = (async () => {
    const response = await fetch(apiUrl("/api/auth/status"));
    if (!response.ok) throw new Error("Failed to load auth status.");
    const result = (await response.json()) as AuthStatusResponse;
    setLoginMode(result.login_mode ?? "single", result.full_access);
    return result;
  })();
  try {
    return await inflight;
  } finally {
    inflight = null;
  }
}
export function ensureLoginMode(): void {
  if (!statusKnown && (loginMode === "multi" || !onlyAccount))
    void fetchAuthStatus().catch(() => undefined);
}

export class LoginError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export async function loginWithPassword(
  username: string,
  password: string,
): Promise<TokenResponse> {
  return postLogin("/api/auth/login", { username: normalizeAccountUsername(username), password });
}

export function loginWithProxySession(username: string): Promise<TokenResponse> {
  return postLogin("/api/auth/proxy-login", { username });
}

async function postLogin(path: string, body: Record<string, string>): Promise<TokenResponse> {
  const response = await fetch(apiUrl(path), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new LoginError(
      formatApiErrorBody(payload) ?? "Login failed.",
      response.status,
    );
  }
  return response.json();
}

/** Only a rejected single-mode submit probes for an account created since page load. */
export async function loginFromForm(
  mode: LoginMode,
  username: string,
  password: string,
): Promise<TokenResponse | null> {
  try {
    return await loginWithPassword(
      mode === "single" ? "unsloth" : username,
      password,
    );
  } catch (error) {
    if (
      mode === "single" &&
      error instanceof LoginError &&
      error.status === 401
    ) {
      const status = await fetchAuthStatus().catch(() => null);
      if (status?.login_mode === "multi") return null;
    }
    throw error;
  }
}
