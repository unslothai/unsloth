// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: route sessions through the hydrated active connection profile.

import { getApiTarget, isTauri } from "@/lib/api-base";
import { installAccountTransitionListener } from "@/lib/account-transition";
import { getLoginMode } from "./login-client";
import {
  clearProfileSession,
  readProfileSession,
  writeProfileSession,
} from "./profile-sessions";

import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
} from "./session-events";

export {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
} from "./session-events";
export { isAuthSessionBoundaryEvent } from "./session-boundary";
export {
  AUTH_MUST_CHANGE_PASSWORD_KEY,
  AUTH_REFRESH_TOKEN_KEY,
  AUTH_SESSION_MARK_KEY,
  AUTH_TOKEN_KEY,
} from "./profile-sessions";

if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
  installAccountTransitionListener();
}

let authSessionEpoch = 0;

/** Stable across access-token refreshes; changes when an auth session starts or clears. */
export function getAuthSessionEpoch(): number {
  return authSessionEpoch;
}

type PostAuthRoute = "/change-password" | "/chat";

function canUseStorage(): boolean {
  return typeof window !== "undefined";
}

function activeProfileId(): string | null {
  const target = getApiTarget();
  return target.kind === "remote" ? target.profileId : null;
}

/** The active remote profile's normalized hub URL; null for local mode. */
function activeProfileOrigin(): string | null {
  const target = getApiTarget();
  return target.kind === "remote" ? target.baseUrl : null;
}

function readActiveSession() {
  return readProfileSession(activeProfileId(), undefined, activeProfileOrigin());
}

function newSessionMark(): string {
  return `${Date.now()}.${Math.random()}`;
}

export function hasAuthToken(): boolean {
  if (!canUseStorage()) return false;
  return Boolean(readActiveSession().accessToken);
}

export function hasRefreshToken(): boolean {
  if (!canUseStorage()) return false;
  return Boolean(readActiveSession().refreshToken);
}

export function getAuthToken(): string | null {
  if (!canUseStorage()) return null;
  return readActiveSession().accessToken;
}

export function getRefreshToken(): string | null {
  if (!canUseStorage()) return null;
  return readActiveSession().refreshToken;
}

export function getAuthSessionMark(): string | null {
  if (!canUseStorage()) return null;
  return readActiveSession().sessionMark;
}

/** Give sessions created before session markers the same cross-window boundary as new ones. */
export function ensureAuthSessionMark(): string | null {
  if (!canUseStorage()) return null;
  const current = readActiveSession();
  if (current.sessionMark) return current.sessionMark;
  const sessionMark = newSessionMark();
  writeProfileSession(
    activeProfileId(),
    { ...current, sessionMark },
    undefined,
    activeProfileOrigin(),
  );
  return sessionMark;
}

export function storeAuthTokens(
  accessToken: string,
  refreshToken: string,
  preserveSessionMark = false,
): void {
  // must_change_password is set via setMustChangePassword() so CodeQL does not flag the JWT writes.
  if (!canUseStorage()) return;
  const profileId = activeProfileId();
  const origin = activeProfileOrigin();
  const current = readProfileSession(profileId, undefined, origin);
  const sessionStarted = !current.accessToken;
  let sessionMark = current.sessionMark;
  if (sessionStarted) {
    if (!preserveSessionMark || !sessionMark) sessionMark = newSessionMark();
  } else if (!sessionMark) {
    // Backfill the key for pre-existing sessions so a later sign-out has something to remove (and
    // fire a storage event). Not a new session, so no epoch bump.
    sessionMark = newSessionMark();
  }
  writeProfileSession(
    profileId,
    {
      ...current,
      accessToken,
      refreshToken,
      sessionMark,
    },
    undefined,
    origin,
  );
  if (sessionStarted) {
    authSessionEpoch += 1;
    window.dispatchEvent(new Event(AUTH_SESSION_STORED_EVENT));
  }
}

export function clearAuthTokens(): void {
  if (!canUseStorage()) return;
  authSessionEpoch += 1;
  clearProfileSession(activeProfileId());
  window.dispatchEvent(new Event(AUTH_SESSION_CLEARED_EVENT));
}

// Stored as key presence so CodeQL does not flow must_change_password into setItem.
// The value is a route hint, not a secret.
export function mustChangePassword(): boolean {
  if (!canUseStorage()) return false;
  return readActiveSession().mustChangePassword;
}

export function setMustChangePassword(required: boolean): void {
  if (!canUseStorage()) return;
  const profileId = activeProfileId();
  const origin = activeProfileOrigin();
  writeProfileSession(
    profileId,
    {
      ...readProfileSession(profileId, undefined, origin),
      mustChangePassword: required,
    },
    undefined,
    origin,
  );
}

export function getPostAuthRoute(): PostAuthRoute {
  // The single-mode shortcut is local-only: the shell secret proves the owner
  // for the local backend, but a remote hub in single mode still owes its
  // password change, so it must fall through to the mustChangePassword check.
  if (isTauri && getLoginMode() === "single" && activeProfileId() === null)
    return "/chat";
  if (mustChangePassword()) return "/change-password";
  return "/chat";
}

/** Until a required password change lands, the backend 403s every other route. */
export function hasSettledAuthSession(): boolean {
  return hasAuthToken() && getPostAuthRoute() === "/chat";
}
