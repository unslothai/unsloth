// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const AUTH_TOKEN_KEY = "unsloth_auth_token";
export const AUTH_REFRESH_TOKEN_KEY = "unsloth_auth_refresh_token";
export const AUTH_MUST_CHANGE_PASSWORD_KEY = "unsloth_auth_must_change_password";
/** Cross-tab counterpart to the session epoch: stable across refresh, removed when a session ends. */
export const AUTH_SESSION_MARK_KEY = "unsloth_auth_session_mark";

/** Remote records are separate by stable profile ID; null is the legacy local profile. */
export const PROFILE_SESSION_STORAGE_PREFIX = "unsloth.profile-session.v1:";
export const LOCAL_PROFILE_SESSION_KEYS = [
  AUTH_TOKEN_KEY,
  AUTH_REFRESH_TOKEN_KEY,
  AUTH_MUST_CHANGE_PASSWORD_KEY,
  AUTH_SESSION_MARK_KEY,
] as const;

export interface ProfileSession {
  accessToken: string | null;
  refreshToken: string | null;
  sessionMark: string | null;
  mustChangePassword?: boolean;
}

export type ProfileSessionStorage = Pick<
  Storage,
  "getItem" | "setItem" | "removeItem"
>;

type StoredProfileSession = ProfileSession & {
  version: 1;
  /**
   * Normalized hub origin this record was written for. A record written
   * before origin binding has no origin and is unbound: a bound read must
   * never reuse it for a remote profile whose origin is known.
   */
  origin?: string;
};

/**
 * Normalize a hub URL to the form stored on a session record. Returns null
 * for anything that is not an absolute HTTP(S) URL, so an unusable origin
 * can never match a stored one.
 */
function normalizeSessionOrigin(origin: string | null | undefined): string | null {
  if (typeof origin !== "string") return null;
  const value = origin.trim();
  if (!value) return null;
  try {
    const parsed = new URL(value);
    if (
      (parsed.protocol !== "http:" && parsed.protocol !== "https:") ||
      !parsed.hostname
    ) {
      return null;
    }
    return parsed.href.replace(/\/+$/, "");
  } catch {
    return null;
  }
}

function emptySession(): Required<ProfileSession> {
  return {
    accessToken: null,
    refreshToken: null,
    sessionMark: null,
    mustChangePassword: false,
  };
}

function defaultStorage(): ProfileSessionStorage | null {
  return globalThis.localStorage ?? null;
}

function remoteSessionKey(profileId: string): string {
  if (!profileId.trim()) throw new Error("A profile session requires a profile ID.");
  return PROFILE_SESSION_STORAGE_PREFIX + JSON.stringify(profileId);
}

function normalizedSession(session: Partial<ProfileSession>): Required<ProfileSession> {
  return {
    accessToken: typeof session.accessToken === "string" ? session.accessToken : null,
    refreshToken: typeof session.refreshToken === "string" ? session.refreshToken : null,
    sessionMark: typeof session.sessionMark === "string" ? session.sessionMark : null,
    mustChangePassword: session.mustChangePassword === true,
  };
}

function storedSessionRecord(raw: string | null): {
  session: Required<ProfileSession>;
  origin: string | null;
} {
  if (!raw) return { session: emptySession(), origin: null };
  try {
    const record = JSON.parse(raw) as Partial<StoredProfileSession> | null;
    if (!record || typeof record !== "object" || record.version !== 1) {
      return { session: emptySession(), origin: null };
    }
    return {
      session: normalizedSession(record),
      origin: normalizeSessionOrigin(record.origin),
    };
  } catch {
    return { session: emptySession(), origin: null };
  }
}

function storedSession(raw: string | null): Required<ProfileSession> {
  return storedSessionRecord(raw).session;
}

function writeNullable(
  storage: ProfileSessionStorage,
  key: string,
  value: string | null,
): void {
  if (value === null) storage.removeItem(key);
  else storage.setItem(key, value);
}

/**
 * Read a profile's session, bound to the profile's current hub origin.
 *
 * A remote session is keyed by {profileId, origin}: when `expectedOrigin`
 * is given, a stored record is returned only if its recorded origin matches
 * it. A record with no stored origin (written before origin binding) is
 * unbound and is treated as empty for a remote profile whose origin is
 * known, so changing a hub URL can never reuse the old hub's tokens.
 * Omitting `expectedOrigin` returns the stored record unbound; only direct
 * storage assertions use that form — every production call site passes the
 * active profile's hub URL. Local (null profile) sessions are unchanged.
 */
export function readProfileSession(
  profileId: string | null,
  storage: ProfileSessionStorage | null = defaultStorage(),
  expectedOrigin?: string | null,
): Required<ProfileSession> {
  if (profileId !== null) {
    const { session, origin } = storedSessionRecord(
      storage?.getItem(remoteSessionKey(profileId)) ?? null,
    );
    if (expectedOrigin !== undefined && expectedOrigin !== null) {
      const expected = normalizeSessionOrigin(expectedOrigin);
      if (expected === null || origin !== expected) return emptySession();
    }
    return session;
  }
  if (!storage) return emptySession();
  return {
    accessToken: storage.getItem(AUTH_TOKEN_KEY),
    refreshToken: storage.getItem(AUTH_REFRESH_TOKEN_KEY),
    sessionMark: storage.getItem(AUTH_SESSION_MARK_KEY),
    mustChangePassword: storage.getItem(AUTH_MUST_CHANGE_PASSWORD_KEY) !== null,
  };
}

/**
 * Write a profile's session, recording the hub origin it belongs to when
 * `expectedOrigin` is given. A remote write without an origin stores a
 * legacy unbound record, which a bound read treats as empty.
 */
export function writeProfileSession(
  profileId: string | null,
  session: ProfileSession,
  storage: ProfileSessionStorage | null = defaultStorage(),
  expectedOrigin?: string | null,
): void {
  const normalized = normalizedSession(session);
  if (profileId !== null) {
    const key = remoteSessionKey(profileId);
    if (!storage) return;
    const origin = normalizeSessionOrigin(expectedOrigin);
    const record: StoredProfileSession = {
      version: 1,
      ...normalized,
      ...(origin !== null ? { origin } : {}),
    };
    storage.setItem(key, JSON.stringify(record));
    return;
  }
  if (!storage) return;
  writeNullable(storage, AUTH_TOKEN_KEY, normalized.accessToken);
  writeNullable(storage, AUTH_REFRESH_TOKEN_KEY, normalized.refreshToken);
  writeNullable(storage, AUTH_SESSION_MARK_KEY, normalized.sessionMark);
  writeNullable(
    storage,
    AUTH_MUST_CHANGE_PASSWORD_KEY,
    normalized.mustChangePassword ? "1" : null,
  );
}

export function isProfileSessionBoundaryEvent(
  profileId: string,
  event: Pick<StorageEvent, "key" | "oldValue" | "newValue">,
): boolean {
  if (event.key !== remoteSessionKey(profileId)) return false;
  const previous = storedSession(event.oldValue);
  const next = storedSession(event.newValue);
  return (
    previous.sessionMark !== next.sessionMark ||
    (previous.accessToken !== null && next.accessToken === null)
  );
}

export function clearProfileSession(
  profileId: string | null,
  storage: ProfileSessionStorage | null = defaultStorage(),
): void {
  if (profileId !== null) {
    const key = remoteSessionKey(profileId);
    storage?.removeItem(key);
    return;
  }
  if (!storage) return;
  for (const key of LOCAL_PROFILE_SESSION_KEYS) storage.removeItem(key);
}
