// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: reject empty and duplicate profile IDs before saving records.

import { normalizeHubUrl } from "../../lib/api-target.ts";

export const CONNECTION_PROFILES_STORAGE_KEY = "unsloth_connection_profiles";
/** One desktop event name for every path that changes the active profile. */
export const CONNECTION_PROFILE_SELECTED_EVENT =
  "unsloth:connection-profile-selected";

export interface ConnectionProfile {
  id: string;
  name: string;
  hubUrl: string;
  /**
   * The hub's install identity (`studio_root_id`), pinned when the profile is
   * added or first verified. A later connect that reports a different identity
   * is refused: the URL alone does not prove the same install is behind it, and
   * the profile's saved session must not carry over to a reinstalled hub or a
   * repointed tunnel. Absent on profiles stored before pinning existed; those
   * pin on their next verified connect.
   */
  hubId?: string;
}

export interface ConnectionProfileState {
  profiles: ConnectionProfile[];
  selectedProfileId: string | null;
}

type StoredConnectionProfiles = ConnectionProfileState & { version: 1 };

function localDefault(): ConnectionProfileState {
  return { profiles: [], selectedProfileId: null };
}

function writeConnectionProfiles(state: ConnectionProfileState): void {
  const record: StoredConnectionProfiles = { version: 1, ...state };
  try {
    globalThis.localStorage?.setItem(
      CONNECTION_PROFILES_STORAGE_KEY,
      JSON.stringify(record),
    );
  } catch {
    // Storage can be unavailable in private or restricted webviews.
  }
}

function connectionProfileFrom(value: unknown): ConnectionProfile | null {
  if (!value || typeof value !== "object") {
    return null;
  }
  const profile = value as Record<string, unknown>;
  if (
    typeof profile.id !== "string" ||
    !profile.id.trim() ||
    typeof profile.name !== "string" ||
    typeof profile.hubUrl !== "string"
  ) {
    return null;
  }
  try {
    return {
      id: profile.id,
      name: profile.name,
      hubUrl: normalizeHubUrl(profile.hubUrl),
      ...(typeof profile.hubId === "string" && profile.hubId.trim()
        ? { hubId: profile.hubId }
        : {}),
    };
  } catch {
    return null;
  }
}

export function loadConnectionProfiles(): ConnectionProfileState {
  try {
    const raw = globalThis.localStorage?.getItem(
      CONNECTION_PROFILES_STORAGE_KEY,
    );
    if (!raw) {
      return localDefault();
    }
    const record: unknown = JSON.parse(raw);
    if (!record || typeof record !== "object") {
      return localDefault();
    }
    const candidate = record as Record<string, unknown>;
    if (candidate.version !== 1 || !Array.isArray(candidate.profiles)) {
      return localDefault();
    }

    const profiles: ConnectionProfile[] = [];
    const ids = new Set<string>();
    for (const value of candidate.profiles) {
      const profile = connectionProfileFrom(value);
      // A malformed stored profile must not prevent local startup.
      if (!profile || ids.has(profile.id)) {
        continue;
      }
      profiles.push(profile);
      ids.add(profile.id);
    }
    const selectedProfileId =
      typeof candidate.selectedProfileId === "string" &&
      ids.has(candidate.selectedProfileId)
        ? candidate.selectedProfileId
        : null;
    return { profiles, selectedProfileId };
  } catch {
    return localDefault();
  }
}

export function saveConnectionProfiles(profiles: ConnectionProfile[]): void {
  const normalized = profiles.map((profile) => ({
    id: profile.id,
    name: profile.name,
    hubUrl: normalizeHubUrl(profile.hubUrl),
    ...(profile.hubId ? { hubId: profile.hubId } : {}),
  }));
  const ids = new Set<string>();
  for (const profile of normalized) {
    if (!profile.id.trim()) {
      throw new Error("A connection profile ID must not be empty.");
    }
    if (ids.has(profile.id)) {
      throw new Error(`Duplicate connection profile ID: ${profile.id}`);
    }
    ids.add(profile.id);
  }
  const current = loadConnectionProfiles();
  const selectedProfileId = normalized.some(
    (profile) => profile.id === current.selectedProfileId,
  )
    ? current.selectedProfileId
    : null;
  writeConnectionProfiles({ profiles: normalized, selectedProfileId });
}

export function selectConnectionProfile(profileId: string | null): void {
  const current = loadConnectionProfiles();
  if (
    profileId !== null &&
    !current.profiles.some((profile) => profile.id === profileId)
  ) {
    throw new Error(`Unknown connection profile: ${profileId}`);
  }
  writeConnectionProfiles({ ...current, selectedProfileId: profileId });
}

/** Announce a verified profile to the desktop hook that owns the live target switch. */
export function announceConnectionProfileSelection(
  profileId: string | null,
): void {
  if (typeof window === "undefined" || typeof window.dispatchEvent !== "function") {
    return;
  }
  window.dispatchEvent(
    new CustomEvent(CONNECTION_PROFILE_SELECTED_EVENT, {
      detail: { profileId },
    }),
  );
}

/** Persist and announce the explicit local fallback used by remote sign-in surfaces. */
export function requestLocalConnection(): void {
  try {
    selectConnectionProfile(null);
  } catch {
    // A stale selection must not block the explicit local action.
  }
  announceConnectionProfileSelection(null);
}
