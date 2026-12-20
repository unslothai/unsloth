// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { getApiTarget, isTauri } from "@/lib/api-base";
import {
  needsTrustedTransportWarning,
  normalizeHubUrl,
  type ApiTarget,
} from "@/lib/api-target";
import {
  announceConnectionProfileSelection,
  CONNECTION_PROFILE_SELECTED_EVENT,
  loadConnectionProfiles,
  saveConnectionProfiles,
  selectConnectionProfile,
  verifyStudioHub,
  type ConnectionProfile,
} from "@/features/auth";
// eslint-disable-next-line no-restricted-imports -- Leaf storage module; the auth barrel cycles here.
import { clearProfileSession } from "@/features/auth/profile-sessions";
import { clearProfileAccountState } from "@/lib/account-transition";
import { useCallback, useState } from "react";

/** Settings tells the backend which stored profile should become active. */
export { CONNECTION_PROFILE_SELECTED_EVENT };

export interface ConnectionProfileState {
  profiles: ConnectionProfile[];
  selectedProfileId: string | null;
}

export interface ConnectionProfilesControllerDeps {
  verifyHub: (hubUrl: string) => Promise<unknown>;
  verifiedStoredHubUrls: (
    profiles: readonly ConnectionProfile[],
  ) => Promise<string[]>;
  syncHubOrigins: (hubUrls: string[]) => Promise<{ reloadRequired: boolean }>;
  relaunch: () => Promise<void>;
  persistProfiles: (profiles: ConnectionProfile[]) => void;
  persistSelection: (profileId: string | null) => void;
  announceSelection: (profileId: string | null) => void;
  /** Retire the removed profile's stored session (tokens, refresh, mark). */
  clearProfileSession: (profileId: string) => void;
  /** Retire the removed profile's remembered account marker and preference snapshots. */
  clearProfileAccountState: (profileId: string) => void | Promise<void>;
  createProfileId: () => string;
  /** Explicit confirmation for a non-loopback plain-HTTP hub. */
  confirmInsecureHub: (hubUrl: string) => Promise<boolean>;
}

export interface ConnectionProfilesController {
  getState: () => ConnectionProfileState;
  addHub: (input: { name: string; hubUrl: string }) => Promise<boolean>;
  selectHub: (profileId: string) => Promise<boolean>;
  renameHub: (profileId: string, name: string) => void;
  removeHub: (profileId: string) => Promise<void>;
  useLocal: () => void;
}

function copyProfiles(profiles: readonly ConnectionProfile[]): ConnectionProfile[] {
  return profiles.map((profile) => ({ ...profile }));
}

function requireName(name: string): string {
  const trimmed = name.trim();
  if (!trimmed) throw new Error("A connection profile needs a name.");
  return trimmed;
}

/** The install identity a verification reported, when it reported one. */
function verifiedHubIdOf(verified: unknown): string | null {
  if (!verified || typeof verified !== "object") return null;
  const id = (verified as { studioRootId?: unknown }).studioRootId;
  return typeof id === "string" && id.trim() ? id : null;
}

/**
 * Refuse a hub whose install identity is not the one this profile pinned.
 * The saved session belongs to the install that was paired, not to whatever
 * now answers at the URL — a reinstall or a repointed tunnel must surface
 * here, never silently inherit the profile's tokens.
 */
function assertPinnedHubIdentity(profile: ConnectionProfile, verified: unknown): string | null {
  const hubId = verifiedHubIdOf(verified);
  if (profile.hubId && hubId !== profile.hubId) {
    // Also when the verification reports no identity at all: a pinned
    // profile is trusted only on a matching identity (fail closed, like the
    // mirror syncs).
    throw new Error(
      `The hub at ${profile.hubUrl} is not the install this profile was paired with (its identity changed). Remove the profile and add the hub again to trust the new install.`,
    );
  }
  return hubId;
}

export const INSECURE_HUB_CONFIRM_MESSAGE =
  "This hub uses plain HTTP to a non-loopback address, so your password and session token cross the network unencrypted. Continue only over a trusted private transport such as Tailscale or a VPN.";

async function confirmHubTransport(
  hubUrl: string,
  deps: ConnectionProfilesControllerDeps,
): Promise<boolean> {
  if (!needsTrustedTransportWarning(hubUrl)) return true;
  return deps.confirmInsecureHub(hubUrl);
}

/**
 * All profile mutations that can change the active target live here, so every path
 * verifies the hub and synchronizes its public origin before it can be selected.
 */
export function createConnectionProfilesController(
  initial: ConnectionProfileState,
  deps: ConnectionProfilesControllerDeps,
): ConnectionProfilesController {
  let state: ConnectionProfileState = {
    profiles: copyProfiles(initial.profiles),
    selectedProfileId: initial.selectedProfileId,
  };

  const getState = (): ConnectionProfileState => ({
    profiles: copyProfiles(state.profiles),
    selectedProfileId: state.selectedProfileId,
  });

  async function addHub(input: { name: string; hubUrl: string }): Promise<boolean> {
    const hubUrl = normalizeHubUrl(input.hubUrl);
    const name = requireName(input.name);
    if (!(await confirmHubTransport(hubUrl, deps))) return false;
    const verified = await deps.verifyHub(hubUrl);
    const hubId = verifiedHubIdOf(verified);
    if (!hubId) {
      // Pairing exists to pin an identity; a hub that reports none (the
      // verifiers normally reject this first) cannot be paired.
      throw new Error(
        "The hub did not report an install identity, so it cannot be paired.",
      );
    }
    // Only verified, user-selected public origins reach the native CSP mirror, and every
    // previously verified hub stays in it so another profile remains selectable after restart.
    const storedOrigins = await deps.verifiedStoredHubUrls(state.profiles);
    const sync = await deps.syncHubOrigins([...storedOrigins, hubUrl]);
    const profile: ConnectionProfile = {
      id: deps.createProfileId(),
      name,
      hubUrl,
      // Pin the install identity at pairing; later connects must match it.
      hubId,
    };
    const profiles = [...state.profiles, profile];
    deps.persistProfiles(profiles);
    deps.persistSelection(profile.id);
    state = { profiles, selectedProfileId: profile.id };
    if (sync.reloadRequired) {
      // Selecting before the relaunch keeps the choice across the new native process.
      await deps.relaunch();
      return false;
    }
    deps.announceSelection(profile.id);
    return true;
  }

  async function selectHub(profileId: string): Promise<boolean> {
    const profile = state.profiles.find((candidate) => candidate.id === profileId);
    if (!profile) throw new Error(`Unknown connection profile: ${profileId}`);
    if (state.selectedProfileId === profile.id) return false;
    if (!(await confirmHubTransport(profile.hubUrl, deps))) return false;
    let verified: unknown;
    try {
      verified = await deps.verifyHub(profile.hubUrl);
    } catch (cause) {
      // An identity refusal from the verifier (a healthy Studio backend with
      // no install identity) retires the paired session like the hook paths
      // do; transport failures keep it.
      if (
        typeof cause === "object" &&
        cause !== null &&
        (cause as { code?: unknown }).code === "hub-identity-missing"
      ) {
        deps.clearProfileSession(profile.id);
      }
      throw cause;
    }
    const hubId = assertPinnedHubIdentity(profile, verified);
    if (!profile.hubId && hubId) {
      // A profile stored before pinning existed pins on this verified select.
      const pinned = { ...profile, hubId };
      const profiles = state.profiles.map((candidate) =>
        candidate.id === profile.id ? pinned : candidate,
      );
      deps.persistProfiles(profiles);
      state = { ...state, profiles };
    }
    const storedOrigins = await deps.verifiedStoredHubUrls(
      state.profiles.filter((candidate) => candidate.id !== profile.id),
    );
    const sync = await deps.syncHubOrigins([...storedOrigins, profile.hubUrl]);
    deps.persistSelection(profile.id);
    state = { ...state, selectedProfileId: profile.id };
    if (sync.reloadRequired) {
      await deps.relaunch();
      return false;
    }
    deps.announceSelection(profile.id);
    return true;
  }

  function renameHub(profileId: string, name: string): void {
    const trimmed = requireName(name);
    const profiles = state.profiles.map((profile) =>
      profile.id === profileId ? { ...profile, name: trimmed } : profile,
    );
    deps.persistProfiles(profiles);
    state = { ...state, profiles };
  }

  async function removeHub(profileId: string): Promise<void> {
    const removed = state.profiles.find((profile) => profile.id === profileId);
    if (!removed) return;
    const profiles = state.profiles.filter((profile) => profile.id !== profileId);
    const wasSelected = state.selectedProfileId === profileId;
    // Retire the session and account state first, so the removed hub's
    // tokens cannot be used after removal even if the mirror sync fails.
    deps.clearProfileSession(profileId);
    await deps.clearProfileAccountState(profileId);
    deps.persistProfiles(profiles);
    state = {
      profiles,
      selectedProfileId: wasSelected ? null : state.selectedProfileId,
    };
    // Re-sync the native mirror with the remaining verified origins, best
    // effort and before announcing local (which reloads the app). A removed
    // hub must not force a relaunch: if the sync says one is required, the
    // next launch drops the origin anyway, so reloadRequired is ignored here.
    try {
      const storedOrigins = await deps.verifiedStoredHubUrls(profiles);
      await deps.syncHubOrigins(storedOrigins);
    } catch {
      // Best effort; the removal above already stands.
    }
    if (wasSelected) {
      deps.persistSelection(null);
      deps.announceSelection(null);
    }
  }

  function useLocal(): void {
    if (state.selectedProfileId === null) return;
    deps.persistSelection(null);
    state = { ...state, selectedProfileId: null };
    deps.announceSelection(null);
  }

  return { getState, addHub, selectHub, renameHub, removeHub, useLocal };
}

function announceProfileSelection(profileId: string | null): void {
  announceConnectionProfileSelection(profileId);
}

async function verifyHubForProfile(hubUrl: string): Promise<unknown> {
  if (!isTauri) return verifyStudioHub(hubUrl);
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke("verify_remote_hub", { baseUrl: hubUrl });
}

/** Verifies each stored hub; a hub that fails now — or answers with a different
 * install identity than the profile pinned — is simply left out of the mirror. */
async function verifiedStoredHubUrls(
  profiles: readonly ConnectionProfile[],
): Promise<string[]> {
  const results = await Promise.all(
    profiles.map(async (profile) => {
      try {
        const verified = await verifyHubForProfile(profile.hubUrl);
        if (profile.hubId && verifiedHubIdOf(verified) !== profile.hubId) {
          return null;
        }
        return profile.hubUrl;
      } catch {
        return null;
      }
    }),
  );
  return results.filter((hubUrl): hubUrl is string => hubUrl !== null);
}

async function syncRemoteHubOrigins(
  hubUrls: string[],
): Promise<{ reloadRequired: boolean }> {
  if (!isTauri) return { reloadRequired: false };
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<{ reloadRequired: boolean }>("sync_remote_profiles", { hubUrls });
}

async function relaunchForOriginChange(): Promise<void> {
  const { invoke } = await import("@tauri-apps/api/core");
  try {
    await invoke("mark_in_app_relaunch");
    const { relaunch } = await import("@tauri-apps/plugin-process");
    await relaunch();
  } catch (cause) {
    // The marker must not survive a relaunch that never happened: the next start
    // would otherwise consume it as an unrelated relaunch.
    try {
      await invoke("clear_in_app_relaunch");
    } catch {
      // Best effort; never mask the relaunch failure.
    }
    throw cause;
  }
}

function defaultControllerDeps(): ConnectionProfilesControllerDeps {
  return {
    verifyHub: verifyHubForProfile,
    verifiedStoredHubUrls,
    syncHubOrigins: syncRemoteHubOrigins,
    relaunch: relaunchForOriginChange,
    persistProfiles: saveConnectionProfiles,
    persistSelection: selectConnectionProfile,
    announceSelection: announceProfileSelection,
    clearProfileSession: (profileId) => clearProfileSession(profileId),
    clearProfileAccountState: (profileId) => clearProfileAccountState(profileId),
    createProfileId: () => {
      const cryptoApi = globalThis.crypto;
      if (cryptoApi?.randomUUID) return cryptoApi.randomUUID();
      return `hub-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
    },
    confirmInsecureHub: async () => {
      if (typeof window === "undefined" || typeof window.confirm !== "function") {
        return false;
      }
      return window.confirm(INSECURE_HUB_CONFIRM_MESSAGE);
    },
  };
}

/** What the panel calls the active connection: a saved hub or this computer. */
export function connectionTargetSummary(
  state: ConnectionProfileState,
  target?: ApiTarget,
): { label: string; detail: string } {
  const selected = state.profiles.find(
    (profile) => profile.id === state.selectedProfileId,
  );
  if (selected) return { label: selected.name, detail: selected.hubUrl };
  if (target?.kind === "remote") {
    return { label: "Remote hub", detail: target.baseUrl };
  }
  return { label: "This computer", detail: "Local mode" };
}

interface ConnectionProfilesPanelViewProps {
  state: ConnectionProfileState;
  activeTarget: ApiTarget;
  busy: boolean;
  error: string | null;
  addName: string;
  addUrl: string;
  editingProfileId: string | null;
  renameDraft: string;
  onAddNameChange: (value: string) => void;
  onAddUrlChange: (value: string) => void;
  onAdd: () => void;
  onSelect: (profileId: string) => void;
  onUseLocal: () => void;
  onStartRename: (profileId: string) => void;
  onRenameDraftChange: (value: string) => void;
  onCommitRename: () => void;
  onCancelRename: () => void;
  onRemove: (profileId: string) => void;
}

export function ConnectionProfilesPanelView({
  state,
  activeTarget,
  busy,
  error,
  addName,
  addUrl,
  editingProfileId,
  renameDraft,
  onAddNameChange,
  onAddUrlChange,
  onAdd,
  onSelect,
  onUseLocal,
  onStartRename,
  onRenameDraftChange,
  onCommitRename,
  onCancelRename,
  onRemove,
}: ConnectionProfilesPanelViewProps) {
  const summary = connectionTargetSummary(state, activeTarget);
  const insecureDraft = needsTrustedTransportWarning(addUrl);
  return (
    <section className="flex flex-col gap-3 py-3" data-settings-section="connection-profiles">
      <div className="flex flex-col gap-1">
        <h2 className="text-sm font-medium text-foreground">Connection profiles</h2>
        <p className="text-xs text-muted-foreground leading-snug">
          Pair this desktop app with a Studio hub you trust. The hub runs the chat;
          this app stays a plain model chat client.
        </p>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-muted px-3 py-2">
        <div className="flex min-w-0 flex-col">
          <span className="text-xs text-muted-foreground">Active target</span>
          <span className="truncate text-sm font-medium text-foreground">
            {summary.label}
          </span>
          <span className="truncate text-xs text-muted-foreground">
            {summary.detail}
          </span>
        </div>
        {state.selectedProfileId !== null ? (
          <Button variant="muted" size="sm" onClick={onUseLocal} disabled={busy}>
            Use local mode
          </Button>
        ) : null}
      </div>

      {state.profiles.length > 0 ? (
        <ul className="flex flex-col gap-2">
          {state.profiles.map((profile) => (
            <li
              key={profile.id}
              className="flex flex-wrap items-center gap-2 rounded-lg border border-border/60 px-3 py-2"
            >
              <div className="flex min-w-0 flex-1 flex-col">
                <span className="truncate text-sm font-medium text-foreground">
                  {profile.name}
                </span>
                <span className="truncate text-xs text-muted-foreground">
                  {profile.hubUrl}
                </span>
                {needsTrustedTransportWarning(profile.hubUrl) ? (
                  <span className="w-fit rounded bg-amber-500/15 px-1.5 py-0.5 text-[11px] font-medium text-amber-700 dark:text-amber-400">
                    Plain HTTP · trusted transport required
                  </span>
                ) : null}
              </div>
              {editingProfileId === profile.id ? (
                <div className="flex items-center gap-2">
                  <Input
                    aria-label={`Rename ${profile.name}`}
                    value={renameDraft}
                    onChange={(event) => onRenameDraftChange(event.target.value)}
                  />
                  <Button variant="dark" size="sm" onClick={onCommitRename} disabled={busy}>
                    Save name
                  </Button>
                  <Button variant="muted" size="sm" onClick={onCancelRename} disabled={busy}>
                    Cancel
                  </Button>
                </div>
              ) : (
                <div className="flex items-center gap-2">
                  <Button
                    variant="muted"
                    size="sm"
                    onClick={() => onSelect(profile.id)}
                    disabled={busy || state.selectedProfileId === profile.id}
                  >
                    Select
                  </Button>
                  <Button
                    variant="muted"
                    size="sm"
                    onClick={() => onStartRename(profile.id)}
                    disabled={busy}
                  >
                    Rename
                  </Button>
                  <Button
                    variant="muted"
                    size="sm"
                    onClick={() => onRemove(profile.id)}
                    disabled={busy}
                  >
                    Remove
                  </Button>
                </div>
              )}
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-xs text-muted-foreground">
          No hubs yet. This app starts on the local Studio.
        </p>
      )}

      <div className="flex flex-col gap-2">
        <div className="flex flex-col gap-1">
          <Label htmlFor="connection-profile-name">Hub name</Label>
          <Input
            id="connection-profile-name"
            value={addName}
            onChange={(event) => onAddNameChange(event.target.value)}
            placeholder="Office"
          />
        </div>
        <div className="flex flex-col gap-1">
          <Label htmlFor="connection-profile-url">Hub URL</Label>
          <Input
            id="connection-profile-url"
            type="url"
            value={addUrl}
            onChange={(event) => onAddUrlChange(event.target.value)}
            placeholder="https://studio.example.com"
          />
          {insecureDraft ? (
            <p className="text-xs text-amber-700 dark:text-amber-400" role="note">
              Plain HTTP to a non-loopback address sends your password and session
              unencrypted. Use a trusted private transport such as Tailscale or a
              VPN; you will be asked to confirm.
            </p>
          ) : null}
        </div>
        <div>
          <Button variant="dark" size="sm" onClick={onAdd} disabled={busy}>
            Add hub
          </Button>
        </div>
      </div>

      {error ? (
        <p className="text-xs text-destructive" role="alert">
          {error}
        </p>
      ) : null}
    </section>
  );
}

export function ConnectionProfilesPanel({
  controller,
}: {
  controller?: ConnectionProfilesController;
} = {}) {
  const [active] = useState<ConnectionProfilesController>(() =>
    controller ??
    createConnectionProfilesController(
      loadConnectionProfiles(),
      defaultControllerDeps(),
    ),
  );
  const [state, setState] = useState<ConnectionProfileState>(() => active.getState());
  const [activeTarget] = useState<ApiTarget>(() => getApiTarget());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [addName, setAddName] = useState("");
  const [addUrl, setAddUrl] = useState("");
  const [editingProfileId, setEditingProfileId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");

  const run = useCallback(
    (action: () => unknown | Promise<unknown>) => {
      void (async () => {
        setBusy(true);
        setError(null);
        try {
          await action();
          setState(active.getState());
        } catch (cause) {
          setError(cause instanceof Error ? cause.message : String(cause));
        } finally {
          setBusy(false);
        }
      })();
    },
    [active],
  );

  const startRename = useCallback(
    (profileId: string) => {
      const profile = active.getState().profiles.find((item) => item.id === profileId);
      if (!profile) return;
      setEditingProfileId(profileId);
      setRenameDraft(profile.name);
    },
    [active],
  );

  return (
    <ConnectionProfilesPanelView
      state={state}
      activeTarget={activeTarget}
      busy={busy}
      error={error}
      addName={addName}
      addUrl={addUrl}
      editingProfileId={editingProfileId}
      renameDraft={renameDraft}
      onAddNameChange={setAddName}
      onAddUrlChange={setAddUrl}
      onAdd={() =>
        run(async () => {
          const added = await active.addHub({ name: addName, hubUrl: addUrl });
          if (added) {
            setAddName("");
            setAddUrl("");
          }
        })
      }
      onSelect={(profileId) => run(() => active.selectHub(profileId))}
      onUseLocal={() => run(() => active.useLocal())}
      onStartRename={startRename}
      onRenameDraftChange={setRenameDraft}
      onCommitRename={() =>
        run(() => {
          if (editingProfileId === null) return;
          active.renameHub(editingProfileId, renameDraft);
          setEditingProfileId(null);
        })
      }
      onCancelRename={() => {
        setEditingProfileId(null);
        setRenameDraft("");
      }}
      onRemove={(profileId) => {
        if (editingProfileId === profileId) setEditingProfileId(null);
        run(() => active.removeHub(profileId));
      }}
    />
  );
}
