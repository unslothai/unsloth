// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth/session";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";
import { useEffect, useSyncExternalStore } from "react";
import {
  getThreadSkillsHandler,
  registerSkillsCatalogBridge,
  useSkillsSwitchStore,
} from "../stores/skills-switch-store";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import { SKILL_MENTION_PATTERN } from "./skill-tools";

export { SKILL_MENTION_PATTERN } from "./skill-tools";

export type SkillRecord = {
  name: string;
  description: string;
  source: "agents" | "claude" | "bundled";
  enabled: boolean;
  valid: boolean;
  shadowed: boolean;
  linked?: boolean;
  shadowed_by?: "agents" | "claude" | "bundled" | null;
  error?: string | null;
  license?: string | null;
  compatibility?: string | null;
  metadata?: Record<string, string> | null;
  allowed_tools?: string | null;
  user_invocable?: boolean | null;
  path?: string | null;
};

export type SkillDraft = {
  name: string;
  description: string;
  instructions: string;
};

export type SkillManifest = SkillRecord & { instructions: string };

export type SkillImportResult = {
  imported: SkillRecord[];
  failed: { name: string; error: string }[];
};

type SkillsSnapshot = {
  skills: readonly SkillRecord[];
  loading: boolean;
  initialized: boolean;
  error: string | null;
};

const EMPTY_SNAPSHOT: SkillsSnapshot = {
  skills: [],
  loading: false,
  initialized: false,
  error: null,
};
let snapshot = EMPTY_SNAPSHOT;
let baseSkills: readonly SkillRecord[] = [];
let threadSkillOverrides: Record<string, boolean> | null = null;
let requestGeneration = 0;
// increment only on sign-out so a prior account's response cannot be published.
let sessionEpoch = 0;
let lastFetchedAt = 0;
let pending: Promise<readonly SkillRecord[]> | null = null;
const listeners = new Set<() => void>();
const channel =
  typeof BroadcastChannel === "undefined"
    ? null
    : new BroadcastChannel("unsloth-agent-skills");

function publish(next: SkillsSnapshot): void {
  snapshot = next;
  for (const listener of listeners) listener();
}

/** An installation-wide edit that completes after a saved chat opened leaves that chat's switch alone. */
function setSwitchFromInstallationEdit(on: boolean | null): void {
  if (getThreadSkillsHandler?.()?.savedChatOwnsSwitch?.()) {
    useSkillsSwitchStore.setState({ globalOn: on });
    return;
  }
  useSkillsSwitchStore.getState().setOn(on);
}

export function applyThreadSkillOverrides(
  skills: readonly SkillRecord[],
  overrides: Record<string, boolean> | null,
): readonly SkillRecord[] {
  if (!overrides) return skills;
  let changed = false;
  const next = skills.map((skill) => {
    if (!skill.valid || skill.shadowed) return skill;
    if (!Object.prototype.hasOwnProperty.call(overrides, skill.name)) {
      return skill;
    }
    const overridden = overrides[skill.name];
    if (typeof overridden !== "boolean" || overridden === skill.enabled) {
      return skill;
    }
    changed = true;
    return { ...skill, enabled: overridden };
  });
  return changed ? next : skills;
}

function skillsEqual(
  a: readonly SkillRecord[],
  b: readonly SkillRecord[],
): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (
      a[i].name !== b[i].name ||
      a[i].source !== b[i].source ||
      a[i].enabled !== b[i].enabled ||
      a[i].valid !== b[i].valid ||
      a[i].shadowed !== b[i].shadowed
    ) {
      return false;
    }
  }
  return true;
}

export function getBaseSkills(): readonly SkillRecord[] {
  return baseSkills;
}

export function setThreadSkillOverrides(
  overrides: Record<string, boolean> | null,
): void {
  threadSkillOverrides = overrides ? { ...overrides } : null;
  const effective = applyThreadSkillOverrides(baseSkills, threadSkillOverrides);
  if (skillsEqual(effective, snapshot.skills)) return;
  publish({
    ...snapshot,
    skills: effective,
  });
}

registerSkillsCatalogBridge?.({
  getBaseSkills,
  isInitialized: () => snapshot.initialized,
  setThreadSkillOverrides,
  listSkills,
  invalidateContextUsage: () => {
    void refreshContextUsage({ invalidate: true });
  },
});

async function parseResponse<T>(response: Response): Promise<T> {
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(
      formatApiErrorBody(body) ?? `Request failed (${response.status})`,
    );
  }
  return body as T;
}

export function subscribeSkills(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function getSkillsSnapshot(): SkillsSnapshot {
  return snapshot;
}

export function listSkills(force = false): Promise<readonly SkillRecord[]> {
  if (pending && !force) return pending;
  const generation = ++requestGeneration;
  publish({ ...snapshot, loading: true, error: null });
  const request = authFetch("/api/skills")
    .then((response) => parseResponse<SkillRecord[]>(response))
    .then((skills) => {
      if (!Array.isArray(skills)) {
        throw new Error("Could not load skills.");
      }
      return skills;
    })
    .then((skills) => {
      if (generation === requestGeneration) {
        lastFetchedAt = Date.now();
        baseSkills = skills;
        publish({
          skills: applyThreadSkillOverrides(skills, threadSkillOverrides),
          loading: false,
          initialized: true,
          error: null,
        });
        getThreadSkillsHandler?.()?.onBaseSkillsUpdated?.(skills);
      }
      return skills;
    })
    .catch((error: unknown) => {
      if (generation === requestGeneration) {
        lastFetchedAt = Date.now();
        publish({
          ...snapshot,
          loading: false,
          initialized: true,
          error:
            error instanceof Error
              ? error.message
              : "Could not load skills.",
        });
      }
      throw error;
    })
    .finally(() => {
      if (pending === request) pending = null;
    });
  pending = request;
  return request;
}

// Pin an unset switch first, or unticking the last skill would read as Skills off.
function pinSkillsSwitch(): void {
  const { on, setOn } = useSkillsSwitchStore.getState();
  if (on !== null) {
    return;
  }
  setOn(
    snapshot.skills.some(
      (skill) => skill.valid && !skill.shadowed && skill.enabled,
    ),
  );
}

export async function setSkillEnabled(
  name: string,
  enabled: boolean,
): Promise<SkillRecord> {
  pinSkillsSwitch();
  const threadHandler = getThreadSkillsHandler?.() ?? null;
  if (threadHandler) {
    const scoped = await threadHandler.setSkillEnabled(name, enabled);
    if (scoped !== null) return scoped;
  }
  const response = await authFetch(
    `/api/skills/${encodeURIComponent(name)}/enabled`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled }),
    },
  );
  const updated = await parseResponse<SkillRecord>(response);
  requestGeneration += 1;
  baseSkills = baseSkills.map((skill) =>
    skill.name === updated.name && !skill.shadowed
      ? { ...skill, enabled: updated.enabled }
      : skill,
  );
  publish({
    skills: applyThreadSkillOverrides(baseSkills, threadSkillOverrides),
    loading: false,
    initialized: true,
    error: null,
  });
  channel?.postMessage("changed");
  void refreshContextUsage({ invalidate: true });
  if (updated.enabled) {
    setSwitchFromInstallationEdit(true);
  }
  return updated;
}

/** set every skill state; null restores fresh-install defaults. */
export async function setAllSkillsEnabled(
  enabled: boolean | null,
): Promise<readonly SkillRecord[]> {
  pinSkillsSwitch();
  const threadHandler = getThreadSkillsHandler?.() ?? null;
  if (threadHandler) {
    const scoped = await threadHandler.setAllSkillsEnabled(enabled);
    if (scoped !== null) return scoped;
  }
  const epoch = sessionEpoch;
  const response = await authFetch("/api/skills", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
  const skills = await parseResponse<SkillRecord[]>(response);
  if (epoch !== sessionEpoch) return skills;
  // invalidate older reads before publishing the server's post-change list.
  requestGeneration += 1;
  lastFetchedAt = Date.now();
  baseSkills = skills;
  publish({
    skills: applyThreadSkillOverrides(skills, threadSkillOverrides),
    loading: false,
    initialized: true,
    error: null,
  });
  channel?.postMessage("changed");
  void refreshContextUsage({ invalidate: true });
  // Reset to defaults (null) unsets it again.
  if (enabled !== false) {
    setSwitchFromInstallationEdit(enabled);
  }
  return skills;
}

export const SKILL_NAME_PATTERN = /^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$/;

export function isValidSkillName(name: string): boolean {
  return SKILL_NAME_PATTERN.test(name) && !name.includes("--");
}

async function skillsMutated(): Promise<void> {
  channel?.postMessage("changed");
  void refreshContextUsage({ invalidate: true });
  await listSkills(true).catch(() => undefined);
}

export async function createSkill(draft: SkillDraft): Promise<SkillRecord> {
  const response = await authFetch("/api/skills", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(draft),
  });
  const created = await parseResponse<SkillRecord>(response);
  await skillsMutated();
  return created;
}

export async function getSkillManifest(name: string): Promise<SkillManifest> {
  const response = await authFetch(`/api/skills/${encodeURIComponent(name)}`);
  return parseResponse<SkillManifest>(response);
}

export async function updateSkill(
  name: string,
  draft: Omit<SkillDraft, "name">,
): Promise<SkillRecord> {
  const response = await authFetch(`/api/skills/${encodeURIComponent(name)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(draft),
  });
  const updated = await parseResponse<SkillRecord>(response);
  await skillsMutated();
  return updated;
}

export async function deleteSkill(name: string): Promise<void> {
  pinSkillsSwitch();
  const response = await authFetch(`/api/skills/${encodeURIComponent(name)}`, {
    method: "DELETE",
  });
  await parseResponse<unknown>(response);
  await skillsMutated();
}

export async function importSkills(file: File): Promise<SkillImportResult> {
  const form = new FormData();
  form.append("file", file);
  // No Content-Type: the browser sets the multipart boundary.
  const response = await authFetch("/api/skills/import", {
    method: "POST",
    body: form,
  });
  const result = await parseResponse<SkillImportResult>(response);
  await skillsMutated();
  return result;
}

export async function exportSkill(name: string): Promise<Blob> {
  const response = await authFetch(
    `/api/skills/${encodeURIComponent(name)}/export`,
  );
  if (!response.ok) await parseResponse<unknown>(response);
  return response.blob();
}

// authFetch has no deadline, so a hung /api/skills must not stall the send.
const SETTLE_TIMEOUT_MS = 3000;

// Finish any in-flight fetch and re-read when the text names an unknown skill (pasted @mentions never refreshed).
export async function settleSkillsForText(text: string): Promise<void> {
  const deadline = new Promise<void>((resolve) =>
    setTimeout(resolve, SETTLE_TIMEOUT_MS),
  );
  if (pending) await Promise.race([pending.catch(() => undefined), deadline]);
  // Usable entries only: an invalid, shadowed or disabled one may have been fixed since.
  const known = new Set(
    snapshot.skills
      .filter((skill) => skill.valid && !skill.shadowed && skill.enabled)
      .map((skill) => skill.name),
  );
  let stale = !snapshot.initialized;
  for (const match of text.matchAll(SKILL_MENTION_PATTERN)) {
    const name = match[2] ?? "";
    if (!known.has(name)) {
      stale = true;
      break;
    }
  }
  if (stale) {
    await Promise.race([listSkills(true).catch(() => undefined), deadline]);
  }
}

// Skills are edited while Studio is open, so the dialog and @ re-read; throttled to one request per burst.
export function refreshSkillsCatalog(maxAgeMs = 1500): void {
  if (pending || Date.now() - lastFetchedAt < maxAgeMs) return;
  void listSkills(true).catch(() => undefined);
}

export function useSkillsCatalog(): SkillsSnapshot {
  const value = useSyncExternalStore(
    subscribeSkills,
    getSkillsSnapshot,
    () => EMPTY_SNAPSHOT,
  );
  useEffect(() => {
    if (!value.initialized && !value.loading)
      void listSkills().catch(() => undefined);
  }, [value.initialized, value.loading]);
  return value;
}

// The snapshot is module state, so a sign-out must drop it or the next account inherits it.
if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    sessionEpoch += 1;
    requestGeneration += 1;
    pending = null;
    lastFetchedAt = 0;
    baseSkills = [];
    threadSkillOverrides = null;
    publish(EMPTY_SNAPSHOT);
  });
}

channel?.addEventListener("message", () => {
  void listSkills(true).catch(() => undefined);
  void refreshContextUsage({ invalidate: true });
});
