// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth/session";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";
import { useEffect, useSyncExternalStore } from "react";
import { useSkillsSwitchStore } from "../stores/skills-switch-store";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import { noteRecentSkills } from "./recent-skills";
import { SKILL_MENTION_PATTERN } from "./skill-tools";

export { SKILL_MENTION_PATTERN } from "./skill-tools";

export type SkillRecord = {
  name: string;
  description: string;
  source: "project" | "agents" | "claude" | "bundled";
  enabled: boolean;
  valid: boolean;
  shadowed: boolean;
  linked?: boolean;
  shadowed_by?: "project" | "agents" | "claude" | "bundled" | null;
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

export type SkillManifest = SkillRecord & { instructions: string; markdown: string };

export type SkillImportResult = {
  imported: SkillRecord[];
  failed: { name: string; error: string }[];
};

export type SkillPreview = {
  name: string;
  description: string;
  files: number;
  scripts: number;
  exists: boolean;
  error: string | null;
};

export type SkillImportSource = File | string;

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
        publish({ skills, loading: false, initialized: true, error: null });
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

export async function fetchProjectSkills(projectId: string): Promise<readonly SkillRecord[]> {
  const response = await authFetch(`/api/skills?project_id=${encodeURIComponent(projectId)}`);
  return parseResponse<SkillRecord[]>(response);
}

export async function fetchFolderSkills(
  projectId: string,
): Promise<{ folder: string | null; skills: SkillRecord[] }> {
  const response = await authFetch(`/api/skills/projects/${encodeURIComponent(projectId)}/folder`);
  return parseResponse(response);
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

// Sends wait on these, or a mention picked just before sending could go out still disabled.
const enabling = new Set<Promise<SkillRecord>>();

export async function setSkillEnabled(
  name: string,
  enabled: boolean,
): Promise<SkillRecord> {
  pinSkillsSwitch();
  const run = putSkillEnabled(name, enabled);
  enabling.add(run);
  void run.then(
    () => enabling.delete(run),
    () => enabling.delete(run),
  );
  return run;
}

export async function putSkillEnabled(
  name: string,
  enabled: boolean,
  projectId?: string,
): Promise<SkillRecord> {
  const response = await authFetch(
    `/api/skills/${encodeURIComponent(name)}/enabled${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled }),
    },
  );
  const updated = await parseResponse<SkillRecord>(response);
  if (projectId) return updated;
  requestGeneration += 1;
  publish({
    skills: snapshot.skills.map((skill) =>
      skill.name === updated.name && !skill.shadowed
        ? { ...skill, enabled: updated.enabled }
        : skill,
    ),
    loading: false,
    initialized: true,
    error: null,
  });
  channel?.postMessage("changed");
  void refreshContextUsage({ invalidate: true });
  if (updated.enabled) {
    useSkillsSwitchStore.getState().setOn(true);
  }
  return updated;
}

/** set every skill state; null restores fresh-install defaults. */
export async function setAllSkillsEnabled(
  enabled: boolean | null,
): Promise<readonly SkillRecord[]> {
  pinSkillsSwitch();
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
  publish({ skills, loading: false, initialized: true, error: null });
  channel?.postMessage("changed");
  void refreshContextUsage({ invalidate: true });
  // Reset to defaults (null) unsets it again.
  if (enabled !== false) {
    useSkillsSwitchStore.getState().setOn(enabled);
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
  noteRecentSkills([created.name]);
  await skillsMutated();
  return created;
}

export async function getSkillManifest(name: string, projectId: string | null = null): Promise<SkillManifest> {
  const response = await authFetch(
    `/api/skills/${encodeURIComponent(name)}${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`,
  );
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

export async function deleteSkill(name: string, broken = false): Promise<void> {
  pinSkillsSwitch();
  const response = await authFetch(`/api/skills/${encodeURIComponent(name)}${broken ? "?broken=true" : ""}`, {
    method: "DELETE",
  });
  await parseResponse<unknown>(response);
  await skillsMutated();
}

async function postSkillImport<T>(
  source: SkillImportSource,
  options: { names?: readonly string[]; replace?: boolean; preview?: boolean },
): Promise<T> {
  if (typeof source === "string") {
    const response = await authFetch("/api/skills/import/link", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: source, ...options }),
    });
    return parseResponse<T>(response);
  }
  return postSkillFile<T>(source, options);
}

async function postSkillFile<T>(
  file: File,
  options: { names?: readonly string[]; replace?: boolean; preview?: boolean },
): Promise<T> {
  const form = new FormData();
  form.append("file", file);
  for (const name of options.names ?? []) form.append("names", name);
  if (options.replace) form.append("replace", "true");
  if (options.preview) form.append("preview", "true");
  // No Content-Type: the browser sets the multipart boundary.
  const response = await authFetch("/api/skills/import", {
    method: "POST",
    body: form,
  });
  return parseResponse<T>(response);
}

export async function previewSkills(source: SkillImportSource): Promise<SkillPreview[]> {
  return (await postSkillImport<{ found: SkillPreview[] }>(source, { preview: true })).found;
}

export async function importSkills(
  source: SkillImportSource,
  names?: readonly string[],
  replace = false,
): Promise<SkillImportResult> {
  const result = await postSkillImport<SkillImportResult>(source, { names, replace });
  await skillsMutated();
  return result;
}

export async function getSkillSource(name: string): Promise<{ content: string; path: string }> {
  const response = await authFetch(`/api/skills/${encodeURIComponent(name)}/source`);
  return parseResponse(response);
}

export async function saveSkillSource(name: string, content: string): Promise<SkillRecord> {
  const response = await authFetch(`/api/skills/${encodeURIComponent(name)}/source`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content }),
  });
  const saved = await parseResponse<SkillRecord>(response);
  await skillsMutated();
  return saved;
}

export async function showSkillFile(name: string, action: "open" | "reveal"): Promise<void> {
  const response = await authFetch(`/api/skills/${encodeURIComponent(name)}/${action}`, { method: "POST" });
  if (!response.ok) await parseResponse<unknown>(response);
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
  noteRecentSkills(Array.from(text.matchAll(SKILL_MENTION_PATTERN), (match) => match[2] ?? "").filter(Boolean).reverse());
  const deadline = new Promise<void>((resolve) =>
    setTimeout(resolve, SETTLE_TIMEOUT_MS),
  );
  if (enabling.size > 0) await Promise.race([Promise.allSettled([...enabling]), deadline]);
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
    publish(EMPTY_SNAPSHOT);
  });
}

channel?.addEventListener("message", () => {
  void listSkills(true).catch(() => undefined);
  void refreshContextUsage({ invalidate: true });
});
