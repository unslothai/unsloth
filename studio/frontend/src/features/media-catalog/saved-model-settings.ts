// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUTH_SESSION_CLEARED_EVENT, authFetch } from "@/features/auth";
import { toast } from "@/lib/toast";
import { useCallback, useEffect, useSyncExternalStore } from "react";
import type { MediaScope } from "./media-catalog";
import {
  type SavedModelSettings,
  savedModelId,
  savedSettingsFor,
  setSavedSettings,
  subscribeSavedSettings,
} from "./saved-settings-store";

export { savedSettingsFor };
export type { SavedModelSettings };

const ENDPOINT = "/api/settings/media-model-settings";

let session = 0;
let loading: Promise<void> | null = null;
// One request at a time, or an older answer could land last and win.
let queue: Promise<unknown> = Promise.resolve();

function request(init?: () => RequestInit): Promise<void> {
  const asked = session;
  const check = () => {
    if (asked !== session) throw new Error("Signed out");
  };
  const run = queue.then(async () => {
    check();
    const response = await authFetch(ENDPOINT, init?.(), {
      beforeRetry: check,
    });
    if (!response.ok) throw new Error(`Request failed (${response.status})`);
    const answer = await response.json();
    check();
    setSavedSettings(answer);
  });
  queue = run.catch(() => undefined);
  return run;
}

export function loadSavedModelSettings(): Promise<void> {
  const asked = session;
  loading ??= request().catch(() => {
    if (asked === session) loading = null;
  });
  return loading;
}

if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    session += 1;
    loading = null;
    setSavedSettings(null);
  });
}

async function write(
  kind: MediaScope,
  model: string,
  settings: (() => SavedModelSettings) | null,
): Promise<boolean> {
  const asked = session;
  try {
    await request(() => ({
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, model, settings: settings?.() ?? null }),
    }));
    return true;
  } catch {
    if (asked !== session) return false;
    toast.error(
      settings
        ? "Could not save this model's settings"
        : "Could not reset this model's settings",
    );
    return false;
  }
}

export function saveModelSettings(
  kind: MediaScope,
  repoId: string,
  filename: string | null | undefined,
  { steps, guidance, width, height }: SavedModelSettings,
): Promise<boolean> {
  return write(kind, savedModelId(repoId, filename), () => {
    // Match source omits the video's size. A PUT replaces the whole row, so
    // keep the size saved once earlier requests have finished.
    if (kind === "video" && width === undefined && height === undefined) {
      const saved = savedSettingsFor(kind, repoId, filename);
      if (saved?.width && saved.height) {
        return { steps, guidance, width: saved.width, height: saved.height };
      }
    }
    return { steps, guidance, width, height };
  });
}

export function clearModelSettings(
  kind: MediaScope,
  repoId: string,
  filename?: string | null,
): Promise<boolean> {
  return write(kind, savedModelId(repoId, filename), null);
}

export function useSavedModelSettings(
  kind: MediaScope,
  repoId: string | null | undefined,
  filename?: string | null,
): SavedModelSettings | null {
  useEffect(() => void loadSavedModelSettings(), []);
  const read = useCallback(
    () => (repoId ? savedSettingsFor(kind, repoId, filename) : null),
    [filename, kind, repoId],
  );
  return useSyncExternalStore(subscribeSavedSettings, read, read);
}
