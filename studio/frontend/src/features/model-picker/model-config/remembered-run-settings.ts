// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";
import { syncModelOverride } from "../api/model-overrides";
import type { ModelPickTarget } from "../components/model-selector/types";
import {
  type ModelConfigDraftSnapshot,
  isModelConfigDraftEdited,
  modelConfigDraftKey,
  readModelConfigDraft,
  replaceModelConfigDraft,
  setModelConfigDraftRemember,
} from "./model-config-draft";
import { modelStorageKey } from "./model-identity";
import {
  getPinnedRunSettings,
  getSelectedRunSettings,
  setPinnedRunSettings,
  setSelectedRunSettings,
} from "./saved-run-settings";
import {
  PER_MODEL_CONFIG_STORAGE_KEY,
  PER_MODEL_CONFIG_UPDATED_EVENT,
  type PerModelConfig,
  deletePerModelConfig,
  resolveInitialConfig,
  savePerModelConfig,
} from "./per-model-config";

let savedByKey = new Map<string, PerModelConfig | null>();
const listeners = new Set<() => void>();
let detach: (() => void) | null = null;
let cachedRaw: string | null | undefined;

function invalidate(): void {
  savedByKey = new Map();
  cachedRaw = undefined;
}

function storedRaw(): string | null {
  try {
    return localStorage.getItem(PER_MODEL_CONFIG_STORAGE_KEY);
  } catch {
    return null;
  }
}

function settingsKey(target: ModelPickTarget): [string, string | null] {
  return [target.configId ?? target.id, target.ggufVariant ?? null];
}

export function rememberedRunSettings(
  target: ModelPickTarget,
): PerModelConfig | null {
  const [id, variant] = settingsKey(target);
  const key = modelStorageKey(id, variant);
  // Keeps the snapshot stable before subscribe.
  if (!detach) {
    const raw = storedRaw();
    if (raw !== cachedRaw) {
      invalidate();
      cachedRaw = raw;
    }
  }
  const cached = savedByKey.get(key);
  if (cached !== undefined) {
    return cached;
  }
  const resolved = resolveInitialConfig(id, variant);
  const value = resolved.remembered ? resolved.config : null;
  savedByKey.set(key, value);
  if (!detach) {
    // The first read may migrate; that is no new write.
    cachedRaw = storedRaw();
  }
  return value;
}

function notify(): void {
  invalidate();
  for (const listener of [...listeners]) {
    listener();
  }
}

export function subscribeRememberedRunSettings(onChange: () => void): () => void {
  listeners.add(onChange);
  if (!detach && typeof window?.addEventListener === "function") {
    if (storedRaw() !== cachedRaw) {
      invalidate();
    }
    const onStorage = (event: StorageEvent) => {
      if (event.key === null || event.key === PER_MODEL_CONFIG_STORAGE_KEY) {
        notify();
      }
    };
    window.addEventListener(PER_MODEL_CONFIG_UPDATED_EVENT, notify);
    window.addEventListener("storage", onStorage);
    detach = () => {
      window.removeEventListener(PER_MODEL_CONFIG_UPDATED_EVENT, notify);
      window.removeEventListener("storage", onStorage);
    };
  }
  return () => {
    listeners.delete(onChange);
    if (listeners.size === 0 && detach) {
      detach();
      detach = null;
      invalidate();
    }
  };
}

export function useHasRememberedRunSettings(
  target: ModelPickTarget | null,
): boolean {
  return useSyncExternalStore(
    subscribeRememberedRunSettings,
    () => (target ? rememberedRunSettings(target) !== null : false),
    () => false,
  );
}

function restoreDraftAfterUndo(
  draftKey: string,
  atReset: ModelConfigDraftSnapshot | null,
  snapshot: PerModelConfig,
): void {
  const draft = readModelConfigDraft(draftKey);
  if (!draft || (atReset && !atReset.savedRemember)) {
    return;
  }
  if (
    !atReset &&
    draft.appliedLiveSignature === "none" &&
    !isModelConfigDraftEdited(draftKey)
  ) {
    replaceModelConfigDraft(draftKey, snapshot, {
      remember: true,
      savedRemember: true,
    });
    return;
  }
  setModelConfigDraftRemember(draftKey, true, true);
}

export function forgetRunSettings(
  target: ModelPickTarget,
): (() => boolean) | null {
  const [id, variant] = settingsKey(target);
  const resolved = resolveInitialConfig(id, variant);
  if (!resolved.remembered) {
    return null;
  }
  const snapshot = resolved.config;
  if (!deletePerModelConfig(id, variant)) {
    return null;
  }
  // Reset to Default: a set left selected would no longer load.
  const selected = getSelectedRunSettings(id, variant);
  const pinned = getPinnedRunSettings(id, variant);
  if (typeof selected === "string") {
    setSelectedRunSettings(id, variant, null);
  }
  if (pinned !== null) {
    setPinnedRunSettings(id, variant, null);
  }
  const mirrored = target.apiLoadable ?? target.isGguf;
  if (mirrored) {
    syncModelOverride(id, variant, null);
  }
  // The sidebar editor stays mounted, so its draft would still say saved.
  const draftKey = modelConfigDraftKey(id, variant);
  const draft = readModelConfigDraft(draftKey);
  if (draft?.savedRemember) {
    setModelConfigDraftRemember(draftKey, false, false);
  }
  return () => {
    if (
      resolveInitialConfig(id, variant).remembered ||
      !savePerModelConfig(id, variant, snapshot)
    ) {
      return false;
    }
    if (mirrored) {
      syncModelOverride(id, variant, snapshot);
    }
    if (
      typeof selected === "string" &&
      getSelectedRunSettings(id, variant) === null
    ) {
      setSelectedRunSettings(id, variant, selected);
    }
    if (pinned !== null && getPinnedRunSettings(id, variant) === null) {
      setPinnedRunSettings(id, variant, pinned);
    }
    restoreDraftAfterUndo(draftKey, draft ?? null, snapshot);
    return true;
  };
}
