// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type {
  ModelPickTarget,
  ModelSelectorChangeMeta,
} from "../components/model-selector/types";
import {
  apiAutoSwitchMayLoad,
  cachedRepoConfigId,
  ggufVariantsMatch,
  isOllamaModelId,
  isStandaloneGgufPath,
  modelDisplayName,
  residentModelIdMatches,
  withoutNamedQuant,
} from "./model-identity";
import { adoptLegacyConfigKey } from "./per-model-config";
import { adoptLegacyRunSettings } from "./saved-run-settings";

export interface ModelConfigHandoffRequest {
  requestId: string;
  // undefined uses requestId; null opens plain /chat; a string selects that new-chat draft.
  newChatId?: string | null;
  id: string;
  displayName?: string;
  meta: ModelSelectorChangeMeta;
  focus?: ModelConfigFocus;
  standalone?: boolean;
}

export type ModelConfigFocus = "advanced" | "parallelSlots";

interface ModelConfigHandoffState {
  request: ModelConfigHandoffRequest | null;
  submit: (request: ModelConfigHandoffRequest) => void;
  clear: (requestId: string) => void;
}

interface RandomUuidSource {
  randomUUID?: () => string;
}

function fallbackRequestId(): string {
  const random = Math.random().toString(36).slice(2, 10).padEnd(8, "0");
  return `${Date.now()}-${random}`;
}

export function createModelConfigHandoffRequestId(
  cryptoSource: RandomUuidSource | null = globalThis.crypto ?? null,
): string {
  if (typeof cryptoSource?.randomUUID !== "function") {
    return fallbackRequestId();
  }
  try {
    return cryptoSource.randomUUID();
  } catch {
    return fallbackRequestId();
  }
}

/** A bare HF snapshot is keyed by repo id, a standalone .gguf by bare path. */
export function settingsKeyedPick(
  id: string,
  meta: ModelSelectorChangeMeta,
): { id: string; meta: ModelSelectorChangeMeta } {
  const standalone = isStandaloneGgufPath(id);
  const ggufVariant = standalone ? undefined : meta.ggufVariant;
  const repoId = cachedRepoConfigId(id, null);
  if (repoId) {
    return { id: repoId, meta: { ...meta, ggufVariant, source: "hub", loadId: id } };
  }
  return {
    id: withoutNamedQuant(id, ggufVariant),
    meta: standalone ? { ...meta, ggufVariant, isGguf: true } : meta,
  };
}

export function modelConfigTarget(
  id: string,
  meta: ModelSelectorChangeMeta,
  displayName?: string,
  exportTag?: string,
): ModelPickTarget {
  const name = displayName?.trim() || modelDisplayName(id);
  const tag = [exportTag?.trim(), meta.ggufVariant].filter(Boolean).join(" · ");
  const isGguf = meta.isGguf ?? Boolean(meta.ggufVariant);
  const separateLoadId =
    meta.source === "hub" && Boolean(meta.loadId?.trim()) && meta.loadId !== id
      ? meta.loadId
      : null;
  const loadId = separateLoadId ?? id;
  return {
    id: loadId,
    displayName: tag ? `${name} · ${tag}` : name,
    ...(exportTag?.trim() ? { nameTag: { name, tag } } : {}),
    ggufVariant: meta.ggufVariant ?? null,
    isGguf,
    apiLoadable: apiAutoSwitchMayLoad([id, loadId], meta.isLora),
    ...(separateLoadId ? { configId: id } : {}),
    meta,
  };
}

const TRAILING_SEPARATORS = /[\\/]+$/;

function leafName(id: string): string {
  const trimmed = id.replace(TRAILING_SEPARATORS, "");
  const separator = Math.max(
    trimmed.lastIndexOf("/"),
    trimmed.lastIndexOf("\\"),
  );
  return separator >= 0 ? trimmed.slice(separator + 1) : trimmed;
}

/** Moves what older builds saved under a GGUF snapshot path to its repo id. Not for render: it fires storage events. */
export function adoptResidentSnapshotSettings(
  modelId: string,
  ggufVariant: string | null | undefined,
): void {
  const repoId = cachedRepoConfigId(modelId, null);
  if (!repoId || !ggufVariant) return;
  adoptLegacyConfigKey(repoId, modelId, ggufVariant);
  adoptLegacyRunSettings(repoId, modelId);
}

export function residentModelConfigTarget({
  modelId,
  ggufVariant,
  isGguf,
  isLora,
  contextLength,
}: {
  modelId: string;
  ggufVariant: string | null;
  isGguf: boolean;
  isLora: boolean;
  contextLength: number | null;
}): ModelPickTarget {
  // /status labels a standalone .gguf with a quant; settings are keyed by the bare path.
  const settingsGgufVariant = isStandaloneGgufPath(modelId)
    ? null
    : ggufVariant;
  const leaf = leafName(modelId);
  // An API auto-switch reports a GGUF by its snapshot path too; presets and settings key the repo id.
  const repoId = cachedRepoConfigId(modelId, null);
  return {
    id: modelId,
    displayName: ggufVariant ? `${leaf} · ${ggufVariant}` : leaf,
    ggufVariant: settingsGgufVariant,
    isGguf,
    apiLoadable: apiAutoSwitchMayLoad([modelId], isLora),
    ...(repoId ? { configId: repoId } : {}),
    meta: {
      source: "local",
      isLora,
      ggufVariant: settingsGgufVariant ?? undefined,
      isGguf,
      isDownloaded: true,
      contextLength,
    },
  };
}

export function modelConfigTargetMatchesSelection(
  target: ModelPickTarget,
  selectedId: string | null | undefined,
): boolean {
  return residentModelIdMatches(
    selectedId,
    target.configId,
    target.id,
    target.meta.loadId,
  );
}

export function modelConfigTargetIsResident({
  target,
  selectedId,
  activeGgufVariant,
  loaded = true,
}: {
  target: ModelPickTarget;
  selectedId: string | null | undefined;
  activeGgufVariant: string | null | undefined;
  loaded?: boolean;
}): boolean {
  if (!loaded) {
    return false;
  }
  if (!modelConfigTargetMatchesSelection(target, selectedId)) {
    return false;
  }
  if (
    target.isGguf &&
    target.ggufVariant == null &&
    (isStandaloneGgufPath(target.id) || isOllamaModelId(target.id))
  ) {
    return true;
  }
  return ggufVariantsMatch(activeGgufVariant, target.ggufVariant);
}

export function modelConfigHandoffForDestination(
  request: ModelConfigHandoffRequest | null,
  destination: {
    active: boolean;
    newChatId?: string | null;
    threadId?: string | null;
    compareId?: string | null;
    projectId?: string | null;
  },
): ModelConfigHandoffRequest | null {
  if (!request) {
    return null;
  }
  if (
    !destination.active ||
    destination.threadId ||
    destination.compareId ||
    destination.projectId ||
    (request.newChatId === undefined
      ? request.requestId
      : request.newChatId) !== (destination.newChatId ?? null)
  ) {
    return null;
  }
  return request;
}

export const useModelConfigHandoffStore = create<ModelConfigHandoffState>(
  (set) => ({
    request: null,
    submit: (request) => set({ request }),
    clear: (requestId) =>
      set((state) =>
        state.request?.requestId === requestId ? { request: null } : state,
      ),
  }),
);

export function requestModelConfigHandoff(
  request: ModelConfigHandoffRequest,
): void {
  if (
    request.meta.source === "hub" &&
    request.meta.loadId?.trim() &&
    request.meta.loadId !== request.id
  ) {
    adoptLegacyConfigKey(
      request.id,
      request.meta.loadId,
      request.meta.ggufVariant,
    );
    adoptLegacyRunSettings(request.id, request.meta.loadId);
  }
  useModelConfigHandoffStore.getState().submit(request);
}

export function clearModelConfigHandoff(requestId: string): void {
  useModelConfigHandoffStore.getState().clear(requestId);
}
