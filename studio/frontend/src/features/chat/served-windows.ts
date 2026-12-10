// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Memory only: a restarted server may serve another window.

export interface ServedWindowTarget {
  id: string;
  baseUrl?: string | null;
}

export interface ServedWindowChange {
  connectionId: string;
  baseUrl: string;
  modelId: string;
  previous: number | null;
  next: number | null;
}

const windows = new Map<string, number>();
const listeners = new Set<(changes: readonly ServedWindowChange[]) => void>();
let version = 0;

export function servedWindowBaseUrl(baseUrl: string | null | undefined): string {
  return (baseUrl ?? "").trim().replace(/\/+$/, "");
}

// The URL is part of the key: a listing of an edited, unsaved URL must not size the saved one.
function keyOf(target: ServedWindowTarget, modelId: string): string {
  return JSON.stringify([target.id, servedWindowBaseUrl(target.baseUrl), modelId.trim()]);
}

export function servedWindowFor(
  target: ServedWindowTarget | null | undefined,
  modelId: string | null | undefined,
): number | undefined {
  if (!target?.id || !modelId) return undefined;
  return windows.get(keyOf(target, modelId));
}

/** A listed model without a window forgets the old one (a remote Studio unloaded it). */
export function learnServedWindows(
  target: ServedWindowTarget,
  models: readonly { id: string; context_length?: number | null }[],
): void {
  if (!target.id) return;
  const changes: ServedWindowChange[] = [];
  for (const model of models) {
    const modelId = model.id?.trim();
    if (!modelId) continue;
    const key = keyOf(target, modelId);
    const previous = windows.get(key) ?? null;
    const window = model.context_length;
    const next =
      typeof window === "number" && Number.isSafeInteger(window) && window > 0 ? window : null;
    if (previous === next) continue;
    if (next === null) windows.delete(key);
    else windows.set(key, next);
    changes.push({
      connectionId: target.id,
      baseUrl: servedWindowBaseUrl(target.baseUrl),
      modelId,
      previous,
      next,
    });
  }
  if (changes.length === 0) return;
  version += 1;
  for (const listener of listeners) listener(changes);
}

export function subscribeServedWindows(
  listener: (changes: readonly ServedWindowChange[]) => void,
): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function servedWindowsVersion(): number {
  return version;
}
