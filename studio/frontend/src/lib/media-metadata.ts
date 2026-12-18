// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useSyncExternalStore } from "react";

export const MEDIA_METADATA_STORAGE_KEY = "unsloth_show_media_metadata";

const listeners = new Set<() => void>();

function notifyListeners(): void {
  for (const listener of [...listeners]) {
    listener();
  }
}

export function getShowMediaMetadata(): boolean {
  try {
    const storage =
      typeof globalThis !== "undefined" ? globalThis.localStorage : undefined;
    const stored = storage?.getItem(MEDIA_METADATA_STORAGE_KEY);
    return stored !== "0" && stored !== "false";
  } catch {
    return true;
  }
}

export function setShowMediaMetadata(enabled: boolean): void {
  try {
    const storage =
      typeof globalThis !== "undefined" ? globalThis.localStorage : undefined;
    storage?.setItem(MEDIA_METADATA_STORAGE_KEY, enabled ? "1" : "0");
  } catch {
    // storage unavailable
  }
  notifyListeners();
}

export function subscribeMediaMetadata(listener: () => void): () => void {
  listeners.add(listener);
  const win = typeof window !== "undefined" ? window : undefined;
  const onStorage = (event: StorageEvent) => {
    if (event.key === MEDIA_METADATA_STORAGE_KEY || event.key === null) {
      listener();
    }
  };
  if (win && typeof win.addEventListener === "function") {
    win.addEventListener("storage", onStorage);
  }
  return () => {
    listeners.delete(listener);
    if (win && typeof win.removeEventListener === "function") {
      win.removeEventListener("storage", onStorage);
    }
  };
}

export function useShowMediaMetadata(): readonly [boolean, () => void] {
  const visible = useSyncExternalStore(
    subscribeMediaMetadata,
    getShowMediaMetadata,
    () => true,
  );
  const toggle = useCallback(() => {
    setShowMediaMetadata(!getShowMediaMetadata());
  }, []);
  return [visible, toggle] as const;
}

export function formatMediaModelName(
  model?: string | null,
  quant?: string | null,
): string {
  if (!model) return "";
  const trimmed = model.trim();
  if (!trimmed) return "";
  const lastSegment = trimmed.split(/[\\/]/).filter(Boolean).pop() ?? trimmed;
  const cleanQuant = quant?.trim() ?? "";
  if (
    cleanQuant &&
    !lastSegment.toLowerCase().includes(cleanQuant.toLowerCase())
  ) {
    return `${lastSegment} (${cleanQuant})`;
  }
  return lastSegment;
}

export function formatMediaTimestamp(
  value?: number | string | null,
  locale?: string,
): string {
  if (value == null) return "";
  let ms: number;
  if (typeof value === "number") {
    if (!Number.isFinite(value) || value <= 0) return "";
    ms = Math.abs(value) < 1e12 ? value * 1000 : value;
  } else if (typeof value === "string") {
    const trimmed = value.trim();
    if (!trimmed) return "";
    if (/^\d+(?:\.\d+)?$/.test(trimmed)) {
      const numeric = Number(trimmed);
      if (!Number.isFinite(numeric) || numeric <= 0) return "";
      ms = Math.abs(numeric) < 1e12 ? numeric * 1000 : numeric;
    } else {
      const parsed = Date.parse(trimmed);
      if (Number.isNaN(parsed)) return "";
      ms = parsed;
    }
  } else {
    return "";
  }

  const date = new Date(ms);
  if (Number.isNaN(date.getTime())) return "";
  try {
    return new Intl.DateTimeFormat(locale || undefined, {
      dateStyle: "medium",
      timeStyle: "short",
    }).format(date);
  } catch {
    return date.toLocaleString();
  }
}

export function buildMediaMetadataLine(
  model?: string | null,
  createdAt?: number | string | null,
  quant?: string | null,
  locale?: string,
): string {
  return [
    formatMediaModelName(model, quant),
    formatMediaTimestamp(createdAt, locale),
  ]
    .filter(Boolean)
    .join(" · ");
}

export function buildMediaViewerMeta(
  parts: ReadonlyArray<string | null | undefined>,
  model?: string | null,
  createdAt?: number | string | null,
  quant?: string | null,
  locale?: string,
): string {
  return [
    ...parts,
    formatMediaModelName(model, quant),
    formatMediaTimestamp(createdAt, locale),
  ]
    .map((part) => (part ?? "").trim())
    .filter(Boolean)
    .join(" · ");
}
