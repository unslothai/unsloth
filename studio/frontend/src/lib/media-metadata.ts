// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { LibraryItem } from "@/features/library/api";

const PATH_SEPARATOR_RE = /[\\/]/;
const NUMERIC_TIMESTAMP_RE = /^\d+(?:\.\d+)?$/;

export interface LibraryItemMetadata {
  model: string | null;
  quant: string | null;
  createdAt: number | null;
}

function cleanText(value?: string | null): string | null {
  if (typeof value !== "string") {
    return null;
  }
  const trimmed = value.trim();
  return trimmed || null;
}

function normalizeEpochMs(value: number): number | null {
  if (!Number.isFinite(value) || value <= 0) {
    return null;
  }
  return Math.abs(value) < 1e12 ? value * 1000 : value;
}

function parseTimestampMs(value?: number | string | null): number | null {
  if (value == null) {
    return null;
  }
  if (typeof value === "number") {
    return normalizeEpochMs(value);
  }
  if (typeof value !== "string") {
    return null;
  }
  const trimmed = value.trim();
  if (!trimmed) {
    return null;
  }
  if (NUMERIC_TIMESTAMP_RE.test(trimmed)) {
    return normalizeEpochMs(Number(trimmed));
  }
  const parsed = Date.parse(trimmed);
  return Number.isNaN(parsed) ? null : parsed;
}

export function getLibraryItemMetadata(
  item: Pick<LibraryItem, "createdAt" | "media" | "audio"> | null | undefined,
): LibraryItemMetadata {
  if (!item) {
    return { model: null, quant: null, createdAt: null };
  }
  const model = cleanText(item.media?.model) ?? cleanText(item.audio?.model);
  const quant = cleanText(item.media?.quant);
  const createdAt =
    typeof item.createdAt === "number" &&
    Number.isFinite(item.createdAt) &&
    item.createdAt > 0
      ? item.createdAt
      : null;
  return { model, quant, createdAt };
}

export function formatMediaModelName(
  model?: string | null,
  quant?: string | null,
): string {
  const trimmed = cleanText(model);
  if (!trimmed) {
    return "";
  }
  const lastSegment =
    trimmed.split(PATH_SEPARATOR_RE).filter(Boolean).pop() ?? trimmed;
  const cleanQuant = cleanText(quant);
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
  const ms = parseTimestampMs(value);
  if (ms === null) {
    return "";
  }
  const date = new Date(ms);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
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
