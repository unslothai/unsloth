// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Locale } from "@/i18n/messages";
import { formatFullMessageDate } from "./format-message-date.ts";
import { formatDate } from "./intl-cache.ts";
import { displayDay, withTimeFormat } from "./time-format.ts";

export type GalleryTimestampInput = number | string | null | undefined;

const yesterdayFormatters = new Map<Locale, Intl.RelativeTimeFormat>();

function yesterday(locale: Locale): string {
  let formatter = yesterdayFormatters.get(locale);
  if (!formatter) {
    formatter = new Intl.RelativeTimeFormat(locale, { numeric: "auto" });
    yesterdayFormatters.set(locale, formatter);
  }
  return formatter.format(-1, "day");
}

const DAY_MS = 86_400_000;

function startOfDay(date: Date): number {
  return new Date(
    date.getFullYear(),
    date.getMonth(),
    date.getDate(),
  ).getTime();
}

export function formatCardTime(
  ts: number,
  locale: Locale,
  now: number = Date.now(),
): string {
  if (!Number.isFinite(ts)) {
    return "";
  }
  const day = displayDay(ts);
  const today = displayDay(now);
  // Rounded: DST days are 23 or 25 hours long.
  const days = Math.round((startOfDay(today) - startOfDay(day)) / DAY_MS);
  if (days === 0) {
    return formatDate(
      new Date(ts),
      locale,
      withTimeFormat({ hour: "numeric", minute: "2-digit" }, locale),
    );
  }
  if (days === 1) {
    const word = yesterday(locale);
    return word.charAt(0).toLocaleUpperCase(locale) + word.slice(1);
  }
  if (days > 1 && days < 7) {
    return formatDate(day, locale, { weekday: "long" });
  }
  return formatDate(day, locale, {
    month: "short",
    day: "numeric",
    year: day.getFullYear() === today.getFullYear() ? undefined : "numeric",
  });
}

// Positive numbers below 1e11 represent epoch seconds (until year ~5138); larger numbers are ms.
const EPOCH_MS_THRESHOLD = 1e11;
const SIGNED_NUMBER_RE = /^[+-]?\d+(?:\.\d+)?$/;

export function normalizeGalleryTimestamp(
  value: GalleryTimestampInput,
): number | null {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value) || value <= 0) {
      return null;
    }
    return value < EPOCH_MS_THRESHOLD
      ? Math.round(value * 1000)
      : Math.round(value);
  }
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (!trimmed) {
      return null;
    }
    // Match signed numeric strings before Date.parse() so "-100" / "0" are rejected as null.
    if (SIGNED_NUMBER_RE.test(trimmed)) {
      return normalizeGalleryTimestamp(Number(trimmed));
    }
    const parsed = Date.parse(trimmed);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
  }
  return null;
}

const PATH_SEP = /[\\/]/;
const GGUF_SUFFIX = /(\.gguf|-gguf)$/i;

/** Repo or file basename without a trailing .gguf / -gguf suffix. */
export function formatGalleryModelName(
  model: string | null | undefined,
): string {
  const base = (model ?? "").trim().split(PATH_SEP).filter(Boolean).pop() ?? "";
  return base.replace(GGUF_SUFFIX, "").trim();
}

export interface GalleryMetadataDisplay {
  modelText: string | null;
  timeText: string | null;
  exactTime: string | null;
  title: string | undefined;
  hasContent: boolean;
}

export function buildGalleryMetadataDisplay({
  model,
  modelLabel,
  createdAt,
  extraTitle,
  locale,
  now,
}: {
  model?: string | null;
  modelLabel?: string | null;
  createdAt?: GalleryTimestampInput;
  extraTitle?: string | null;
  locale: Locale;
  now?: number;
}): GalleryMetadataDisplay {
  const rawModel = model?.trim() || null;
  const shortenedModel = formatGalleryModelName(rawModel);
  const normalizedCustom =
    modelLabel?.trim().replace(GGUF_SUFFIX, "").trim() || "";
  const modelText = normalizedCustom || shortenedModel || null;

  const normalizedMs = normalizeGalleryTimestamp(createdAt);
  const timeText =
    normalizedMs !== null
      ? formatCardTime(normalizedMs, locale, now) || null
      : null;
  const exactTime =
    normalizedMs !== null
      ? formatFullMessageDate(normalizedMs, locale, { seconds: true }) || null
      : null;

  const extra = extraTitle?.trim() || null;
  const titleParts = [modelText ? rawModel : null, exactTime, extra].filter(
    (part): part is string => Boolean(part),
  );

  return {
    modelText,
    timeText,
    exactTime,
    title: titleParts.length > 0 ? titleParts.join(" · ") : undefined,
    hasContent: Boolean(modelText || timeText),
  };
}
