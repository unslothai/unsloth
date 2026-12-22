// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type Locale, formatRelativeTime } from "@/i18n";

/** "5 min. ago", "3 days ago"; nothing within the first minute. */
export function timeAgo(locale: Locale, at: number, now = Date.now()): string {
  const minutes = Math.floor((now - at) / 60_000);
  if (minutes < 1) return "";
  if (minutes < 60) return formatRelativeTime(locale, -minutes, "minute");
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return formatRelativeTime(locale, -hours, "hour");
  return formatRelativeTime(locale, -Math.floor(hours / 24), "day");
}
