// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Locale } from "../../../i18n/messages.ts";
import { formatRelativeTime } from "../../../i18n/relative-time.ts";

const UNITS = [
  ["day", 86_400],
  ["hour", 3_600],
  ["minute", 60],
] as const;

export function timeAgo(iso: string, locale: Locale, now = Date.now()): string {
  const seconds = Math.max(0, (now - Date.parse(iso)) / 1000);
  const [unit, size] = UNITS.find(([, span]) => seconds >= span) ?? UNITS[2];
  return formatRelativeTime(locale, -Math.max(1, Math.floor(seconds / size)), unit);
}
