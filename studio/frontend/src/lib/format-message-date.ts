// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Locale } from "@/i18n/messages";
import { displayDay, withTimeFormat } from "./time-format.ts";

export function formatMessageDate(
  createdAt: number,
  now: number,
  locale: Locale,
  labels: {
    today: (time: string) => string;
    yesterday: (time: string) => string;
  },
): string {
  const date = new Date(createdAt);
  const day = displayDay(createdAt);
  const today = displayDay(now);
  const time = date.toLocaleTimeString(
    locale,
    withTimeFormat({ hour: "numeric", minute: "2-digit" }, locale),
  );
  const sameDay = (a: Date, b: Date) => a.toDateString() === b.toDateString();
  if (sameDay(day, today)) return labels.today(time);
  const yesterday = new Date(today.getFullYear(), today.getMonth(), today.getDate() - 1);
  if (sameDay(day, yesterday)) return labels.yesterday(time);
  return date.toLocaleString(
    locale,
    withTimeFormat(
      {
        month: "short",
        day: "numeric",
        ...(day.getFullYear() !== today.getFullYear() && { year: "numeric" }),
        hour: "numeric",
        minute: "2-digit",
      },
      locale,
    ),
  );
}

/** dateStyle/timeStyle cannot be combined with timeZoneName. */
export function formatFullMessageDate(
  createdAt: number,
  locale: Locale,
  { seconds = false }: { seconds?: boolean } = {},
): string {
  return new Date(createdAt).toLocaleString(
    locale,
    withTimeFormat(
      {
        weekday: "long",
        year: "numeric",
        month: "long",
        day: "numeric",
        hour: "numeric",
        minute: "2-digit",
        ...(seconds && { second: "2-digit" }),
        timeZoneName: "short",
      },
      locale,
    ),
  );
}
