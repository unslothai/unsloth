// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const HALF_HOURS = Array.from(
  { length: 48 },
  (_, index) =>
    `${String(index >> 1).padStart(2, "0")}:${index % 2 ? "30" : "00"}`,
);

const TYPED = /^(\d{1,2})(?:[:.h ]?(\d{1,2}))?$/;

/** The "HH:MM" times that `text` ("9", "915", "9:15 pm", "21:15") can mean, likeliest first. */
export function timeChoices(
  text: string,
  current: string,
  face: { twelve: boolean; periods: [string, string] },
): string[] {
  const typed = text.trim().toLowerCase();
  if (!typed) return [...new Set([...HALF_HOURS, current])].sort();
  const [am, pm] = face.periods.map((word) => word.toLowerCase());
  const has = (...words: string[]) =>
    words.some((word) => word && typed.includes(word));
  const period = has(pm, "p")
    ? "pm"
    : has(am, "a")
      ? "am"
      : null;
  const digits = typed.replace(/[^\d:.h ]/g, "").trim().replace(/[:.h ]+$/, "");
  const match = TYPED.exec(
    /^\d{3,4}$/.test(digits)
      ? `${digits.slice(0, -2)}:${digits.slice(-2)}`
      : digits,
  );
  if (!match) return [];
  const hour = Number(match[1]);
  // "9:3" is on its way to 9:30.
  const minutes =
    match[2] === undefined
      ? [0, 30]
      : [Number(match[2]) * (match[2].length === 1 ? 10 : 1)];
  let hours = [hour];
  if (period) hours = [(hour % 12) + (period === "pm" ? 12 : 0)];
  else if (face.twelve && hour >= 1 && hour <= 12)
    hours = [hour % 12, (hour % 12) + 12];
  return hours
    .flatMap((h) => minutes.map((m) => [h, m]))
    .filter(([h, m]) => h < 24 && m < 60)
    .map(
      ([h, m]) => `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`,
    );
}
