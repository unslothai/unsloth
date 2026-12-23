// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const GROUPED = /^[+-]?[1-9]\d{0,2}(?:,(?:\d{2,3},)*|\.(?:\d{3}\.)*)\d{3}$/;

function usesDecimalComma(): boolean {
  const locale = globalThis.document?.documentElement.lang || "en";
  return new Intl.NumberFormat(locale).format(0.5).includes(",");
}

// Only a lone separator before three digits is ambiguous: a whole-number box groups it, else a dot is
// decimal (the boxes show dots) and a comma follows the language.
export function normalizeTypedNumber(text: string, whole = false): string {
  const raw = text.replace(/\s/g, "").replace(/(\d)[.,]+$/, "$1");
  const mark = raw[Math.max(raw.lastIndexOf("."), raw.lastIndexOf(","))];
  if (!mark) return raw;
  const at = raw.indexOf(mark);
  const repeated = at !== raw.lastIndexOf(mark);
  const digits = (part: string) => part.replace(/[.,]/g, "");
  if (GROUPED.test(raw) && (whole || repeated || (mark === "," && !usesDecimalComma()))) {
    return digits(raw);
  }
  return `${digits(raw.slice(0, at))}.${digits(raw.slice(at + 1))}`;
}
