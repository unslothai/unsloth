// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function romanNumeral(n: number): string {
  let out = "";
  for (const [value, digits] of [
    [1000, "m"],
    [900, "cm"],
    [500, "d"],
    [400, "cd"],
    [100, "c"],
    [90, "xc"],
    [50, "l"],
    [40, "xl"],
    [10, "x"],
    [9, "ix"],
    [5, "v"],
    [4, "iv"],
    [1, "i"],
  ] as const) {
    for (; n >= value; n -= value) out += digits;
  }
  return out;
}

export function listNumber(n: number, format: string | undefined): string {
  if (format === "none") return "";
  if (format === "ordinal" && Number.isSafeInteger(n) && n >= 1) {
    const suffix = n % 100 >= 11 && n % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
    return `${n}${suffix}`;
  }
  const lower = format?.startsWith("lower");
  // Out-of-range counters read as decimals, like CSS (roman stops at 3999); this also bounds the loops below.
  const limit = format?.endsWith("Roman") ? 3999 : format?.endsWith("Alpha") ? Number.MAX_SAFE_INTEGER : 26 * 256;
  if (n < 1 || n > limit || !Number.isInteger(n) || !(lower || format?.startsWith("upper"))) {
    return format === "decimalZero" && n >= 0 && n < 10 ? `0${n}` : String(n);
  }
  let text = "";
  if (format!.endsWith("Roman")) text = romanNumeral(n);
  // CSS lower-alpha is bijective (z, aa, ab); Word's lowerLetter repeats the letter (z, aa, bb).
  else if (format!.endsWith("Alpha")) for (let k = n; k > 0; k = Math.floor((k - 1) / 26)) text = String.fromCharCode(97 + ((k - 1) % 26)) + text;
  else text = String.fromCharCode(97 + ((n - 1) % 26)).repeat(Math.ceil(n / 26));
  return lower ? text : text.toUpperCase();
}
