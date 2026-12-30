// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const HIDDEN_CHARS = /[\p{Default_Ignorable_Code_Point}\u2028\u2029]/gu;
// Everything a terminal or a page would act on instead of showing, but tab and newline.
// biome-ignore lint/suspicious/noControlCharactersInRegex: control characters are the target
const CONTROL_CHARS = /[\u0000-\u0008\u000B-\u001F\u007F-\u009F]/g;
// Joiners and variation selectors belong to emoji and to scripts such as Persian.
const ORDINARY_HIDDEN = /[\u200C\u200D\uFE0E\uFE0F]/g;

const spelled = (chars: string): string =>
  Array.from({ length: chars.length }, (_, i) => `\\u${chars.charCodeAt(i).toString(16).padStart(4, "0")}`).join("");

export function forReview(text: string): string {
  return text.replace(HIDDEN_CHARS, spelled);
}

/** Text to approve: nothing in it can hide, reorder or overwrite the rest. */
export function reviewText(text: string): string {
  return forReview(text.replace(/\r\n/g, "\n")).replace(CONTROL_CHARS, spelled);
}

export function hasHiddenText(text: string): boolean {
  const plain = text.replace(/\r\n/g, "\n").replace(ORDINARY_HIDDEN, "");
  return reviewText(plain) !== plain;
}

const MAX_INLINE_CHARS = 120;

const oneLine = (text: string) => reviewText(text).replace(/\n/g, "\\n").replace(/\t/g, "\\t");

export const fitsInline = (text: string): boolean => oneLine(text).length <= MAX_INLINE_CHARS;

/** One line for a sentence. A cut keeps both ends, so show the text whole elsewhere. */
export function reviewInline(text: string): string {
  const line = oneLine(text);
  if (fitsInline(text)) return line;
  const half = MAX_INLINE_CHARS / 2;
  return `${line.slice(0, half)}…${line.slice(-half)}`;
}

/** Another alphabet's letters show as punycode in a parsed host. */
export function isLookalikeHost(host: string): boolean {
  return host.split(".").some((label) => label.startsWith("xn--")) || /[^\u0000-\u007F]/.test(host);
}
