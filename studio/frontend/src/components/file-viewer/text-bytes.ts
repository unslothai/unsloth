// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { decodeTextAttachmentBytes } from "../../features/chat/text-attachment-accept";

const KANA = /[\u3040-\u30ff]/g;
const HANGUL = /[\uac00-\ud7a3]/g;
const COMMON_HAN = /[的一是不了在人有我他中大上地出道也得就那要下以生自之年到和子你可天多学學国國个個们們这這来來时時说說为為会會过過对對后後去能用日月第行表名]/g;
const CYRILLIC = /[а-яёіїєґ]/gi;

const OLDER: readonly [label: string, script: RegExp, share: number][] = [
  ["shift_jis", KANA, 0.2],
  ["euc-jp", KANA, 0.2],
  ["euc-kr", HANGUL, 0.8],
  ["gb18030", COMMON_HAN, 0.08],
  ["big5", COMMON_HAN, 0.08],
  ["windows-1251", CYRILLIC, 0.9],
];
const SAMPLE_BYTES = 64 * 1024;

const countOf = (text: string, pattern: RegExp) => text.match(pattern)?.length ?? 0;

function olderEncoding(bytes: Uint8Array): string {
  const sample = bytes.subarray(0, SAMPLE_BYTES);
  for (const [label, script, share] of OLDER) {
    let text: string;
    try {
      text = new TextDecoder(label, { fatal: true }).decode(sample, { stream: true });
    } catch {
      continue;
    }
    const letters = countOf(text, /[^\0-\x7f]/g);
    // Accented Latin text can spell a few characters of any of these.
    if (letters * 2 >= countOf(text, /[a-z]/gi) && countOf(text, script) >= letters * share) return label;
  }
  return "windows-1252";
}

// A stray byte, or a log cut inside a letter, is still UTF-8; older encodings hardly ever spell its sequences.
function mostlyUtf8(bytes: Uint8Array): string | null {
  const text = new TextDecoder().decode(bytes);
  const letters = countOf(text, /[^\0-\x7f\ufffd]/g);
  return letters > countOf(text, /\ufffd/g) ? text : null;
}

export function decodeFileText(bytes: Uint8Array, name = "", truncated = false): string {
  try {
    return decodeTextAttachmentBytes(bytes, name, truncated);
  } catch {
    return mostlyUtf8(bytes) ?? new TextDecoder(olderEncoding(bytes)).decode(bytes);
  }
}

const SNIFF_BYTES = 8 * 1024;

export async function looksLikeText(file: Blob): Promise<boolean> {
  const bytes = new Uint8Array(await file.slice(0, SNIFF_BYTES).arrayBuffer());
  if ((bytes[0] === 0xff && bytes[1] === 0xfe) || (bytes[0] === 0xfe && bytes[1] === 0xff)) return true;
  return !bytes.some((byte) => byte === 0x7f || (byte < 0x20 && !(byte >= 0x09 && byte <= 0x0d) && byte !== 0x1b));
}
