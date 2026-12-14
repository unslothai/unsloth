// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// stored zip avoids wasted compression because WAV barely compresses.

import { AUDIO_WORKFLOWS, clipWorkflow } from "../workflows";

const INVALID_CHARS = new Set('<>:"/\\|?*');
const MAX_TITLE_CHARS = 120;
// ext4, APFS and NTFS cap one path component at 255 bytes; a longer name fails to save or extract.
const MAX_NAME_BYTES = 255;
const MAX_CLIP_TITLE_CHARS = 60;
const FALLBACK_TITLE = "Separated track";

export function sanitizeFileNamePart(part: string, fallback: string): string {
  let out = "";
  for (const char of part) {
    const code = char.codePointAt(0) ?? 0;
    out += INVALID_CHARS.has(char) || code < 0x20 || code === 0x7f ? "_" : char;
  }
  const cleaned = out
    .replace(/\s+/g, " ")
    .trim()
    .replace(/[. ]+$/, "");
  return cleaned || fallback;
}

function utf8Bytes(text: string): number {
  let bytes = 0;
  for (const char of text) {
    const code = char.codePointAt(0) ?? 0;
    bytes += code < 0x80 ? 1 : code < 0x800 ? 2 : code < 0x10000 ? 3 : 4;
  }
  return bytes;
}

function titledFileName(
  title: string,
  maxChars: number,
  fallback: string,
  label: string,
): string {
  const suffix = ` - ${label}.wav`;
  const budget = MAX_NAME_BYTES - utf8Bytes(suffix);
  const bare = title.replace(/\.(wav|mp3|flac|ogg|m4a|aac|opus|webm)$/i, "");
  const chars = [...sanitizeFileNamePart(bare, fallback)].slice(0, maxChars);
  let safe = "";
  let bytes = 0;
  for (const char of chars) {
    bytes += utf8Bytes(char);
    if (bytes > budget) break;
    safe += char;
  }
  return `${safe.trim() || fallback}${suffix}`;
}

export function stemFileName(title: string, label: string): string {
  return titledFileName(
    title,
    MAX_TITLE_CHARS,
    FALLBACK_TITLE,
    sanitizeFileNamePart(label, "Stem"),
  );
}

/** gallery clips are always WAV. */
export function clipFileName(clip: {
  prompt?: string | null;
  workflow?: string | null;
  audio_type?: string | null;
}): string {
  const workflow = clipWorkflow(clip);
  const label =
    AUDIO_WORKFLOWS.find((item) => item.id === workflow)?.label ?? "Audio";
  const prompt = (clip.prompt ?? "").replace(/\s+/g, " ");
  return titledFileName(prompt, MAX_CLIP_TITLE_CHARS, "Audio", label);
}

export function stemZipName(title: string): string {
  return stemFileName(title, "stems").replace(/\.wav$/, ".zip");
}
