// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const MAX_NAME = 80;
// Names Windows refuses for a file whatever its extension.
const RESERVED = /^(?:con|prn|aux|nul|com\d|lpt\d)$/i;

/** A title as one path segment every OS accepts. */
export function safeFileName(title: string, fallback = "chat"): string {
  const cleaned = title
    // biome-ignore lint/suspicious/noControlCharactersInRegex: control characters are what gets stripped.
    .replace(/[<>:"/\\|?*\u0000-\u001f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, MAX_NAME)
    .replace(/[. ]+$/, "");
  if (!cleaned) return fallback;
  return RESERVED.test(cleaned) ? `${cleaned}_` : cleaned;
}

/** Zip paths for per-chat exports: titled files, a folder per project, numbered on collision. */
export function zipEntryPaths(
  chats: Array<{ id: string; title: string; folder?: string | null }>,
  ext: string,
): Map<string, string> {
  const taken = new Set<string>();
  const paths = new Map<string, string>();
  for (const { id, title, folder } of chats) {
    const dir = folder ? `${safeFileName(folder, "project")}/` : "";
    const stem = safeFileName(title);
    let path = `${dir}${stem}.${ext}`;
    for (let n = 2; taken.has(path.toLowerCase()); n++) {
      path = `${dir}${stem} (${n}).${ext}`;
    }
    taken.add(path.toLowerCase());
    paths.set(id, path);
  }
  return paths;
}
