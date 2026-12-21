// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const MAX_NAME = 80;
// Windows refuses these names with any extension too ("CON.txt").
// ISO-8859-1 superscripts count as digits, as in the RAG source filename helper.
const RESERVED = /^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])$/i;

export function safeFileName(title: string, fallback = "chat"): string {
  const cleaned = title
    // biome-ignore lint/suspicious/noControlCharactersInRegex: control characters are what gets stripped.
    .replace(/[<>:"/\\|?*\u0000-\u001f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, MAX_NAME)
    .replace(/[. ]+$/, "");
  if (!cleaned) return fallback;
  const dot = cleaned.indexOf(".");
  const stem = dot < 0 ? cleaned : cleaned.slice(0, dot);
  return RESERVED.test(stem.trim())
    ? `${stem}_${dot < 0 ? "" : cleaned.slice(dot)}`
    : cleaned;
}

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
