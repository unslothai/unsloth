// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A GitHub page or a pasted SKILL.md is a skill; everything else is read as an app. */
export function looksLikeSkill(text: string): "link" | "file" | null {
  if (/^(https?:\/\/)?(www\.)?github\.com\/[^\s/]+\/[^\s/]+\S*$/i.test(text)) return "link";
  if (/^---\r?\n[\s\S]*?^(name|description):[\s\S]*?^---\s*$/m.test(text)) return "file";
  return null;
}

/** The draft's own headers or variables, with what the user typed for the ones left blank. */
export function filledHeaders(
  draft: { headers: Record<string, string>; missing: readonly string[] },
  values: Record<string, string>,
): Record<string, string> {
  const headers = { ...draft.headers };
  for (const key of draft.missing) {
    const typed = values[key]?.trim();
    if (!typed) continue;
    // The backend leaves "Bearer " behind when only the token after it was a placeholder.
    const prefix = headers[key] ?? "";
    headers[key] = prefix && typed.toLowerCase().startsWith(prefix.trim().toLowerCase()) ? typed : `${prefix}${typed}`;
  }
  return headers;
}

export function tokenHeader(token: string): Record<string, string> {
  const value = token.trim();
  return { Authorization: /^\w+ \S/.test(value) ? value : `Bearer ${value}` };
}
