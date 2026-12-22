// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type MentionToken = { start: number; end: number; query: string };

// The @name token around the caret; accepting replaces all of it, not just up to the caret.
export function mentionTokenAt(text: string, caret: number): MentionToken | null {
  const prefix = text.slice(0, caret);
  const match = /(?:^|\s)@([a-z0-9-]*)$/i.exec(prefix);
  if (!match) return null;
  const tail = /^[a-z0-9-]*/i.exec(text.slice(caret))?.[0] ?? "";
  return { start: prefix.lastIndexOf("@"), end: caret + tail.length, query: match[1] ?? "" };
}

export function replaceMentionToken(
  text: string,
  token: MentionToken,
  directive: string,
): { text: string; caret: number } {
  const after = text.slice(token.end);
  return {
    text: `${text.slice(0, token.start)}${directive} ${after.startsWith(" ") ? after.slice(1) : after}`,
    caret: token.start + directive.length + 1,
  };
}

export function skillMentionText(current: string, name: string): string {
  return withWord(current, `@${name}`);
}

/** The draft with `word` as its next word. */
export function withWord(current: string, word: string): string {
  const gap = current && !/\s$/.test(current) ? " " : "";
  return `${current}${gap}${word} `;
}

type MentionSkill = {
  name: string;
  description: string;
  valid: boolean;
  shadowed: boolean;
  enabled: boolean;
  user_invocable?: boolean | null;
};

export function mentionableSkills<T extends MentionSkill>(skills: readonly T[]): T[] {
  return skills.filter(
    (skill) => skill.valid && !skill.shadowed && skill.enabled && skill.user_invocable !== false,
  );
}

// preserve catalog order within the name-prefix, name-substring, and description-match tiers.
export function rankMentionSkills<T extends MentionSkill>(
  skills: readonly T[],
  query: string,
  limit: number,
): T[] {
  const needle = query.toLowerCase();
  const compact = needle.replace(/[^\p{L}\p{N}]+/gu, "");
  const tiers: T[][] = [[], [], []];
  for (const skill of skills) {
    const name = skill.name.toLowerCase();
    if (name.startsWith(needle)) tiers[0].push(skill);
    else if (name.includes(needle) || (compact && name.replace(/-/g, "").includes(compact))) tiers[1].push(skill);
    else if (skill.description.toLowerCase().includes(needle)) tiers[2].push(skill);
  }
  return tiers.flat().slice(0, limit);
}
