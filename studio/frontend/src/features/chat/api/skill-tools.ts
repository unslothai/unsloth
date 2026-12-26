// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Mirrors backend preload token boundaries, including at most one trailing sentence mark.
export const SKILL_MENTION_PATTERN =
  /(^|\s)@([a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)(?=$|\s|[.,;:!?)](?:$|\s))/g;

export function skillMentionNames(text: string): string[] {
  return Array.from(text.matchAll(SKILL_MENTION_PATTERN), (match) => match[2] ?? "").filter(Boolean);
}

export interface SkillToolEntry {
  name: string;
  valid: boolean;
  shadowed: boolean;
  enabled: boolean;
  user_invocable?: boolean | null;
}

export function skillToolNames(
  skills: readonly SkillToolEntry[],
  codeToolsOn: boolean,
  userTexts: readonly string[],
  otherToolsOn = false,
): string[] {
  const usableSkills = skills.filter(
    (skill) => skill.valid && !skill.shadowed && skill.enabled,
  );
  if (codeToolsOn) {
    if (usableSkills.length > 0) return ["read_skill", "create_skill"];
    return userTexts.some((text) => /\bskills?\b/i.test(text)) ? ["create_skill"] : [];
  }
  if (usableSkills.length === 0) return [];
  const usable = new Set(
    usableSkills
      .filter((skill) => skill.user_invocable !== false)
      .map((skill) => skill.name),
  );
  if (otherToolsOn && usable.size > 0) return ["read_skill"];
  // SKILL.md isn't replayed, so scan earlier turns too; don't mask code or quotes, the backend matches literally.
  const mentioned = userTexts.some((text) =>
    Array.from(text.matchAll(SKILL_MENTION_PATTERN)).some((match) =>
      usable.has(match[2] ?? ""),
    ),
  );
  return mentioned ? ["read_skill"] : [];
}
