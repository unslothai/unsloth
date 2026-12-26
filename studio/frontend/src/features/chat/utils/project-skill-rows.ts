// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Skill = { name: string; description: string; enabled: boolean; valid: boolean; shadowed: boolean };

export interface ProjectSkillRow {
  name: string;
  description: string;
  fromFolder: boolean;
  chosen: boolean;
  on: boolean;
}

export function withSkillChoices(
  saved: Readonly<Record<string, boolean>> | undefined,
  changes: Readonly<Record<string, boolean | null>>,
): Record<string, boolean> {
  const entries = Object.entries({ ...saved, ...changes });
  return Object.fromEntries(entries.filter((entry): entry is [string, boolean] => entry[1] !== null));
}

/** Mirrors backend: a folder skill hides your same-named one. */
export function projectSkillRows(
  yours: readonly Skill[],
  inFolder: readonly Skill[],
  choices: Readonly<Record<string, boolean>>,
): ProjectSkillRow[] {
  const taken = new Set(inFolder.map((skill) => skill.name));
  const row = (skill: Skill, fromFolder: boolean): ProjectSkillRow => ({
    name: skill.name,
    description: skill.description,
    fromFolder,
    chosen: skill.name in choices,
    on: choices[skill.name] ?? (fromFolder || skill.enabled),
  });
  return [
    ...inFolder.map((skill) => row(skill, true)),
    ...yours.filter((skill) => skill.valid && !skill.shadowed && !taken.has(skill.name)).map((skill) => row(skill, false)),
  ];
}
