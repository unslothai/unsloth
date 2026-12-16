// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import {
  type SkillRecord,
  refreshSkillsCatalog,
  useSkillsCatalog,
} from "@/features/chat";
import { Scroll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type RefObject, useEffect, useMemo } from "react";
import { PlusItemText } from "./plus-menu-parts";
import {
  mentionableSkills,
  rankMentionSkills,
  skillMentionText,
} from "./skill-mention-token";

const MAX_SKILL_ROWS = 5;

/** Skills a + menu search (or an @ token) matches; none until something is typed. */
export function usePlusSkillMatches(
  query: string,
  enabled: boolean,
): SkillRecord[] {
  const { skills } = useSkillsCatalog();
  // A fresh search re-reads the folders (throttled), so a skill written since page load is offered.
  const searching = enabled && query !== "";
  useEffect(() => {
    if (searching) refreshSkillsCatalog();
  }, [searching]);
  return useMemo(
    () =>
      enabled && query
        ? rankMentionSkills(mentionableSkills(skills), query, MAX_SKILL_ROWS)
        : [],
    [enabled, query, skills],
  );
}

/** Picking inserts the @name mention the send path reads; the search already took the typed query out. */
export function PlusSkillRows({
  skills,
  inputRef,
  setText,
}: {
  skills: readonly SkillRecord[];
  inputRef: RefObject<HTMLTextAreaElement | null>;
  setText: (text: string) => void;
}) {
  return skills.map((skill) => (
    <DropdownMenuItem
      key={`skill:${skill.name}`}
      onSelect={() => {
        const input = inputRef.current;
        const next = skillMentionText(input?.value ?? "", skill.name);
        setText(next);
        requestAnimationFrame(() => {
          input?.focus();
          input?.setSelectionRange(next.length, next.length);
        });
      }}
    >
      <HugeiconsIcon icon={Scroll01Icon} strokeWidth={1.75} />
      <PlusItemText label={skill.name} description={skill.description} />
    </DropdownMenuItem>
  ));
}
