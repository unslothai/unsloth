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
import { type RefObject, useEffect, useMemo, useState } from "react";
import { PlusItemText } from "./plus-menu-parts";
import {
  mentionableSkills,
  rankMentionSkills,
  skillMentionText,
} from "./skill-mention-token";

const MAX_SKILL_ROWS = 5;

export function usePlusSkillMatches(
  query: string,
  enabled: boolean,
): { matches: SkillRecord[]; pending: boolean } {
  const { skills, loading } = useSkillsCatalog();
  const searching = enabled && query !== "";
  const [settled, setSettled] = useState(false);
  useEffect(() => {
    if (!searching) {
      setSettled(false);
      return;
    }
    refreshSkillsCatalog();
  }, [searching]);
  useEffect(() => {
    if (searching && !loading) setSettled(true);
  }, [searching, loading]);
  // An empty query lists the first enabled skills, for the menu's Skills section.
  const matches = useMemo(
    () =>
      enabled && query
        ? rankMentionSkills(mentionableSkills(skills), query, MAX_SKILL_ROWS)
        : enabled
          ? mentionableSkills(skills).slice(0, MAX_SKILL_ROWS)
          : [],
    [enabled, query, skills],
  );
  // A pending refresh may still bring the match.
  return { matches, pending: searching && (!settled || loading) };
}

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
