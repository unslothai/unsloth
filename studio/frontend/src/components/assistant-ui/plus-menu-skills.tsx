// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import {
  type SkillRecord,
  refreshSkillsCatalog,
  setSkillEnabled,
  useSkillsCatalog,
} from "@/features/chat";
import { noteRecentSkills, useRecentSkills } from "@/features/chat/api/recent-skills";
import { toast } from "@/lib/toast";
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

/** `browse` gates the no-query list on its own: it shows switched-off skills, so it ignores the Skills switch. */
export function usePlusSkillMatches(
  query: string,
  enabled: boolean,
  browse = enabled,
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
  const recent = useRecentSkills();
  // An empty query lists the menu's Skills section: recently used or created first, switched off ones
  // included (picking one switches it on), then enabled ones in catalog order.
  const matches = useMemo(() => {
    if (query) return enabled ? rankMentionSkills(mentionableSkills(skills), query, MAX_SKILL_ROWS) : [];
    if (!browse) return [];
    const usable = skills.filter((skill) => skill.valid && !skill.shadowed && skill.user_invocable !== false);
    const rank = (skill: SkillRecord) => {
      const at = recent.indexOf(skill.name);
      return at >= 0 ? at : recent.length + (skill.enabled ? 0 : 1);
    };
    return usable
      .map((skill, index) => ({ skill, index, rank: rank(skill) }))
      .sort((a, b) => a.rank - b.rank || a.index - b.index)
      .slice(0, MAX_SKILL_ROWS)
      .map(({ skill }) => skill);
  }, [enabled, browse, query, skills, recent]);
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
        noteRecentSkills([skill.name]);
        if (!skill.enabled) {
          void setSkillEnabled(skill.name, true).catch((cause: unknown) =>
            toast.error(cause instanceof Error ? cause.message : String(cause)),
          );
        }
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
      <PlusItemText
        label={skill.name}
        description={
          skill.description ? (
            // Skill descriptions run to a paragraph; a short clip keeps the row a glance.
            <span className="block max-w-[calc(240px*var(--ui-space-scale,1))] truncate">{skill.description}</span>
          ) : undefined
        }
      />
    </DropdownMenuItem>
  ));
}
