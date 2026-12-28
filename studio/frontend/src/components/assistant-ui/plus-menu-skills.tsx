// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { type SkillRecord, getSkillManifest, refreshSkillsCatalog } from "@/features/chat";
import { setChatSkillEnabled, useChatSkills } from "@/features/chat/api/project-skills";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { noteRecentSkills, useRecentSkills } from "@/features/chat/api/recent-skills";
import { useSkillsSwitchStore } from "@/features/chat/stores/skills-switch-store";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { PlusSignIcon, Scroll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type RefObject, useEffect, useMemo, useState } from "react";
import { PlusItemText } from "./plus-menu-parts";
import {
  rankMentionSkills,
  skillMentionText,
} from "./skill-mention-token";

const MAX_SKILL_ROWS = 5;

export function usePlusSkillMatches(
  query: string,
  enabled: boolean,
  browse = enabled,
  pasting = false,
): { matches: SkillRecord[]; pending: boolean } {
  const { skills, loading } = useChatSkills();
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
  const matches = useMemo(() => {
    const usable = skills.filter((skill) => skill.valid && !skill.shadowed && skill.user_invocable !== false);
    if (pasting) return usable.filter((skill) => skill.name.includes(query.toLowerCase())).slice(0, MAX_SKILL_ROWS);
    if (query) return enabled ? rankMentionSkills(usable, query, MAX_SKILL_ROWS) : [];
    if (!browse) return [];
    const rank = (skill: SkillRecord) => {
      const at = recent.indexOf(skill.name);
      return at >= 0 ? at : recent.length + (skill.enabled ? 0 : 1);
    };
    return usable
      .map((skill, index) => ({ skill, index, rank: rank(skill) }))
      .sort((a, b) => a.rank - b.rank || a.index - b.index)
      .slice(0, MAX_SKILL_ROWS)
      .map(({ skill }) => skill);
  }, [enabled, browse, pasting, query, skills, recent]);
  // A pending refresh may still bring the match.
  return { matches, pending: searching && (!settled || loading) };
}

export function PlusSkillRows({
  skills,
  inputRef,
  setText,
  pasting = false,
}: {
  skills: readonly SkillRecord[];
  inputRef: RefObject<HTMLTextAreaElement | null>;
  setText: (text: string) => void;
  pasting?: boolean;
}) {
  const t = useT();
  const paste = async (name: string) => {
    const input = inputRef.current;
    const before = input?.value ?? "";
    try {
      const { instructions } = await getSkillManifest(name, useChatRuntimeStore.getState().activeProjectId);
      if (input && input.value !== before) return;
      setText(`${before}${instructions.trim()}`);
      requestAnimationFrame(() => {
        input?.focus();
        input?.setSelectionRange(input.value.length, input.value.length);
      });
    } catch (cause) {
      toast.error(cause instanceof Error ? cause.message : String(cause));
    }
  };
  return skills.map((skill) => (
    <DropdownMenuItem
      key={`skill:${skill.name}`}
      onSelect={() => {
        noteRecentSkills([skill.name]);
        if (pasting) return void paste(skill.name);
        // Off, the switch drops every skill tool, so the mention would load nothing.
        if (useSkillsSwitchStore.getState().on === false) useSkillsSwitchStore.getState().setOn(true);
        if (!skill.enabled) {
          void setChatSkillEnabled(skill.name, true, useChatRuntimeStore.getState().activeProjectId).catch((cause: unknown) =>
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
          pasting ? t("skills.pasteText") : skill.description ? (
            <span className="block max-w-[calc(240px*var(--ui-space-scale,1))] truncate">{skill.description}</span>
          ) : undefined
        }
      />
    </DropdownMenuItem>
  ));
}

/** Closes the Skills section, so an empty catalog still shows where to add one. */
export function PlusAddSkillRow({ onAdd }: { onAdd: () => void }) {
  const t = useT();
  return (
    <DropdownMenuItem data-plus-add-skill="" onSelect={onAdd}>
      <HugeiconsIcon icon={PlusSignIcon} strokeWidth={2} />
      <PlusItemText label={t("chatComposer.addSkill")} />
    </DropdownMenuItem>
  );
}
