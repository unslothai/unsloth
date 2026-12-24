// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* eslint-disable react-refresh/only-export-components */
import "@/i18n/en/surfaces";
import { useState } from "react";
import { toast } from "sonner";

import { DropdownMenuItem, DropdownMenuLabel } from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import { MenuTickIcon } from "@/lib/tick-icon";
import { HugeiconsIcon } from "@hugeicons/react";

import { setChatSkillEnabled, useChatSkills } from "./api/project-skills";
import { codeToolsOn, useChatRuntimeStore } from "./stores/chat-runtime-store";
import { skillsSwitchedOn, useSkillsSwitchStore } from "./stores/skills-switch-store";

export function useSkillsSwitch(): [on: boolean, setOn: (on: boolean) => void, enabled: number] {
  const { skills } = useChatSkills();
  const on = useSkillsSwitchStore((s) => s.on);
  const setOn = useSkillsSwitchStore((s) => s.setOn);
  const enabledCount = skills.filter(
    (skill) => skill.valid && !skill.shadowed && skill.enabled,
  ).length;
  return [skillsSwitchedOn(on, enabledCount), setOn, enabledCount];
}

export function SkillsMenuRows() {
  const t = useT();
  const { skills, projectId } = useChatSkills();
  const [skillsOn, setSkillsOn] = useSkillsSwitch();
  const toolsOn = useChatRuntimeStore(codeToolsOn);
  const [pending, setPending] = useState<ReadonlySet<string>>(() => new Set());
  const usable = skills.filter((skill) => skill.valid && !skill.shadowed);

  async function toggle(name: string, enabled: boolean) {
    if (pending.has(name)) return;
    setPending((current) => new Set(current).add(name));
    try {
      await setChatSkillEnabled(name, enabled, projectId);
      if (enabled) setSkillsOn(true);
    } catch (cause) {
      toast.error(t("skills.updateError"), {
        description: cause instanceof Error ? cause.message : String(cause),
      });
    } finally {
      setPending((current) => {
        const next = new Set(current);
        next.delete(name);
        return next;
      });
    }
  }

  if (usable.length === 0) {
    return (
      <DropdownMenuLabel className="text-muted-foreground text-xs font-normal">
        {t("skills.none")}
      </DropdownMenuLabel>
    );
  }
  return (
    <>
      <div className="max-h-[calc(220px*var(--ui-space-scale,1))] overflow-y-auto">
        {usable.map((skill) => {
          const ticked = skillsOn && skill.enabled;
          return (
            <DropdownMenuItem
              key={`${skill.source}:${skill.name}`}
              disabled={pending.has(skill.name)}
              onSelect={(event) => {
                event.preventDefault();
                void toggle(skill.name, !ticked);
              }}
              aria-label={t(ticked ? "skills.disable" : "skills.enable", { name: skill.name })}
              className={ticked ? "text-primary font-medium" : undefined}
            >
              <span className="truncate">{skill.name}</span>
              {ticked ? (
                <HugeiconsIcon icon={MenuTickIcon} strokeWidth={2} className="ml-auto" />
              ) : null}
            </DropdownMenuItem>
          );
        })}
      </div>
      {projectId ? (
        <DropdownMenuLabel className="text-muted-foreground text-xs font-normal">
          {t("skills.projectOnly")}
        </DropdownMenuLabel>
      ) : null}
      {skillsOn && !toolsOn && usable.some((skill) => skill.enabled) ? (
        <DropdownMenuLabel className="text-muted-foreground text-xs font-normal">
          {t("skills.needsTools", { tools: t("settings.chat.menu.tools") })}
        </DropdownMenuLabel>
      ) : null}
    </>
  );
}
