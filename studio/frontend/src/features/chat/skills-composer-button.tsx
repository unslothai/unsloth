// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* eslint-disable react-refresh/only-export-components */
import "@/i18n/en/surfaces";
import { useState } from "react";
import { toast } from "sonner";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { openAppsPage } from "@/features/connectors";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { MenuTickIcon } from "@/lib/tick-icon";
import { Cancel01Icon, PowerIcon, Scroll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { setChatSkillEnabled, useChatSkills } from "./api/project-skills";
import { refreshSkillsCatalog } from "./api/skills-api";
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

export function SkillsMenuBody({ onClose }: { onClose: () => void }) {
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

  return (
    <>
      <DropdownMenuItem onSelect={() => setSkillsOn(!skillsOn)}>
        <HugeiconsIcon icon={PowerIcon} strokeWidth={2} />
        {t(skillsOn ? "skills.turnOff" : "skills.turnOn")}
      </DropdownMenuItem>
      <DropdownMenuSeparator />
      <DropdownMenuLabel>{t("skills.title")}</DropdownMenuLabel>
      {usable.length === 0 ? (
        <DropdownMenuLabel className="text-muted-foreground text-xs font-normal">
          {t("skills.none")}
        </DropdownMenuLabel>
      ) : null}
      <div className="max-h-[calc(280px*var(--ui-space-scale,1))] overflow-y-auto">
        {usable.map((skill) => (
          <DropdownMenuItem
            key={`${skill.source}:${skill.name}`}
            disabled={pending.has(skill.name)}
            onSelect={(event) => {
              event.preventDefault();
              void toggle(skill.name, !skill.enabled);
            }}
            aria-label={t(skill.enabled ? "skills.disable" : "skills.enable", { name: skill.name })}
            className={skill.enabled ? "text-primary font-medium" : undefined}
          >
            <span className="truncate">{skill.name}</span>
            {skill.enabled ? (
              <HugeiconsIcon icon={MenuTickIcon} strokeWidth={2} className="ml-auto" />
            ) : null}
          </DropdownMenuItem>
        ))}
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
      <DropdownMenuSeparator />
      <DropdownMenuItem
        onSelect={() => {
          onClose();
          openAppsPage({ tab: "skills" });
        }}
      >
        <HugeiconsIcon icon={Scroll01Icon} strokeWidth={2} />
        {t("skills.manage")}
      </DropdownMenuItem>
    </>
  );
}

export function SkillsComposerButton({
  side = "bottom",
}: {
  side?: "top" | "bottom";
} = {}) {
  const t = useT();
  const [menuOpen, setMenuOpen] = useState(false);
  const [skillsOn, setSkillsOn, enabledCount] = useSkillsSwitch();

  // Stays with every skill unticked: only its X or the menu turns Skills off.
  if (!skillsOn && !menuOpen) return null;
  return (
    <DropdownMenu
      open={menuOpen}
      onOpenChange={(open) => {
        setMenuOpen(open);
        if (open) refreshSkillsCatalog();
      }}
    >
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          className="composer-pill-btn"
          data-pill-label={t("skills.title")}
          data-active={enabledCount > 0 ? "true" : "false"}
          aria-label={t("skills.title")}
        >
          <span
            role="button"
            aria-label={t("skills.turnOff")}
            tabIndex={-1}
            onPointerDown={(e) => {
              if (e.currentTarget.closest('[data-pill-compact="true"]')) {
                return;
              }
              e.stopPropagation();
            }}
            onClick={(e) => {
              if (e.currentTarget.closest('[data-pill-compact="true"]')) {
                return;
              }
              e.stopPropagation();
              setSkillsOn(false);
            }}
            className="composer-pill-glyph cursor-pointer"
          >
            <HugeiconsIcon
              icon={Scroll01Icon}
              className="size-[calc(15px*var(--ui-space-scale,1))]"
              strokeWidth={2}
            />
            <HugeiconsIcon icon={Cancel01Icon} className="composer-pill-x" />
          </span>
          <span>{t("skills.title")}</span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={1.5}
            className="composer-pill-caret size-[calc(15px*var(--ui-space-scale,1))]"
          />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        side={side}
        align="start"
        sideOffset={0}
        avoidCollisions={true}
        className="unsloth-plus-menu mcp-menu w-[calc(232px*var(--ui-space-scale,1))]"
      >
        <SkillsMenuBody onClose={() => setMenuOpen(false)} />
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
