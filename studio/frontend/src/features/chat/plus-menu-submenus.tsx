// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  PlusItemText,
  PlusSubContent,
  plusOffText,
  usePlusToggle,
} from "@/components/assistant-ui/plus-menu-parts";
import {
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import { McpServerIcon, Scroll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";
import { toast } from "sonner";

import { type McpServerConfig, listMcpServers, updateMcpServer } from "./api/mcp-servers-api";
import { refreshSkillsCatalog, setSkillEnabled, useSkillsCatalog } from "./api/skills-api";
import { ChatSkillsDialog } from "./components/chat-skills-dialog";
import { normalizeMcpUrl } from "./mcp-server-url";
import { useSkillsSwitch } from "./skills-composer-button";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { useMcpServersDialogStore } from "./stores/mcp-servers-dialog-store";

const SUB_CLASS = "unsloth-plus-menu composer-plus-menu w-[calc(300px*var(--ui-space-scale,1))]";

/** The + panel's Skills row: a submenu with the on/off switch, each skill, and Manage. */
export function PlusSkillsSubmenu() {
  const t = useT();
  const { skills } = useSkillsCatalog();
  const [skillsOn, setSkillsOn] = useSkillsSwitch();
  const toggle = usePlusToggle();
  const [pending, setPending] = useState<ReadonlySet<string>>(() => new Set());
  const [dialogOpen, setDialogOpen] = useState(false);
  const usable = skills.filter((skill) => skill.valid && !skill.shadowed);

  async function setSkill(name: string, enabled: boolean) {
    if (pending.has(name)) return;
    setPending((current) => new Set(current).add(name));
    try {
      await setSkillEnabled(name, enabled);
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
      <DropdownMenuSub onOpenChange={(open) => open && refreshSkillsCatalog()}>
        <DropdownMenuSubTrigger className={skillsOn ? "text-primary font-medium" : undefined}>
          <HugeiconsIcon icon={Scroll01Icon} strokeWidth={2} />
          <PlusItemText label="Skills" description="Choose which skills load" />
        </DropdownMenuSubTrigger>
        <PlusSubContent collisionPadding={16} className={SUB_CLASS}>
          <DropdownMenuItem onSelect={() => setSkillsOn(toggle(skillsOn))}>
            <PlusItemText label={skillsOn ? plusOffText("Skills") : "Turn skills on"} />
          </DropdownMenuItem>
          {usable.length > 0 ? <DropdownMenuLabel className="plus-menu-sub-label">Skills</DropdownMenuLabel> : null}
          {usable.map((skill) => (
            <DropdownMenuItem
              key={`${skill.source}:${skill.name}`}
              disabled={pending.has(skill.name)}
              className={skill.enabled ? "text-primary font-medium" : undefined}
              aria-label={t(skill.enabled ? "skills.disable" : "skills.enable", { name: skill.name })}
              // Stays open so several can be switched in one go.
              onSelect={(event) => {
                event.preventDefault();
                void setSkill(skill.name, !skill.enabled);
              }}
            >
              <span className="truncate">{skill.name}</span>
            </DropdownMenuItem>
          ))}
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={() => setDialogOpen(true)}>{t("skills.manage")}</DropdownMenuItem>
        </PlusSubContent>
      </DropdownMenuSub>
      <ChatSkillsDialog open={dialogOpen} onOpenChange={setDialogOpen} />
    </>
  );
}

// Studio's own servers ride along with every chat; the list is for the ones the user added.
const INTERNAL_MCP_URLS = new Set(["studio:tools", "studio:decisions"]);

/** The + panel's MCP row: a submenu with the on/off switch, each configured server, and Manage. */
export function PlusMcpSubmenu({ disabled, disabledHint }: { disabled: boolean; disabledHint?: string }) {
  const mcpOn = useChatRuntimeStore((s) => s.mcpEnabledForChat);
  const setMcpOn = useChatRuntimeStore((s) => s.setMcpEnabledForChat);
  const toggle = usePlusToggle();
  const [servers, setServers] = useState<McpServerConfig[] | null>(null);
  const [pending, setPending] = useState<ReadonlySet<string>>(() => new Set());
  const listed = (servers ?? []).filter((server) => !INTERNAL_MCP_URLS.has(normalizeMcpUrl(server.url)));
  const on = mcpOn && !disabled;

  async function setServer(server: McpServerConfig, enabled: boolean) {
    if (pending.has(server.id)) return;
    setPending((current) => new Set(current).add(server.id));
    try {
      const next = await updateMcpServer(server.id, { isEnabled: enabled });
      setServers((current) => (current ?? []).map((s) => (s.id === next.id ? next : s)));
      if (enabled) setMcpOn(true);
    } catch (err) {
      toast.error("Failed to update MCP server", {
        description: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setPending((current) => {
        const next = new Set(current);
        next.delete(server.id);
        return next;
      });
    }
  }

  return (
    <DropdownMenuSub
      onOpenChange={(open) => {
        if (open) void listMcpServers({}).then(setServers, () => setServers([]));
      }}
    >
      <DropdownMenuSubTrigger disabled={disabled} className={on ? "text-primary font-medium" : undefined}>
        <HugeiconsIcon icon={McpServerIcon} strokeWidth={2} />
        <PlusItemText label="MCP" description={disabled ? disabledHint : "Choose servers"} />
      </DropdownMenuSubTrigger>
      <PlusSubContent collisionPadding={16} className={SUB_CLASS}>
        <DropdownMenuItem onSelect={() => setMcpOn(toggle(mcpOn))}>
          <PlusItemText label={on ? plusOffText("MCP") : "Turn MCP on"} />
        </DropdownMenuItem>
        {listed.length > 0 ? <DropdownMenuLabel className="plus-menu-sub-label">Servers</DropdownMenuLabel> : null}
        {listed.map((server) => (
          <DropdownMenuItem
            key={server.id}
            disabled={pending.has(server.id)}
            className={server.is_enabled ? "text-primary font-medium" : undefined}
            onSelect={(event) => {
              event.preventDefault();
              void setServer(server, !server.is_enabled);
            }}
          >
            <span className="truncate">{server.display_name}</span>
          </DropdownMenuItem>
        ))}
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={() => useMcpServersDialogStore.getState().setOpen(true)}>
          Manage MCP servers
        </DropdownMenuItem>
      </PlusSubContent>
    </DropdownMenuSub>
  );
}
