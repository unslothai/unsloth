// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PLUS_ITEM_DESCRIPTIONS, PlusItemText, PlusSubContent } from "@/components/assistant-ui/plus-menu-parts";
import {
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import { McpServerIcon, Scroll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { refreshSkillsCatalog } from "./api/skills-api";
import type { useMcpMenu } from "./mcp-composer-button";
import { SkillsMenuBody, useSkillsSwitch } from "./skills-composer-button";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";

const SUB_WIDTH = "w-[calc(232px*var(--ui-space-scale,1))]";

/** Its dialog lives with the host: the panel unmounts on close. */
export function PlusSkillsSubmenu({ onManage, disabled }: { onManage: () => void; disabled?: boolean }) {
  const t = useT();
  const [skillsOn, setSkillsOn] = useSkillsSwitch();
  return (
    <DropdownMenuSub onOpenChange={(open) => open && refreshSkillsCatalog()}>
      <DropdownMenuSubTrigger disabled={disabled} className={skillsOn ? "text-primary font-medium" : undefined}>
        <HugeiconsIcon icon={Scroll01Icon} strokeWidth={2} />
        <PlusItemText label="Skills" description={PLUS_ITEM_DESCRIPTIONS.skills} />
      </DropdownMenuSubTrigger>
      <PlusSubContent collisionPadding={16} className={SUB_WIDTH}>
        {/* After the pill's X, the ticked skills come back without touching the catalog. */}
        {skillsOn ? null : (
          <>
            <DropdownMenuItem onSelect={() => setSkillsOn(true)}>{t("skills.turnOn")}</DropdownMenuItem>
            <DropdownMenuSeparator />
          </>
        )}
        {/* Switching a skill on here also turns Skills on, which the pill never needs to. */}
        <SkillsMenuBody onManage={onManage} onEnable={() => setSkillsOn(true)} />
      </PlusSubContent>
    </DropdownMenuSub>
  );
}

export function PlusMcpSubmenu({
  mcp,
  onClose,
  disabled,
  disabledHint,
}: {
  mcp: ReturnType<typeof useMcpMenu>;
  onClose: () => void;
  disabled: boolean;
  disabledHint?: string;
}) {
  const chatOn = useChatRuntimeStore((s) => s.mcpEnabledForChat);
  return (
    <DropdownMenuSub onOpenChange={(open) => open && void mcp.refresh()}>
      <DropdownMenuSubTrigger disabled={disabled} className={mcp.active ? "text-primary font-medium" : undefined}>
        <HugeiconsIcon icon={McpServerIcon} strokeWidth={2} />
        <PlusItemText label="MCP" description={disabled ? disabledHint : PLUS_ITEM_DESCRIPTIONS.mcp} />
      </DropdownMenuSubTrigger>
      <PlusSubContent collisionPadding={16} className={SUB_WIDTH}>
        {chatOn ? null : (
          <>
            <DropdownMenuItem onSelect={() => mcp.setMcpEnabledForChat(true)}>Turn on MCP</DropdownMenuItem>
            <DropdownMenuSeparator />
          </>
        )}
        {mcp.renderBody(onClose)}
      </PlusSubContent>
    </DropdownMenuSub>
  );
}
