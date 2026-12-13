// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PLUS_ITEM_DESCRIPTIONS, PlusItemText, PlusSubContent } from "@/components/assistant-ui/plus-menu-parts";
import { DropdownMenuSub, DropdownMenuSubTrigger } from "@/components/ui/dropdown-menu";
import { McpServerIcon, Scroll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { refreshSkillsCatalog } from "./api/skills-api";
import type { useMcpMenu } from "./mcp-composer-button";
import { SkillsMenuBody, useSkillsSwitch } from "./skills-composer-button";

const SUB_WIDTH = "w-[calc(232px*var(--ui-space-scale,1))]";

/** The + panel's Skills row: the composer pill's Skills menu, as a submenu. Its dialog lives with
 *  the host, outside the panel, which unmounts on close. */
export function PlusSkillsSubmenu({ onManage }: { onManage: () => void }) {
  const [skillsOn, setSkillsOn] = useSkillsSwitch();
  return (
    <DropdownMenuSub onOpenChange={(open) => open && refreshSkillsCatalog()}>
      <DropdownMenuSubTrigger className={skillsOn ? "text-primary font-medium" : undefined}>
        <HugeiconsIcon icon={Scroll01Icon} strokeWidth={2} />
        <PlusItemText label="Skills" description={PLUS_ITEM_DESCRIPTIONS.skills} />
      </DropdownMenuSubTrigger>
      <PlusSubContent collisionPadding={16} className={SUB_WIDTH}>
        {/* Switching a skill on here also turns Skills on, which the pill never needs to. */}
        <SkillsMenuBody onManage={onManage} onEnable={() => setSkillsOn(true)} />
      </PlusSubContent>
    </DropdownMenuSub>
  );
}

/** The + panel's MCP row: the composer pill's MCP menu, as a submenu. `mcp` comes from the host so
 *  its setup dialogs outlive the panel. */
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
  return (
    <DropdownMenuSub onOpenChange={(open) => open && void mcp.refresh()}>
      <DropdownMenuSubTrigger disabled={disabled} className={mcp.active ? "text-primary font-medium" : undefined}>
        <HugeiconsIcon icon={McpServerIcon} strokeWidth={2} />
        <PlusItemText label="MCP" description={disabled ? disabledHint : PLUS_ITEM_DESCRIPTIONS.mcp} />
      </DropdownMenuSubTrigger>
      <PlusSubContent collisionPadding={16} className={SUB_WIDTH}>
        {mcp.renderBody(onClose)}
      </PlusSubContent>
    </DropdownMenuSub>
  );
}
