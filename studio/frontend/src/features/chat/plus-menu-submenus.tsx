// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PLUS_ITEM_DESCRIPTIONS, PlusItemText, PlusSubContent } from "@/components/assistant-ui/plus-menu-parts";
import { DropdownMenuSub, DropdownMenuSubTrigger } from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { HugeiconsIcon } from "@hugeicons/react";

import { refreshSkillsCatalog } from "./api/skills-api";
import type { useMcpMenu } from "./mcp-composer-button";
import { useSkillsSwitch } from "./skills-menu-rows";

export function PlusAppsSkillsSubmenu({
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
  const t = useT();
  const [skillsOn] = useSkillsSwitch();
  return (
    <DropdownMenuSub
      onOpenChange={(open) => {
        if (!open) return;
        void mcp.refresh();
        refreshSkillsCatalog();
      }}
    >
      <DropdownMenuSubTrigger disabled={disabled} className={mcp.active || (skillsOn && !disabled) ? "text-primary font-medium" : undefined}>
        <HugeiconsIcon icon={ConnectorPlugIcon} strokeWidth={2} />
        <PlusItemText label={t("settings.tabs.connectors")} description={disabled ? disabledHint : PLUS_ITEM_DESCRIPTIONS.mcp} />
      </DropdownMenuSubTrigger>
      <PlusSubContent collisionPadding={16} className="w-[calc(264px*var(--ui-space-scale,1))]">
        {mcp.renderBody(onClose)}
      </PlusSubContent>
    </DropdownMenuSub>
  );
}
