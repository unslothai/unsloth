// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PlusItemText, PLUS_ITEM_DESCRIPTIONS, usePlusToggle } from "@/components/assistant-ui/plus-menu-parts";
import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import { Brain03Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useChatMemorySwitch } from "./hooks/use-chat-memory-switch";

export function MemoryMenuItem({
  threadId,
  pairId,
  temporary,
}: {
  threadId?: string;
  pairId?: string;
  temporary?: boolean;
}) {
  const t = useT();
  const { on, offHere, projectOff, incognito, disabled, toggle } = useChatMemorySwitch(
    { threadId, pairId },
    { temporary },
  );
  const keepOn = usePlusToggle();
  return (
    <DropdownMenuItem
      disabled={disabled}
      className={on ? "text-primary font-medium" : undefined}
      onSelect={() => {
        if (!(on && keepOn(on))) toggle();
      }}
    >
      <HugeiconsIcon icon={Brain03Icon} strokeWidth={2} />
      <PlusItemText
        label={t("settings.chat.menu.memory")}
        description={
          incognito
            ? "Off in temporary chats"
            : projectOff
              ? "Off for this project"
              : on
                ? t("chatExtras.memoryMenu.turnOffHere")
                : offHere
                  ? t("chatExtras.memoryMenu.offHere")
                  : PLUS_ITEM_DESCRIPTIONS.memory
        }
      />
    </DropdownMenuItem>
  );
}
