// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Clock01Icon,
  ComputerTerminal01Icon,
  ImageIcon,
  Scroll01Icon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ReactElement, useContext } from "react";
import {
  ChatMenuOrderList,
  type ItemMeta,
  MenuPrefsContext,
  PlusMenuLookRows,
} from "@/features/settings/components/chat-menu-order-list";
import { SettingsResetButton } from "@/features/settings/components/settings-reset-button";
import { type TranslationKey, useT } from "@/i18n";
import { CursorInWindowIcon } from "@/lib/browser-use-icon";
import { FileSearchIcon } from "@/lib/hugeicons-derived";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { type AgentMenuItemId, agentMenuAtDefaults, useAgentMenuPrefsStore } from "../menu-prefs-store";
import { CARD_FILL, PlainSectionsContext, SETTINGS_CARD, SettingsSection } from "./settings-ui";

const ITEMS: [AgentMenuItemId, TranslationKey, IconSvgElement][] = [
  ["chatWithFiles", "claw.settings.studio.knowledge", FileSearchIcon],
  ["skills", "skills.title", Scroll01Icon],
  ["browserUse", "settings.chat.menu.browserUse", CursorInWindowIcon],
  ["mcp", "settings.chat.menu.connectedApps", ConnectorPlugIcon],
  ["createImage", "settings.chat.menu.createImage", ImageIcon],
  ["deepResearch", "settings.chat.menu.deepResearch", Telescope02Icon],
  ["scheduleJob", "claw.menu.scheduleJob", Clock01Icon],
  ["commands", "claw.menu.commands", ComputerTerminal01Icon],
];

export function useAgentMenuHeadings(): Record<string, string> {
  const t = useT();
  return { "heading:add": t("settings.chat.menu.groupAdd"), "heading:tools": t("settings.chat.menu.groupTools") };
}

export function AgentMenuSection(): ReactElement {
  const t = useT();
  const pristine = useAgentMenuPrefsStore(agentMenuAtDefaults);
  const reset = useAgentMenuPrefsStore((state) => state.resetMenu);
  const headings = useAgentMenuHeadings();
  const plain = useContext(PlainSectionsContext);
  const card = plain ? undefined : `rounded-2xl border-0 ${CARD_FILL}`;
  const source = { usePrefs: useAgentMenuPrefsStore, headings, card };
  const items: Record<string, ItemMeta> = Object.fromEntries(
    ITEMS.map(([id, label, icon]) => [id, { label: t(label), icon: <HugeiconsIcon icon={icon} strokeWidth={2} /> }]),
  );
  return (
    <SettingsSection
      title={t("claw.settings.menu.title")}
      description={t("claw.settings.menu.description")}
      anchor="menu"
      card={false}
      aside={
        <SettingsResetButton
          size="sm"
          variant={plain ? "outline" : "ghost"}
          pristine={pristine}
          label={t("settings.chat.menu.reset")}
          onReset={reset}
          // As tall as the title line, so showing it doesn't move the settings below.
          className={
            plain
              ? undefined
              : "-my-1 -me-2.5 h-7 rounded-full px-2.5 text-ui-13 text-muted-foreground hover:text-foreground"
          }
        />
      }
    >
      <MenuPrefsContext.Provider value={source}>
        <div className={plain ? undefined : `mt-2 ${SETTINGS_CARD}`}>
          <PlusMenuLookRows />
        </div>
        <div className="pt-3">
          <ChatMenuOrderList items={items} />
        </div>
      </MenuPrefsContext.Provider>
    </SettingsSection>
  );
}
