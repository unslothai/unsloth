// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { McpServerIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useState } from "react";
import {
  PLUS_ITEM_DESCRIPTIONS,
  PlusItemText,
  PlusSubContent,
  afterPlusPanelCloses,
  plusOffText,
} from "@/components/assistant-ui/plus-menu-parts";
import { DropdownMenuItem, DropdownMenuSub, DropdownMenuSubTrigger } from "@/components/ui/dropdown-menu";
import { type McpServerConfig, listMcpServers, useMcpServersDialogStore } from "@/features/chat";
import { useT } from "@/i18n";
import { CursorInWindowIcon } from "@/lib/browser-use-icon";
import { useClawSettings } from "../settings/use-claw-settings";

const matches = (query: string, ...words: string[]) =>
  !query || words.some((word) => word.toLowerCase().includes(query.toLowerCase()));

/** Chat's Browser use and MCP rows, bound to the agent's own settings instead of the chat's. */
export function ClawMenuTools({ query }: { query: string }): ReactElement | null {
  const t = useT();
  const { settings, save } = useClawSettings();
  const [servers, setServers] = useState<McpServerConfig[] | null>(null);
  useEffect(() => {
    listMcpServers().then(setServers, () => setServers([]));
  }, []);
  if (!settings) return null;
  const browserOn = settings.browser.chat;
  const browserLabel = t("settings.chat.menu.browserUse");
  const mcpOn = settings.mcp.chat.length > 0;
  const toggleServer = (id: string) => {
    const current = settings.mcp.chat;
    void save({ mcp: { chat: current.includes(id) ? current.filter((entry) => entry !== id) : [...current, id] } });
  };
  return (
    <>
      {matches(query, browserLabel, "browser web agent click") ? (
        <DropdownMenuItem
          className={browserOn ? "text-primary font-medium" : undefined}
          onSelect={() => void save({ browser: { chat: query ? true : !browserOn } })}
        >
          <HugeiconsIcon icon={CursorInWindowIcon} strokeWidth={2} />
          <PlusItemText
            label={browserLabel}
            description={browserOn ? plusOffText("Browser use") : PLUS_ITEM_DESCRIPTIONS.browserUse}
          />
        </DropdownMenuItem>
      ) : null}
      {matches(query, "MCP", "servers plugins connectors") ? (
        <DropdownMenuSub>
          <DropdownMenuSubTrigger className={mcpOn ? "text-primary font-medium" : undefined}>
            <HugeiconsIcon icon={McpServerIcon} strokeWidth={2} />
            <PlusItemText label="MCP" description={PLUS_ITEM_DESCRIPTIONS.mcp} />
          </DropdownMenuSubTrigger>
          <PlusSubContent collisionPadding={16} className="w-[calc(260px*var(--ui-space-scale,1))]">
            {(servers ?? []).map((server) => {
              const on = settings.mcp.chat.includes(server.id);
              return (
                <DropdownMenuItem
                  key={server.id}
                  className={on ? "text-primary font-medium" : undefined}
                  onSelect={(event) => {
                    event.preventDefault();
                    toggleServer(server.id);
                  }}
                >
                  <HugeiconsIcon icon={McpServerIcon} strokeWidth={2} />
                  <PlusItemText label={server.display_name} description={on ? plusOffText(server.display_name) : undefined} />
                </DropdownMenuItem>
              );
            })}
            <DropdownMenuItem
              onSelect={() => afterPlusPanelCloses(() => useMcpServersDialogStore.getState().setOpen(true))}
            >
              <PlusItemText
                label={servers?.length === 0 ? t("claw.settings.mcp.add") : t("claw.settings.mcp.manage")}
              />
            </DropdownMenuItem>
          </PlusSubContent>
        </DropdownMenuSub>
      ) : null}
    </>
  );
}
