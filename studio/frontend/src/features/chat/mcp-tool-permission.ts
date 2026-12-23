// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { openAppsPage } from "@/features/connectors";
import { translate } from "@/i18n";
import { toast } from "sonner";
import { updateMcpServer } from "./api/mcp-servers-api";
import { splitMcpToolName } from "./utils/mcp-tool-name";

/** Keeps "Always allow" beyond this chat. `realName` is the app's own name for an aliased tool. */
export async function alwaysAllowMcpTool(toolName: string, realName?: string): Promise<void> {
  const parts = splitMcpToolName(toolName);
  if (!parts) return;
  const tool = realName ?? parts.tool;
  try {
    const server = await updateMcpServer(parts.serverId, { toolPermissions: { [tool]: "allow" } });
    toast.success(`${server.display_name} · ${tool}: ${translate("settings.connectors.allowAlways")}`, {
      action: {
        label: translate("settings.connectors.permission"),
        onClick: () => openAppsPage({ serverId: server.id }),
      },
    });
  } catch {
    // The call is allowed for this chat either way; a failed save only means it asks again.
  }
}
