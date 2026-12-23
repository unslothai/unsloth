// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { openAppsPage } from "@/features/connectors";
import { translate } from "@/i18n";
import { toast } from "sonner";
import { listMcpServers, updateMcpServer } from "./api/mcp-servers-api";
import { splitMcpToolName } from "./utils/mcp-tool-name";

export async function alwaysAllowMcpTool(toolName: string, realName?: string): Promise<void> {
  const parts = splitMcpToolName(toolName);
  if (!parts) return;
  const tool = realName ?? parts.tool;
  try {
    // A managed app's tool carries its built-in name, not its row's id.
    const row = (await listMcpServers()).find((item) => item.id === parts.serverId || item.builtin_id === parts.serverId);
    const server = await updateMcpServer(row?.id ?? parts.serverId, { toolPermissions: { [tool]: "allow" } });
    toast.success(`${server.display_name} · ${tool}: ${translate("settings.connectors.allowAlways")}`, {
      action: {
        label: translate("settings.connectors.permission"),
        onClick: () => openAppsPage({ serverId: server.id }),
      },
    });
  } catch {
  }
}
