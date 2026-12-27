// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  createMcpServer, listMcpServers, testMcpServer, updateMcpServer, type McpServerConfig,
} from "@/features/chat";
import type { McpPasteServer } from "@/features/chat/api/mcp-servers-api";

export type Added = { server: McpServerConfig; toolCount: number | null };

export type DraftOutcome =
  | ({ kind: "added" } & Added)
  | { kind: "sign-in" }
  | { kind: "token" }
  | { kind: "failed"; reason: string | null; log: string | null; keys: string[] };

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Tries a server, then saves it. Null when it was cancelled before anything was saved. */
export async function connectDraft(draft: McpPasteServer, { name = draft.name, headers = draft.headers, untested, wanted, onSaving }: {
  name?: string;
  headers?: Record<string, string>;
  untested?: boolean;
  wanted: () => boolean;
  onSaving?: () => void;
}): Promise<DraftOutcome | null> {
  const sent = Object.keys(headers).length ? headers : undefined;
  let toolCount: number | null = null;
  try {
    if (!untested && !draft.turned_off) {
      const probe = await testMcpServer({ url: draft.url, headers: sent });
      if (!wanted()) return null;
      if (!probe.ok) {
        if (probe.offers_sign_in) return { kind: "sign-in" };
        if (probe.needs_token) return { kind: "token" };
        return { kind: "failed", reason: probe.reason ?? probe.error, log: probe.log ?? null, keys: probe.missing_keys ?? [] };
      }
      toolCount = probe.tool_count;
    }
    onSaving?.();
    const saved = draft.exists && (await listMcpServers()).find(
      (server) => server.display_name === draft.name && server.url === draft.url,
    );
    const changes = saved && {
      ...(sent ? { headers: sent } : {}),
      ...(saved.is_enabled || draft.turned_off ? {} : { isEnabled: true }),
    };
    const server = saved && changes
      ? Object.keys(changes).length ? await updateMcpServer(saved.id, changes) : saved
      : await createMcpServer({
          displayName: name, url: draft.url, headers: sent,
          isEnabled: !draft.turned_off,
          disabledTools: draft.disabled_tools, allowedTools: draft.allowed_tools,
        });
    return { kind: "added", server, toolCount };
  } catch (cause) {
    return wanted() ? { kind: "failed", reason: errorText(cause), log: null, keys: [] } : null;
  }
}
