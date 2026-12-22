// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactElement, useEffect, useRef, useState } from "react";
import {
  type McpToolSetting,
  loadMcpAccess,
  updateMcpTools,
} from "../api/mcp-access";
import { McpToolsDialog } from "./mcp-tools-dialog";

/** Settings > Coding Agents' tool list; the chat's Unsloth server honors it too. */
export function StudioMcpToolsDialog({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}): ReactElement | null {
  const [tools, setTools] = useState<McpToolSetting[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const saveRequest = useRef(0);

  useEffect(() => {
    if (!open) {
      return;
    }
    let live = true;
    setError(null);
    loadMcpAccess().then(
      (next) => live && setTools(next.tools),
      (err) => live && setError(err instanceof Error ? err.message : String(err)),
    );
    return () => {
      live = false;
    };
  }, [open]);

  const save = async (states: Record<string, boolean>) => {
    const request = ++saveRequest.current;
    setError(null);
    setTools((current) =>
      current?.map((tool) =>
        Object.hasOwn(states, tool.name) ? { ...tool, enabled: states[tool.name] } : tool,
      ) ?? current,
    );
    try {
      const next = await updateMcpTools(states);
      if (request === saveRequest.current) {
        setTools(next.tools);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      const next = await loadMcpAccess().catch(() => null);
      if (next && request === saveRequest.current) {
        setTools(next.tools);
      }
    }
  };

  // A failed first load still opens, with the error, so the click is not lost.
  if (!(tools || error)) {
    return null;
  }
  return (
    <McpToolsDialog
      open={open}
      onOpenChange={onOpenChange}
      tools={tools ?? []}
      error={error}
      onSave={(states) => void save(states)}
    />
  );
}
