// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { type ReactNode, useState } from "react";
import type { EditorMcpId, McpServerConfig } from "./api/mcp-servers-api";
import { BlenderMcpSetup } from "./blender-mcp-setup";
import { EDITOR_MCP } from "./editor-mcp-catalog";
import { EditorMcpSetup } from "./editor-mcp-setup";
import { EditorLogo } from "./editor-preview/editor-logo";

export type ManagedAppId = "blender" | EditorMcpId;

export function ManagedAppDialog({ app, servers, onClose, children }: {
  app: ManagedAppId | null;
  servers: McpServerConfig[];
  onClose: () => void;
  children?: (app: ManagedAppId, busy: boolean) => ReactNode;
}) {
  const [busy, setBusy] = useState(false);
  const [shown, setShown] = useState<ManagedAppId>("blender");
  if (app && app !== shown) setShown(app);
  const name = shown === "blender" ? "Blender" : EDITOR_MCP[shown].name;
  return (
    <Dialog open={app !== null} onOpenChange={(open) => !open && !busy && onClose()}>
      <DialogContent className="max-w-lg max-h-[85dvh] overflow-y-auto" showCloseButton={!busy} data-managed-app={shown}>
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <EditorLogo editor={shown} className="size-5" />
            {name} MCP
          </DialogTitle>
          <DialogDescription>Let the model control {name} through MCP.</DialogDescription>
        </DialogHeader>
        {app && children?.(app, busy)}
        {app === "blender" ? (
          <BlenderMcpSetup servers={servers} disabled={false} onBusyChange={setBusy} onClose={onClose} />
        ) : app ? (
          <EditorMcpSetup key={app} editorId={app} servers={servers} onBusyChange={setBusy} onClose={onClose} />
        ) : null}
      </DialogContent>
    </Dialog>
  );
}
