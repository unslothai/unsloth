// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { ConnectionStatusLine } from "@/features/chat";
import type { McpServerConfig } from "@/features/chat";
import { TrashIcon } from "@/lib/hugeicons-derived";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { MoreHorizontalIcon, Wifi02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { ConnectorLogo } from "./connector-layout";
import type { ConnectorStatus } from "./connector-model";

export function ConnectorRow({
  server, connectorId, status, source, busy, checking, signingIn, onOpen, onSignIn, onCheck,
  onDelete, onEnabledChange,
}: {
  server: McpServerConfig;
  connectorId: string | null;
  status: ConnectorStatus;
  source: string;
  busy: boolean;
  checking: boolean;
  signingIn: boolean;
  onOpen: () => void;
  onSignIn: () => void;
  onCheck: () => void;
  onDelete: () => void;
  onEnabledChange: (enabled: boolean) => void;
}) {
  const t = useT();
  const healthy = status.tone === "ok" || status.tone === "muted";
  const line =
    healthy && source ? { ...status, detail: status.detail ? `${status.detail} · ${source}` : source } : status;
  const needsSignIn = status.action === "sign-in" || status.action === "reconnect";
  const signInLabel = status.action === "reconnect" ? t("settings.connectors.expired") : t("settings.connectors.signIn");
  return (
    <div
      data-connector-server={server.id}
      data-connector-enabled={server.is_enabled}
      className="flex min-w-0 items-center gap-1 px-2.5 py-2 @min-[520px]:gap-3"
    >
      <button
        type="button"
        onClick={onOpen}
        aria-label={`${t("shell.search.footer.open")} ${server.display_name}`}
        className="flex min-w-0 flex-1 items-center gap-3 rounded-xl p-1.5 text-start transition-colors hover:bg-muted/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <ConnectorLogo connectorId={connectorId} name={server.display_name} />
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="truncate text-sm font-medium" title={server.display_name}>
            {server.display_name}
          </span>
          <ConnectionStatusLine status={line} className="flex-wrap overflow-hidden [overflow-wrap:anywhere]" />
        </div>
      </button>
      {needsSignIn && (
        <Button
          type="button"
          size="sm"
          variant="outline"
          className="h-8 px-3 text-xs @max-[430px]:hidden"
          disabled={busy || signingIn}
          onClick={onSignIn}
        >
          {signInLabel}
        </Button>
      )}
      {status.action === "check" && (
        <Button
          type="button"
          size="sm"
          variant="outline"
          className="h-8 px-3 text-xs @max-[430px]:hidden"
          disabled={busy || checking}
          onClick={onCheck}
        >
          {t("settings.connectors.check")}
        </Button>
      )}
      {!needsSignIn && (
        <Switch
          aria-label={`${t("settings.connectors.use")} · ${server.display_name}`}
          title={t("settings.connectors.use")}
          checked={server.is_enabled}
          disabled={busy}
          onCheckedChange={onEnabledChange}
        />
      )}
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            type="button"
            size="icon-sm"
            variant="ghost"
            className="size-8 text-muted-foreground"
            disabled={busy}
            aria-label={`${t("library.menu.moreActions")} · ${server.display_name}`}
          >
            {checking ? <Spinner className="size-4" /> : <HugeiconsIcon icon={MoreHorizontalIcon} className="size-4" />}
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" sideOffset={4}>
          <DropdownMenuItem onSelect={onOpen}>{t("settings.mcp.tools.choose")}</DropdownMenuItem>
          {needsSignIn ? (
            <DropdownMenuItem disabled={signingIn} onSelect={onSignIn}>
              {signInLabel}
            </DropdownMenuItem>
          ) : (
            <DropdownMenuItem disabled={checking || signingIn} onSelect={onCheck}>
              <HugeiconsIcon icon={Wifi02Icon} />
              {t("settings.connectors.check")}
            </DropdownMenuItem>
          )}
          <DropdownMenuItem variant="destructive" onSelect={onDelete}>
            <HugeiconsIcon icon={TrashIcon} />
            {t("settings.connectors.remove")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}
