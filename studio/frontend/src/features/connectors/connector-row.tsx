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
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { CleanIcon, Login03Icon, MoreHorizontalIcon, Settings01Icon, Wifi02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { AppIcon } from "./connector-layout";
import type { ConnectorStatus } from "./connector-model";

export function ConnectorRow({
  server, connectorId, status, source, busy, checking, signingIn, onOpen, onSignIn, onCheck,
  onDelete, onClearData, onEnabledChange,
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
  onClearData: () => void;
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
      className="group/row flex min-w-0 items-center gap-1 rounded-xl px-1.5 transition-colors hover:bg-muted/70 has-[[data-state=open]]:bg-muted/70 dark:hover:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:has-[[data-state=open]]:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] @min-[520px]:gap-2"
    >
      <button
        type="button"
        onClick={onOpen}
        aria-label={`${t("shell.search.footer.open")} ${server.display_name}`}
        className="flex min-w-0 flex-1 items-center gap-4 rounded-xl py-[calc(15px*var(--ui-space-scale,1))] ps-1.5 text-start focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        <AppIcon connectorId={connectorId} name={server.display_name} serverId={server.id} />
        <div className="flex min-w-0 flex-1 flex-col gap-[calc(2px*var(--ui-space-scale,1))]">
          <span className="truncate text-ui-15 leading-ui-20 font-medium" title={server.display_name}>
            {server.display_name}
          </span>
          <ConnectionStatusLine
            status={line}
            wrapDetail={status.tone === "error"}
            className="min-h-[calc(20px*var(--ui-space-scale,1))] flex-wrap items-center overflow-hidden leading-ui-20 [overflow-wrap:anywhere]"
          />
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
          size="icon-sm"
          variant="outline"
          className="size-8 rounded-full text-muted-foreground hover:text-foreground @max-[430px]:hidden"
          disabled={busy || checking}
          onClick={onCheck}
          aria-label={`${t("settings.connectors.check")} · ${server.display_name}`}
          title={t("settings.connectors.check")}
        >
          {checking ? <Spinner className="size-4" /> : <HugeiconsIcon icon={Wifi02Icon} className="size-4" />}
        </Button>
      )}
      <Switch
        className="mx-1 shrink-0"
        checked={server.is_enabled}
        disabled={busy}
        onCheckedChange={onEnabledChange}
        aria-label={`${t("settings.connectors.use")} · ${server.display_name}`}
      />
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            type="button"
            size="icon-sm"
            variant="ghost"
            className="size-9 rounded-full text-muted-foreground hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground data-[state=open]:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] data-[state=open]:text-foreground dark:hover:bg-[rgb(255_255_255_/_calc(0.15*var(--contrast-wash-gain,1)))] dark:data-[state=open]:bg-[rgb(255_255_255_/_calc(0.15*var(--contrast-wash-gain,1)))]"
            disabled={busy}
            aria-label={`${t("library.menu.moreActions")} · ${server.display_name}`}
          >
            {checking && status.action !== "check" ? (
              <Spinner className="size-4" />
            ) : (
              <HugeiconsIcon icon={MoreHorizontalIcon} className="size-5" />
            )}
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" sideOffset={4}>
          <DropdownMenuItem onSelect={onOpen}>
            <HugeiconsIcon icon={Settings01Icon} />
            {t("settings.title")}
          </DropdownMenuItem>
          {needsSignIn ? (
            <DropdownMenuItem disabled={signingIn} onSelect={onSignIn}>
              <HugeiconsIcon icon={Login03Icon} />
              {signInLabel}
            </DropdownMenuItem>
          ) : (
            <DropdownMenuItem disabled={checking || signingIn} onSelect={onCheck}>
              <HugeiconsIcon icon={Wifi02Icon} />
              {t("settings.connectors.check")}
            </DropdownMenuItem>
          )}
          <DropdownMenuItem onSelect={onClearData}>
            <HugeiconsIcon icon={CleanIcon} />
            {t("settings.connectors.clearData")}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem variant="destructive" onSelect={onDelete}>
            <HugeiconsIcon icon={TrashIcon} />
            {t("settings.connectors.remove")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}
