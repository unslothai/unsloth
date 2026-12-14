// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { ConnectionStatusLine } from "@/features/chat";
import type { McpServerConfig } from "@/features/chat";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { Wifi02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { ConnectorLogo } from "./connector-logo";
import type { ConnectorStatus } from "./connector-model";

export function ConnectorRow({
  server,
  connectorId,
  status,
  source,
  busy,
  checking,
  signingIn,
  onOpen,
  onSignIn,
  onCheck,
  onDelete,
  onEnabledChange,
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
    healthy && source
      ? { ...status, detail: status.detail ? `${status.detail} · ${source}` : source }
      : status;
  const needsSignIn = status.action === "sign-in" || status.action === "reconnect";
  return (
    <div
      data-connector-server={server.id}
      data-connector-enabled={server.is_enabled}
      className="group grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-x-6 gap-y-2 py-3 max-sm:grid-cols-1"
    >
      <button
        type="button"
        onClick={onOpen}
        aria-label={`${t("shell.search.footer.open")} ${server.display_name}`}
        className={cn(
          "flex min-w-0 items-center gap-2.5 rounded-md text-left focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
          !server.is_enabled && "opacity-60",
        )}
      >
        <ConnectorLogo connectorId={connectorId} name={server.display_name} />
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <div className="flex min-w-0 items-center gap-2">
            <span className="truncate text-sm font-medium text-foreground">
              {server.display_name}
            </span>
            {connectorId ? null : (
              <span className="shrink-0 rounded-full border border-border/70 px-1.5 py-0.5 text-ui-10 leading-none text-muted-foreground">
                {t("settings.connectors.custom")}
              </span>
            )}
          </div>
          <ConnectionStatusLine status={line} />
        </div>
      </button>
      <div className="flex shrink-0 items-center justify-end gap-0.5 text-muted-foreground">
        {server.is_enabled && needsSignIn ? (
          <Button
            type="button"
            size="sm"
            variant="outline"
            className="mr-1 h-7 px-2.5 text-xs"
            disabled={busy || signingIn}
            onClick={onSignIn}
          >
            {signingIn ? <Spinner className="size-3.5" data-icon="inline-start" /> : null}
            {status.action === "reconnect" ? t("settings.connectors.expired") : t("settings.connectors.signIn")}
          </Button>
        ) : null}
        {server.is_enabled && !needsSignIn ? (
          <Button
            type="button"
            size="icon-sm"
            variant="ghost"
            className="size-7 hover:text-foreground"
            disabled={busy || checking}
            aria-busy={checking}
            onClick={onCheck}
            title={t("settings.connectors.check")}
            aria-label={`${t("settings.connectors.check")} · ${server.display_name}`}
          >
            {checking ? (
              <Spinner className="size-4" />
            ) : (
              <HugeiconsIcon icon={Wifi02Icon} className="size-4" />
            )}
          </Button>
        ) : null}
        <Button
          type="button"
          size="icon-sm"
          variant="ghost"
          className="size-7 hover:text-destructive"
          disabled={busy}
          onClick={onDelete}
          title={t("settings.connectors.remove")}
          aria-label={`${t("settings.connectors.removeAction")} ${server.display_name}`}
        >
          <HugeiconsIcon icon={TrashIcon} className="size-4" />
        </Button>
        <Switch
          className="ml-1.5"
          checked={server.is_enabled}
          disabled={busy}
          onCheckedChange={onEnabledChange}
          aria-label={`${t("settings.connectors.use")} · ${server.display_name}`}
          title={t("settings.connectors.scope")}
        />
      </div>
    </div>
  );
}
