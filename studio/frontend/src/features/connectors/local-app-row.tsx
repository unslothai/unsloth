// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Switch } from "@/components/ui/switch";
import { AppIconFrame } from "./connector-layout";
import { ConnectionStatusLine } from "@/features/chat";
import { useT } from "@/i18n";
import { CleanIcon, MoreHorizontalIcon, Settings01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

/** A built-in app that runs on this computer: no sign-in, address or remove, only on/off and its settings. */
export function LocalAppRow({ id, name, logo, enabled, busy, onEnabledChange, onSettings, settingsLabel, onClearData }: {
  id: string;
  name: string;
  logo: ReactNode;
  enabled: boolean;
  busy: boolean;
  onEnabledChange: (enabled: boolean) => void;
  onSettings?: () => void;
  settingsLabel: string;
  onClearData: () => void;
}) {
  const t = useT();
  return (
    <div
      data-local-app={id}
      data-connector-enabled={enabled}
      className="group/row flex min-w-0 items-center gap-1 rounded-xl px-1.5 transition-colors hover:bg-muted/70 dark:hover:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] @min-[520px]:gap-2"
    >
      <div className="flex min-w-0 flex-1 items-center gap-4 py-[calc(15px*var(--ui-space-scale,1))] ps-1.5">
        <AppIconFrame>{logo}</AppIconFrame>
        <div className="flex min-w-0 flex-1 flex-col gap-[calc(2px*var(--ui-space-scale,1))]">
          <span className="truncate text-ui-15 leading-ui-20 font-medium" title={name}>
            {name}
          </span>
          <ConnectionStatusLine
            status={{
              tone: enabled ? "ok" : "muted",
              label: enabled ? t("settings.mcp.status.on") : t("settings.mcp.status.off"),
              detail: "Runs on this computer",
            }}
            className="min-h-[calc(20px*var(--ui-space-scale,1))] items-center leading-ui-20"
          />
        </div>
      </div>
      <Switch
        className="mx-1 shrink-0"
        checked={enabled}
        disabled={busy}
        onCheckedChange={onEnabledChange}
        aria-label={`${t("settings.connectors.use")} · ${name}`}
      />
      <DropdownMenu>
        <DropdownMenuTrigger asChild={true}>
          <Button
            type="button"
            size="icon-sm"
            variant="ghost"
            className="size-9 rounded-full text-muted-foreground hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground data-[state=open]:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] data-[state=open]:text-foreground dark:hover:bg-[rgb(255_255_255_/_calc(0.15*var(--contrast-wash-gain,1)))] dark:data-[state=open]:bg-[rgb(255_255_255_/_calc(0.15*var(--contrast-wash-gain,1)))]"
            aria-label={`${t("library.menu.moreActions")} · ${name}`}
          >
            <HugeiconsIcon icon={MoreHorizontalIcon} className="size-5" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" sideOffset={4}>
          {onSettings && (
            <DropdownMenuItem onSelect={onSettings}>
              <HugeiconsIcon icon={Settings01Icon} />
              {settingsLabel}
            </DropdownMenuItem>
          )}
          <DropdownMenuItem onSelect={onClearData}>
            <HugeiconsIcon icon={CleanIcon} />
            {t("settings.connectors.clearData")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}
