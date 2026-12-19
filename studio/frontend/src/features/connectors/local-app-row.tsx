// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { ConnectionStatusLine } from "@/features/chat";
import { useT } from "@/i18n";
import { Settings01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

/** A built-in app that runs on this computer: no sign-in, address or remove, only on/off and its settings. */
export function LocalAppRow({ id, name, logo, enabled, busy, onEnabledChange, onSettings, settingsLabel }: {
  id: string;
  name: string;
  logo: ReactNode;
  enabled: boolean;
  busy: boolean;
  onEnabledChange: (enabled: boolean) => void;
  onSettings?: () => void;
  settingsLabel?: string;
}) {
  const t = useT();
  return (
    <div
      data-local-app={id}
      data-connector-enabled={enabled}
      className="group/row flex min-w-0 items-center gap-1 rounded-xl px-1.5 transition-colors hover:bg-muted/70 dark:hover:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] @min-[520px]:gap-2"
    >
      <div className="flex min-w-0 flex-1 items-center gap-4 py-[calc(15px*var(--ui-space-scale,1))] ps-1.5">
        <span className="flex size-10 shrink-0 items-center justify-center rounded-[10px] border border-border/70 bg-background dark:border-white/10 dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]">
          {logo}
        </span>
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
      {onSettings ? (
        <Button
          type="button"
          size="icon-sm"
          variant="ghost"
          className="size-9 rounded-full text-muted-foreground hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground dark:hover:bg-[rgb(255_255_255_/_calc(0.15*var(--contrast-wash-gain,1)))]"
          aria-label={settingsLabel ? `${settingsLabel} · ${name}` : name}
          onClick={onSettings}
        >
          <HugeiconsIcon icon={Settings01Icon} className="size-[18px]" />
        </Button>
      ) : (
        <span aria-hidden={true} className="size-9 shrink-0" />
      )}
    </div>
  );
}
