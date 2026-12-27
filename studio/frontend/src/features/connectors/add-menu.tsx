// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { McpServerIcon, PlusSignIcon, Scroll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useRef } from "react";

export function AddMenu({ onConnectApp, onAddServer, onNewSkill }: {
  onConnectApp: () => void;
  onAddServer: () => void;
  onNewSkill: () => void;
}) {
  const t = useT();
  const afterClose = useRef<(() => void) | null>(null);
  const button = useRef<HTMLButtonElement>(null);
  // These open a dialog or page, whose focus the menu would otherwise pull back to its button.
  const later = (run: () => void) => () => {
    afterClose.current = run;
  };
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
          ref={button}
          type="button"
          data-add-menu=""
          className="flex shrink-0 items-center gap-1.5 rounded-full bg-action py-2 ps-[calc(13px*var(--ui-space-scale,1))] pe-[calc(13px*var(--ui-space-scale,1))] font-heading text-ui-14 font-medium text-background outline-none transition-opacity hover:opacity-90 focus-visible:ring-2 focus-visible:ring-ring [&_svg]:-my-2"
        >
          <HugeiconsIcon icon={PlusSignIcon} strokeWidth={2} className="size-4" />
          {t("settings.connectors.add")}
          <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={2} className="size-4" />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        className="library-menu w-auto min-w-64"
        onCloseAutoFocus={(event) => {
          const run = afterClose.current;
          afterClose.current = null;
          if (!run) return;
          event.preventDefault();
          // What opens next returns focus to where it was.
          button.current?.focus({ preventScroll: true });
          run();
        }}
      >
        {([
          [ConnectorPlugIcon, "settings.connectors.connectApp", "settings.connectors.appMenuHint", onConnectApp],
          [McpServerIcon, "settings.connectors.custom", "settings.connectors.serverMenuHint", onAddServer],
          [Scroll01Icon, "skills.newSkill", "settings.connectors.skillMenuHint", onNewSkill],
        ] as const).map(([icon, label, hint, run]) => (
          <DropdownMenuItem key={label} onSelect={later(run)} className="items-start gap-3 py-2">
            <HugeiconsIcon icon={icon} strokeWidth={2} className="mt-0.5" />
            <span className="flex min-w-0 flex-col">
              <span>{t(label)}</span>
              <span className="text-xs text-muted-foreground">{t(hint)}</span>
            </span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
