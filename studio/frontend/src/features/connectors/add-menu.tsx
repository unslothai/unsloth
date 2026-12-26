// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { GithubIcon, McpServerIcon, PlusSignIcon, Scroll01Icon, Upload01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useRef } from "react";

export function AddMenu({ onConnectApp, onAddServer, onNewSkill, onImportGithub, onImportFile }: {
  onConnectApp: () => void;
  onAddServer: () => void;
  onNewSkill: () => void;
  onImportGithub: () => void;
  onImportFile: () => void;
}) {
  const t = useT();
  const afterClose = useRef<(() => void) | null>(null);
  // These open a dialog or page, whose focus the menu would otherwise pull back to its button.
  const later = (run: () => void) => () => {
    afterClose.current = run;
  };
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <button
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
        className="library-menu w-auto min-w-56"
        onCloseAutoFocus={(event) => {
          const run = afterClose.current;
          afterClose.current = null;
          if (!run) return;
          event.preventDefault();
          run();
        }}
      >
        <DropdownMenuItem onSelect={later(onConnectApp)}>
          <HugeiconsIcon icon={ConnectorPlugIcon} strokeWidth={2} />
          {t("settings.connectors.connectApp")}
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={later(onAddServer)}>
          <HugeiconsIcon icon={McpServerIcon} strokeWidth={2} />
          {t("settings.connectors.custom")}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={later(onNewSkill)}>
          <HugeiconsIcon icon={Scroll01Icon} strokeWidth={2} />
          {t("skills.newSkill")}
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={later(onImportGithub)}>
          <HugeiconsIcon icon={GithubIcon} strokeWidth={2} />
          {t("settings.connectors.importGithub")}
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={later(onImportFile)}>
          <HugeiconsIcon icon={Upload01Icon} strokeWidth={2} />
          {t("settings.connectors.importFile")}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
