// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { Settings01Icon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { useHasRememberedRunSettings } from "../../model-config/remembered-run-settings";
import type { ModelPickTarget } from "./types";

export function ModelLoadSettingsAction({
  ariaLabel,
  onConfigure,
  className,
  iconClassName,
  tooltip,
  savedFor,
}: {
  ariaLabel: string;
  onConfigure: () => void;
  className?: string;
  iconClassName?: string;
  /** Hover copy. The default describes a local load, so Connected rows override it. */
  tooltip?: string;
  savedFor?: ModelPickTarget;
}) {
  const t = useT();
  const saved = useHasRememberedRunSettings(savedFor ?? null);
  return (
    <Tooltip delayDuration={0} disableHoverableContent={true}>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onConfigure();
          }}
          aria-label={ariaLabel}
          data-run-settings-saved={saved || undefined}
          className={cn(
            // Fixed box so this and the dots menu hover at one size.
            "flex size-5 shrink-0 items-center justify-center rounded-md text-muted-foreground/80 transition-colors hover:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] hover:text-foreground dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]",
            className,
          )}
        >
          <HugeiconsIcon
            icon={Settings01Icon}
            strokeWidth={1.75}
            className={cn("size-3", iconClassName)}
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" className="tooltip-compact">
        {saved ? t("composerModelPicker.loadSettings.editSaved") : (tooltip ?? t("composerModelPicker.loadSettings.configure"))}
      </TooltipContent>
    </Tooltip>
  );
}
