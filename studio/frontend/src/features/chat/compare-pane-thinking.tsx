// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { OFF_LEVEL } from "@/components/assistant-ui/composer-model-picker/picker-model";
import { useComposerReasoning } from "@/components/assistant-ui/composer-model-picker/use-composer-reasoning";
import {
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
} from "@/components/ui/dropdown-menu";
import { NonModalDropdownMenu } from "@/components/ui/non-modal-dropdown-menu";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactElement } from "react";
import type { ComparePaneKey } from "./stores/compare-reasoning-store";

const ON = "on";

export function ComparePaneThinking({
  pane,
  pairId,
  modelId,
  align,
  className,
}: {
  pane: ComparePaneKey;
  pairId: string;
  modelId: string;
  align: "start" | "end";
  className?: string;
}): ReactElement | null {
  const t = useT();
  const reasoning = useComposerReasoning({ key: pane, pairId, id: modelId });
  if (!modelId || reasoning.disabled || !reasoning.supportsReasoning) {
    return null;
  }
  const effort = reasoning.isEffort && reasoning.levels.length > 1;
  const options = effort
    ? reasoning.levels
    : [
        { value: ON, label: "On" },
        { value: OFF_LEVEL, label: "Off" },
      ];
  const value = effort ? reasoning.value : reasoning.enabled ? ON : OFF_LEVEL;
  const label = options.find((option) => option.value === value)?.label ?? "";
  const triggerClass = cn(
    "inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-ui-10 font-semibold uppercase tracking-wider text-muted-foreground transition-colors hover:text-foreground",
    className,
  );
  if (!effort && reasoning.lockedOn) {
    return <span className={triggerClass}>Thinking</span>;
  }
  return (
    <NonModalDropdownMenu
      side="bottom"
      align={align}
      className="unsloth-plus-menu min-w-40"
      trigger={(triggerRef) => (
        <button
          ref={triggerRef}
          type="button"
          aria-label={`Thinking: ${label}`}
          className={triggerClass}
        >
          {`Thinking · ${label}`}
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={1.5}
            className="size-3"
          />
        </button>
      )}
    >
      <DropdownMenuRadioGroup
        value={value}
        onValueChange={(next) =>
          effort ? reasoning.setValue(next) : reasoning.setEnabled(next === ON)
        }
      >
        {options.map((option) => (
          <DropdownMenuRadioItem key={option.value} value={option.value}>
            {option.label}
          </DropdownMenuRadioItem>
        ))}
      </DropdownMenuRadioGroup>
      {reasoning.thinksWithTools ? (
        <p className="max-w-56 px-2 py-1 text-ui-12 text-muted-foreground">
          {t("composerModelPicker.foot.inklingTools")}
        </p>
      ) : null}
    </NonModalDropdownMenu>
  );
}
