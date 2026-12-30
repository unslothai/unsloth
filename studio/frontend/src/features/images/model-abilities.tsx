// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Edit03Icon,
  Stairs01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { ReactNode } from "react";

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import type { ModelNote } from "./lib/model-note";

function Tip({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>{children}</TooltipTrigger>
      <TooltipContent side="top" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

function Ability({ icon, label }: { icon: IconSvgElement; label: string }) {
  return (
    <Tip label={label}>
      <span role="img" aria-label={label}>
        <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-3.5" />
      </span>
    </Tip>
  );
}

export function ModelAbilities({ creates, edits, steps }: ModelNote) {
  return (
    <span className="flex items-center gap-2 self-center text-muted-foreground">
      {/* The fixed height keeps a row without the pencil on the same line. */}
      <span className="flex size-3.5 justify-center">
        {edits && <Ability icon={Edit03Icon} label={creates ? "Also edits pictures" : "Only edits pictures"} />}
      </span>
      <span className="flex w-9 justify-end">
        {steps && (
          <Tip label={`${steps} steps for a picture. Fewer is faster.`}>
            <span className="flex items-center gap-1 tabular-nums">
              {steps}
              <HugeiconsIcon
                icon={Stairs01Icon}
                strokeWidth={1.75}
                className="size-3.5"
              />
              <span className="sr-only">steps</span>
            </span>
          </Tip>
        )}
      </span>
    </span>
  );
}
