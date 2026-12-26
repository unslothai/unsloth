// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AiImageIcon,
  Edit03Icon,
  Stairs01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";

import type { ModelNote } from "./lib/model-note";

function Ability({ icon, label }: { icon: IconSvgElement; label: string }) {
  return (
    <span role="img" aria-label={label} title={label}>
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-3.5" />
    </span>
  );
}

/** What a model does and in how many steps, each in its own column down the list. */
export function ModelAbilities({ creates, edits, steps }: ModelNote) {
  return (
    <span className="flex items-center gap-2 self-center text-muted-foreground">
      <span className="flex w-3.5 justify-center">
        {creates && <Ability icon={AiImageIcon} label="Creates pictures" />}
      </span>
      <span className="flex w-3.5 justify-center">
        {edits && <Ability icon={Edit03Icon} label="Edits pictures" />}
      </span>
      <span
        title={
          steps ? `${steps} steps for a picture. Fewer is faster.` : undefined
        }
        className="flex w-9 items-center justify-end gap-1 tabular-nums"
      >
        {steps && (
          <>
            {steps}
            <HugeiconsIcon
              icon={Stairs01Icon}
              strokeWidth={1.75}
              className="size-3.5"
            />
            <span className="sr-only">steps</span>
          </>
        )}
      </span>
    </span>
  );
}
