// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MarsIcon, VenusIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { cn } from "@/lib/utils";
import { GENDERS, type VoiceGender } from "../records/voice-gender";
import { Pick } from "./look";

const ICONS = { Female: VenusIcon, Male: MarsIcon, Neutral: null };

export function GenderPick({
  value,
  onChange,
  className,
}: {
  value: VoiceGender | null;
  onChange: (gender: VoiceGender | null) => void;
  className?: string;
}) {
  return (
    <div
      role="group"
      aria-label="The voice is"
      className={cn("flex flex-wrap gap-1.5", className)}
    >
      {GENDERS.map((gender) => {
        const icon = ICONS[gender];
        return (
          <Pick
            key={gender}
            on={value === gender}
            onClick={() => onChange(value === gender ? null : gender)}
          >
            {icon && (
              <HugeiconsIcon
                icon={icon}
                strokeWidth={1.75}
                className="opacity-60"
              />
            )}
            {gender}
          </Pick>
        );
      })}
    </div>
  );
}
