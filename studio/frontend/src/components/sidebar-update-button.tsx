// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import { Download01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

const ICON_SIZE = "size-[calc(16px*var(--ui-space-scale,1))]";

/** What is left of an update card once it is closed. */
export function SidebarUpdateButton({
  label,
  updating,
  onClick,
  className,
}: {
  label: string;
  updating: boolean;
  onClick: () => void;
  className?: string;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={updating}
      onClick={onClick}
      data-testid="sidebar-update-button"
      className={cn(
        // Away from the icon's color, which on many accents is too close to stand out: deeper behind white.
        "flex size-[calc(28px*var(--ui-space-scale,1))] items-center justify-center rounded-full bg-primary text-primary-foreground transition-[background-color,filter] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring enabled:hover:brightness-110 supports-[color:oklch(from_white_l_c_h)]:bg-[color-mix(in_oklab,var(--primary)_80%,oklch(from_var(--primary-foreground)_calc(1_-_l)_0_0))]",
        className,
      )}
    >
      {updating ? (
        <svg
          viewBox="0 0 16 16"
          fill="none"
          stroke="currentColor"
          strokeWidth={1.5}
          strokeLinecap="round"
          role="status"
          aria-label={label}
          className={cn(ICON_SIZE, "animate-spin")}
        >
          <circle cx="8" cy="8" r="5.5" opacity="0.28" />
          <circle
            cx="8"
            cy="8"
            r="5.5"
            pathLength="100"
            strokeDasharray="70 30"
          />
        </svg>
      ) : (
        <HugeiconsIcon
          icon={Download01Icon}
          strokeWidth={2}
          aria-hidden="true"
          className={ICON_SIZE}
        />
      )}
    </button>
  );
}
