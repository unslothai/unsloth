// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { ReactElement } from "react";
import { cn } from "@/lib/utils";

export type AvatarShapeKind = "none" | "circle" | "rounded";

const OUTLINE = { stroke: "currentColor", strokeWidth: "1.75", fill: "none" } as const;

/** No frame: the picture's own edge, drawn as a dashed square. */
const NoneShapeIcon: IconSvgElement = [
  ["rect", { x: "4", y: "4", width: "16", height: "16", rx: "1.5", strokeDasharray: "3 2.6", ...OUTLINE, key: "0" }],
];
const CircleShapeIcon: IconSvgElement = [["circle", { cx: "12", cy: "12", r: "8", ...OUTLINE, key: "0" }]];
const RoundedShapeIcon: IconSvgElement = [
  ["rect", { x: "4", y: "4", width: "16", height: "16", rx: "4.5", ...OUTLINE, key: "0" }],
];

const ICONS: Record<AvatarShapeKind, IconSvgElement> = {
  none: NoneShapeIcon,
  circle: CircleShapeIcon,
  rounded: RoundedShapeIcon,
};

/** Shape picker as three icon buttons; the label stays as the tooltip and accessible name. */
export function AvatarShapeToggle<T extends string>({
  value,
  options,
  onChange,
  label,
  className,
}: {
  value: T;
  options: readonly { value: T; kind: AvatarShapeKind; label: string }[];
  onChange: (value: T) => void;
  label: string;
  className?: string;
}): ReactElement {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className={cn("inline-flex items-center gap-1 rounded-full bg-muted p-1", className)}
    >
      {options.map((option) => {
        const selected = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={selected}
            aria-label={option.label}
            title={option.label}
            onClick={() => onChange(option.value)}
            className={cn(
              "flex size-8 items-center justify-center rounded-full transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
              selected
                ? "bg-background text-foreground shadow-[0_1px_3px_rgba(0,0,0,0.12)] dark:bg-[rgb(255_255_255_/_0.14)]"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            <HugeiconsIcon icon={ICONS[option.kind]} className="size-4.5" />
          </button>
        );
      })}
    </div>
  );
}
