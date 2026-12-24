// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, createContext, useContext } from "react";

/** Rows under it drop their description line: a string one becomes the info tooltip. */
export const CompactRowsContext = createContext(false);

export function SettingsRow({
  label,
  description,
  hint,
  badge,
  disclosure,
  icon,
  iconAlign = "center",
  children,
  destructive,
  className,
  below,
  wideControl = false,
}: {
  label: string;
  description?: ReactNode;
  /** Shown on hover; plain text because it doubles as the trigger's aria-label. */
  hint?: string;
  badge?: ReactNode;
  /** Makes the label a button that shows or hides options below the row, chevron before the hint. */
  disclosure?: { open: boolean; onToggle: () => void };
  icon?: ReactNode;
  iconAlign?: "center" | "top";
  children?: ReactNode;
  destructive?: boolean;
  className?: string;
  below?: ReactNode;
  /** Lets a control that shows a value it must not clip (a folder path) pass the shared cap. */
  wideControl?: boolean;
}) {
  const compact = useContext(CompactRowsContext);
  const shownHint =
    hint ?? (compact && typeof description === "string" ? description : undefined);
  if (compact) {
    description = undefined;
  }
  hint = shownHint;
  return (
    <div
      data-settings-label={label}
      className={cn(
        // Controls are fixed-width, so wrap to avoid starving the label.
        "flex flex-wrap justify-end gap-x-6 gap-y-2",
        // Compact rows sit in dense panels: their info glyphs show only on a hover of the row.
        compact ? "group/settings-row py-2" : "py-3",
        description ? "items-start" : "items-center",
        destructive && "border-t border-border/60 mt-2 pt-4",
        className,
      )}
    >
      <div className="flex min-w-[calc(11rem*var(--ui-space-scale,1))] flex-1 basis-0 items-center gap-2.5">
        {icon ? (
          <span className={cn("flex shrink-0 items-center text-foreground", iconAlign === "top" && "self-start")}>
            {icon}
          </span>
        ) : null}
        <div className="flex min-w-0 w-full max-w-[calc(32rem*var(--ui-space-scale,1))] flex-col gap-0.5">
          <span className="text-sm font-medium text-foreground">
            {disclosure ? (
              <button
                type="button"
                onClick={disclosure.onToggle}
                aria-expanded={disclosure.open}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-sm text-left focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              >
                {label}
                <HugeiconsIcon
                  icon={ChevronDownStandardIcon}
                  strokeWidth={1.75}
                  className={cn(
                    "size-4 text-muted-foreground transition-transform",
                    !disclosure.open && "-rotate-90 rtl:rotate-90",
                  )}
                />
              </button>
            ) : (
              label
            )}
            {badge ? <span className="ml-1.5 inline-flex align-middle">{badge}</span> : null}
            {hint ? (
              <Tooltip>
                <TooltipTrigger asChild={true}>
                  {/* Focusable and labelled, so keyboard users reach the
                      text too. Matches the secure-HTTPS hint. Inline on the
                      baseline, so it follows the label's last word like a glyph. */}
                  <button
                    type="button"
                    aria-label={hint}
                    className={cn(
                      "relative top-[0.075em] ml-1.5 inline-flex align-baseline rounded-full text-muted-foreground transition-[color,opacity] hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                      compact &&
                        "opacity-0 group-hover/settings-row:opacity-100 focus-visible:opacity-100 pointer-coarse:opacity-100",
                    )}
                    // Hover, or a keyboard focus: a click or a restored focus must not pin it open.
                    onFocus={(event) => {
                      if (!event.currentTarget.matches(":focus-visible")) event.preventDefault();
                    }}
                  >
                    {/* Sized off the token, not size-3.5: the label beside it is
                        scaled by the UI font size preference, and a fixed 14px
                        glyph drifts out of proportion with it. Same curve the
                        app's other small glyphs follow. */}
                    <HugeiconsIcon
                      icon={InformationCircleIcon}
                      className="size-[var(--ui-icon-size-hint)]"
                    />
                  </button>
                </TooltipTrigger>
                <TooltipContent className="max-w-[calc(300px*var(--ui-space-scale,1))] text-ui-11 leading-snug">
                  {hint}
                </TooltipContent>
              </Tooltip>
            ) : null}
          </span>
          {description ? (
            <span className="text-xs text-muted-foreground leading-snug">
              {description}
            </span>
          ) : null}
        </div>
      </div>
      {children ? (
        <div
          // Aligned to the title line by index.css; an items-center here would override it.
          data-title-line-control={description ? true : undefined}
          className={cn(
            "flex max-w-full shrink-0",
            !description && "items-center",
            !wideControl &&
              "max-w-[min(100%,calc(20rem*var(--ui-space-scale,1)))] [&>*]:max-w-full",
          )}
        >
          {children}
        </div>
      ) : null}
      {below ? (
        <div className="flex min-w-0 basis-full justify-end">{below}</div>
      ) : null}
    </div>
  );
}
