// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactElement, ReactNode } from "react";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

// As Scheduled tasks' dialog: rows on one card; dark mode separates by fill, not outline.
export const CARD =
  "flex flex-col divide-y divide-border overflow-hidden rounded-[20px] border border-border dark:divide-y-0 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]";
export const BARE_SELECT =
  "-mr-1.5 h-9 w-auto gap-1.5 border-none bg-transparent px-3.5 text-ui-15 text-muted-foreground shadow-none hover:text-foreground focus-visible:ring-1 dark:bg-transparent";

export function SettingsSection({
  title,
  aside,
  anchor,
  children,
}: {
  title: string;
  aside?: ReactNode;
  /** Names the section for links that open Settings at it (ClawSettingsSection). */
  anchor?: string;
  children: ReactNode;
}): ReactElement {
  return (
    <section
      className="flex scroll-mt-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-height,48px)+0.75rem)] flex-col gap-2.5"
      data-claw-settings-section={anchor}
    >
      <div className="flex min-h-8 items-center justify-between gap-3 px-1" data-claw-settings-heading="">
        <h3 className="font-heading text-ui-15 font-semibold">{title}</h3>
        {aside}
      </div>
      <div className={CARD}>{children}</div>
    </section>
  );
}

/** A label on the left, its control on the right, an optional note under both. */
export function SettingsRow({
  label,
  hint,
  description,
  children,
  className,
}: {
  label: ReactNode;
  hint?: string;
  description?: ReactNode;
  children?: ReactNode;
  className?: string;
}): ReactElement {
  return (
    <div className={className}>
      <div
        className={cn(
          "flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-5 [&>:last-child]:ms-auto",
          // A row with a note under it keeps the note close to its label.
          description ? "min-h-11 pt-2.5 pb-0" : "min-h-14 py-2",
        )}
      >
        {/* Shrinks before the control wraps under it; a wide control still takes its own line. */}
        <span className="flex min-w-0 flex-[1_1_12rem] items-center gap-1.5 text-ui-15 text-foreground">
          {label}
          {hint ? (
            <Tooltip>
              <TooltipTrigger asChild={true}>
                <button
                  type="button"
                  aria-label={hint}
                  className="relative inline-flex rounded text-muted-foreground transition-colors after:absolute after:-inset-1.5 after:content-[''] hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                >
                  <HugeiconsIcon icon={InformationCircleIcon} className="size-[var(--ui-icon-size-hint)]" />
                </button>
              </TooltipTrigger>
              <TooltipContent className="max-w-[calc(300px*var(--ui-space-scale,1))] text-ui-11 leading-snug">
                {hint}
              </TooltipContent>
            </Tooltip>
          ) : null}
        </span>
        {children}
      </div>
      {description ? (
        <div className="px-5 pt-1 pb-3 text-ui-13 leading-snug text-muted-foreground">{description}</div>
      ) : null}
    </div>
  );
}

export interface ChoiceOption<T extends string> {
  value: T;
  label: string;
  description?: string;
  /** Marked "(recommended)": the safe default. */
  recommended?: boolean;
  disabled?: boolean;
}

/** A question answered by one of a few options, all visible with what each does (radio buttons,
 * not a menu that hides the alternatives). */
export function ChoiceRow<T extends string>({
  label,
  aside,
  value,
  options,
  onChange,
  recommendedLabel,
  footnote,
  name,
}: {
  label: ReactNode;
  aside?: ReactNode;
  value: T;
  options: ChoiceOption<T>[];
  onChange: (value: T) => void;
  recommendedLabel: string;
  footnote?: ReactNode;
  /** Distinguishes the radio ids of several groups on one page. */
  name: string;
}): ReactElement {
  return (
    <div className="flex flex-col gap-2.5 px-5 py-3.5" data-claw-choice={name}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <span className="text-ui-15 text-foreground">{label}</span>
        {aside}
      </div>
      <RadioGroup value={value} onValueChange={(next) => onChange(next as T)} className="gap-2" aria-label={typeof label === "string" ? label : undefined}>
        {options.map((option) => {
          const id = `claw-${name}-${option.value}`;
          return (
            <label
              key={option.value}
              htmlFor={id}
              className={cn(
                "flex items-start gap-3 rounded-lg",
                option.disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer",
              )}
            >
              <RadioGroupItem id={id} value={option.value} disabled={option.disabled} className="mt-[3px]" />
              <span className="flex min-w-0 flex-col">
                <span className="text-ui-14 text-foreground">
                  {option.label}
                  {option.recommended ? (
                    <span className="text-muted-foreground"> {recommendedLabel}</span>
                  ) : null}
                </span>
                {option.description ? (
                  <span className="text-ui-13 leading-snug text-muted-foreground">{option.description}</span>
                ) : null}
              </span>
            </label>
          );
        })}
      </RadioGroup>
      {footnote ? <div className="text-ui-13 leading-snug text-muted-foreground">{footnote}</div> : null}
    </div>
  );
}
