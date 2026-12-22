// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ReactElement, type ReactNode, useContext } from "react";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { SettingsRow as StudioSettingsRow, SettingsSection as StudioSettingsSection } from "@/features/settings";
import { CompactRowsContext } from "@/features/settings/components/settings-row";
import { cn } from "@/lib/utils";

/**
 * One row of the agent's settings: text on the left, one control on the right, never wrapped below.
 * Fields share one column width so their edges line up; a second action is an icon beside the label.
 * The setup card's compact rows keep Studio's own layout.
 */
export function SettingsRow({
  label,
  description,
  hint,
  action,
  onLabelClick,
  field = false,
  below,
  children,
}: {
  label: string;
  description?: ReactNode;
  hint?: string;
  /** A small icon button beside the label. */
  action?: { label: string; onClick: () => void; id?: string; icon: IconSvgElement };
  /** Makes the label and its note open the control too. */
  onLabelClick?: () => void;
  /** A picker, input or button that fills the control column; a switch keeps its own width. */
  field?: boolean;
  below?: ReactNode;
  children?: ReactNode;
}): ReactElement {
  const compact = useContext(CompactRowsContext);
  const extra = action ? (
    <TooltipIconButton
      tooltip={action.label}
      aria-label={`${label}: ${action.label}`}
      onClick={action.onClick}
      data-claw-row-action={action.id}
      className="-my-1 shrink-0 text-muted-foreground hover:text-foreground"
    >
      <HugeiconsIcon icon={action.icon} strokeWidth={1.75} className="size-4" />
    </TooltipIconButton>
  ) : null;
  if (compact) {
    return (
      <StudioSettingsRow label={label} description={description} hint={hint}>
        <span className="flex items-center gap-2">
          {extra}
          {children}
        </span>
      </StudioSettingsRow>
    );
  }
  const note = description ?? hint;
  return (
    <div className="flex flex-col gap-2 py-3" data-settings-label={label}>
      <div
        className={cn(
          "grid items-center gap-x-3",
          field ? "grid-cols-[minmax(0,1fr)_clamp(8rem,44%,11rem)]" : "grid-cols-[minmax(0,1fr)_auto]",
        )}
      >
        {/* A mouse shortcut only: the control beside it carries the same label for the keyboard. */}
        <div className={cn("flex min-w-0 flex-col gap-0.5", onLabelClick && "cursor-pointer")} onClick={onLabelClick}>
          <span className="flex min-w-0 items-center gap-x-1">
            <span className="min-w-0 text-sm leading-snug font-medium wrap-anywhere text-foreground">{label}</span>
            {extra}
          </span>
          {note ? (
            <span
              className="line-clamp-2 text-xs leading-snug text-muted-foreground"
              title={typeof note === "string" ? note : undefined}
            >
              {note}
            </span>
          ) : null}
        </div>
        {children ? (
          <div className={cn("flex min-w-0 items-center justify-end", field && "[&>*]:w-full [&>*]:min-w-0")}>
            {children}
          </div>
        ) : null}
      </div>
      {below}
    </div>
  );
}

/** A settings box: rows with a line between them. */
export const SETTINGS_CARD =
  "flex flex-col divide-y divide-border/60 rounded-2xl bg-muted/50 px-4 py-1 @md:px-5 @xl:px-6 dark:bg-muted/40";

export const SELECT_TRIGGER =
  "h-9 w-full justify-between gap-1 rounded-full border border-border bg-background pr-2.5 pl-3 text-sm outline-none transition-colors hover:bg-accent/50 focus-visible:border-ring disabled:opacity-50 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:focus-visible:border-transparent dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]";

export function SettingsSection({
  title,
  aside,
  description,
  anchor,
  children,
}: {
  title: string;
  aside?: ReactNode;
  description?: ReactNode;
  anchor?: string;
  children: ReactNode;
}): ReactElement {
  return (
    <div
      className="scroll-mt-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-height,48px)+0.75rem)]"
      data-claw-settings-section={anchor}
    >
      <StudioSettingsSection
        title={title}
        description={description}
        action={aside ? <span className="flex shrink-0 items-center">{aside}</span> : undefined}
        actionAlign="center"
      >
        <div className={cn("mt-2", SETTINGS_CARD)}>{children}</div>
      </StudioSettingsSection>
    </div>
  );
}

export interface ChoiceOption<T extends string> {
  value: T;
  label: string;
  description?: string;
  recommended?: boolean;
  disabled?: boolean;
}

export function ChoiceRow<T extends string>({
  label,
  value,
  options,
  onChange,
  recommendedLabel,
  name,
}: {
  label: string;
  value: T;
  options: ChoiceOption<T>[];
  onChange: (value: T) => void;
  recommendedLabel: string;
  name: string;
}): ReactElement {
  const chosen = options.find((option) => option.value === value);
  const blocked = options.find((option) => option.disabled && option.description);
  return (
    <div data-claw-choice={name}>
      <SettingsRow label={label} description={blocked?.description ?? chosen?.description} field={true}>
        <Select value={value} onValueChange={(next) => onChange(next as T)}>
          <SelectTrigger className={cn(SELECT_TRIGGER, "[&_[data-recommended]]:hidden")} aria-label={label}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="end">
            {options.map((option) => (
              <SelectItem key={option.value} value={option.value} disabled={option.disabled}>
                {option.label}
                {option.recommended ? <span data-recommended="" className="text-muted-foreground"> {recommendedLabel}</span> : null}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </SettingsRow>
    </div>
  );
}
