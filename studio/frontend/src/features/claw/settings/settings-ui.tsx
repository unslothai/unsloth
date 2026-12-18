// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactElement, ReactNode } from "react";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { SettingsRow as StudioSettingsRow, SettingsSection as StudioSettingsSection } from "@/features/settings";

/** Studio's settings row, under the name Claw's surfaces import. */
export const SettingsRow = StudioSettingsRow;

/** SelectTrigger's default (filled pill) look, for pickers that are not a Select. */
export const SELECT_TRIGGER =
  "h-9 w-fit justify-between gap-1.5 rounded-full border border-border bg-background px-3.5 text-sm outline-none transition-colors hover:bg-accent/50 focus-visible:border-ring disabled:opacity-50 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:focus-visible:border-transparent dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]";

/** Studio's settings section; `anchor` names it for links that open Settings at it. */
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
        action={aside}
      >
        {children}
      </StudioSettingsSection>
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

/** A setting with a few named options, as Studio's settings show one: a row and a Select, with the
 * chosen option's explanation under the label. */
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
  label: string;
  aside?: ReactNode;
  value: T;
  options: ChoiceOption<T>[];
  onChange: (value: T) => void;
  recommendedLabel: string;
  footnote?: ReactNode;
  name: string;
}): ReactElement {
  const chosen = options.find((option) => option.value === value);
  const disabledNotes = options.filter((option) => option.disabled && option.description);
  const description =
    chosen?.description || footnote || aside || disabledNotes.length > 0 ? (
      <span className="flex flex-col gap-1">
        {chosen?.description ? <span>{chosen.description}</span> : null}
        {disabledNotes.map((option) => (
          <span key={option.value}>{option.description}</span>
        ))}
        {footnote ? <span>{footnote}</span> : null}
        {aside ? <span>{aside}</span> : null}
      </span>
    ) : undefined;
  return (
    <div data-claw-choice={name}>
      <SettingsRow label={label} description={description} wideControl={true}>
        <Select value={value} onValueChange={(next) => onChange(next as T)}>
          <SelectTrigger className="w-auto max-w-full [&_[data-recommended]]:hidden" aria-label={label}>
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
