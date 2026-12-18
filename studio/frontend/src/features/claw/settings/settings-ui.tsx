// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactElement, ReactNode } from "react";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { SettingsRow as StudioSettingsRow, SettingsSection as StudioSettingsSection } from "@/features/settings";

export const SettingsRow = StudioSettingsRow;

export const SELECT_TRIGGER =
  "h-9 w-fit justify-between gap-1.5 rounded-full border border-border bg-background px-3.5 text-sm outline-none transition-colors hover:bg-accent/50 focus-visible:border-ring disabled:opacity-50 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:focus-visible:border-transparent dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]";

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
        actionAlign="center"
      >
        <div className="mt-2 flex flex-col rounded-2xl bg-muted/50 px-5 py-1 dark:bg-muted/40">{children}</div>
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
  const notes = [chosen?.description, ...disabledNotes.map((option) => option.description)].filter(Boolean);
  const description =
    notes.length > 0 || footnote || aside ? (
      <span className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
        {notes.map((note) => (
          <span key={note}>{note}</span>
        ))}
        {footnote ? <span>{footnote}</span> : null}
        {aside}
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
