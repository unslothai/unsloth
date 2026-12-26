// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { QWEN3_LANGUAGE_NAMES } from "../clone-policy";
import { FieldLabel } from "./field";

// Radix Select cannot hold an empty value, so "no language" travels as this.
/** Radix Select cannot hold an empty value. */
export const AUTO_LANGUAGE = "__auto__";

export const languageNames = (picked: string): string[] =>
  picked && !(QWEN3_LANGUAGE_NAMES as readonly string[]).includes(picked)
    ? [...QWEN3_LANGUAGE_NAMES, picked]
    : [...QWEN3_LANGUAGE_NAMES];

export function LanguageSelect({
  id,
  label,
  value,
  onChange,
  emptyLabel = "Auto",
  hint,
  disabled,
}: {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  emptyLabel?: string;
  hint?: string;
  disabled?: boolean;
}) {
  const names = languageNames(value);
  return (
    <div className="grid gap-2">
      <FieldLabel
        className="text-ui-13 font-medium text-foreground"
        htmlFor={id}
      >
        {label}
      </FieldLabel>
      <Select
        value={value || AUTO_LANGUAGE}
        onValueChange={(next) => onChange(next === AUTO_LANGUAGE ? "" : next)}
        disabled={disabled}
      >
        <SelectTrigger id={id} size="sm" className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent className="create-menu">
          <SelectItem value={AUTO_LANGUAGE}>{emptyLabel}</SelectItem>
          {names.map((name) => (
            <SelectItem key={name} value={name}>
              {name}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {hint ? (
        <p className="text-ui-12 leading-normal text-muted-foreground">
          {hint}
        </p>
      ) : null}
    </div>
  );
}
