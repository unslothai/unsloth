// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";
import {
  Command,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { LOCALES, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { matchesSearch, searchTerms } from "@/lib/search-match";
import { browserTimeZone, timeZoneChoices } from "@/lib/time-format";
import { cn } from "@/lib/utils";

/** `value` is what the file gets, so the agent reads the English name. */
type Choice = { value: string; label: string; detail: string };

const languages = (): Choice[] =>
  Object.values(LOCALES)
    .map(({ label, nativeLabel }) => ({
      value: label,
      label: nativeLabel,
      detail: label === nativeLabel ? "" : label,
    }))
    .sort((a, b) => a.value.localeCompare(b.value, "en"));

const zones = (): Choice[] => {
  const here = browserTimeZone();
  return timeZoneChoices([here])
    .map(({ id, label, offset }) => ({ value: id, label, detail: offset }))
    .sort((a, b) => Number(b.value === here) - Number(a.value === here));
};

export type PickedField = "Language" | "Timezone";

export const isPickedField = (label: string): label is PickedField =>
  label === "Language" || label === "Timezone";

export function MemoryPicker({
  field,
  label,
  value,
  onChange,
  className,
}: {
  field: PickedField;
  label: string;
  value: string;
  onChange: (value: string) => void;
  className?: string;
}): ReactElement {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [choices, setChoices] = useState<Choice[]>([]);
  const needle = searchTerms(query);
  const typed = query.trim();
  const shown = choices.filter((choice) =>
    matchesSearch(needle, choice.value, choice.label, choice.detail),
  );
  const search = t(
    field === "Language"
      ? "settings.appearance.language.search"
      : "scheduledTasks.form.timeZoneSearch",
  );
  const pick = (next: string) => {
    setOpen(false);
    setQuery("");
    onChange(next);
  };
  const row = (choice: Choice) => (
    <CommandItem
      key={choice.value}
      value={choice.value}
      data-checked={choice.value === value}
      onSelect={() => pick(choice.value)}
      className="cursor-pointer px-3 [contain-intrinsic-size:auto_2rem] [content-visibility:auto]"
    >
      <span className="max-w-full shrink-0 truncate">{choice.label}</span>
      <span className="min-w-0 truncate text-xs text-muted-foreground tabular-nums">
        {choice.detail}
      </span>
    </CommandItem>
  );
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        if (next) {
          setChoices(field === "Language" ? languages() : zones());
        } else {
          setQuery("");
        }
      }}
      modal={true}
    >
      <PopoverTrigger asChild={true}>
        <button
          type="button"
          aria-label={`${label}, ${value || t("studio.preview.notSet")}`}
          title={value || undefined}
          className={cn(
            className,
            "flex w-full cursor-pointer items-center justify-between gap-2 text-left",
          )}
          data-claw-memory-picker={field}
        >
          <span
            className={cn("min-w-0 truncate", !value && "text-muted-foreground")}
          >
            {(field === "Timezone" ? value.replaceAll("_", " ") : value) ||
              t("studio.preview.notSet")}
          </span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={2}
            className="size-4 shrink-0 text-muted-foreground"
          />
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="end"
        sideOffset={4}
        className="pill-menu w-72 gap-0 p-1"
      >
        <Command
          defaultValue={value}
          shouldFilter={false}
          className="rounded-none bg-transparent p-0"
        >
          <CommandInput
            value={query}
            onValueChange={setQuery}
            aria-label={search}
            placeholder={search}
          />
          <CommandList className="hover-scrollbar max-h-64 overscroll-contain">
            {value && !typed ? (
              <CommandItem
                value="clear"
                onSelect={() => pick("")}
                className="cursor-pointer px-3 text-muted-foreground"
              >
                {t("studio.dataset.clear")}
              </CommandItem>
            ) : null}
            {shown.map(row)}
            {/* The list isn't every language, so what was typed can be used as it is. */}
            {field === "Language" && typed && !shown.length
              ? row({ value: typed, label: typed, detail: "" })
              : null}
            {field === "Timezone" && !shown.length ? (
              <p className="px-3 py-4 text-center text-sm text-muted-foreground">
                {t("shell.commandPalette.noResults")}
              </p>
            ) : null}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}
