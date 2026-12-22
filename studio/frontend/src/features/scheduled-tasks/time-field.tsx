// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
import { useLocale } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { useTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";
import { clockFace, formatClock } from "./schedule";
import { timeChoices } from "./time-choices";

/** A time of day: pick a half hour, or type any time. */
export function TimeField({
  id,
  label,
  value,
  onChange,
  disabled = false,
  className,
}: {
  id?: string;
  label: string;
  value: string;
  onChange: (time: string) => void;
  disabled?: boolean;
  className: string;
}): ReactElement {
  const locale = useLocale();
  useTimeFormat();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const shown = formatClock(value, locale);
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        setQuery("");
      }}
      modal={true}
    >
      <PopoverTrigger asChild={true}>
        <button
          id={id}
          type="button"
          disabled={disabled}
          aria-label={`${label}, ${shown}`}
          className={cn(
            className,
            "flex cursor-pointer items-center tabular-nums disabled:cursor-not-allowed",
          )}
          data-time-field=""
        >
          <bdi>{shown}</bdi>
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
        className="pill-menu w-44 gap-0 p-1"
      >
        <Command
          defaultValue={value}
          shouldFilter={false}
          className="rounded-none bg-transparent p-0"
        >
          <CommandInput
            value={query}
            onValueChange={setQuery}
            aria-label={label}
            placeholder={shown}
          />
          <CommandList className="hover-scrollbar max-h-56 overscroll-contain">
            {timeChoices(query, value, clockFace(locale)).map((time) => (
              <CommandItem
                key={time}
                value={time}
                data-checked={time === value}
                onSelect={() => {
                  setOpen(false);
                  setQuery("");
                  onChange(time);
                }}
                className="cursor-pointer px-3 tabular-nums"
              >
                <bdi>{formatClock(time, locale)}</bdi>
              </CommandItem>
            ))}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}
