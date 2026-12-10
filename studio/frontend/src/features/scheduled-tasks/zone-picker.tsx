// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Command, CommandInput, CommandItem, CommandList } from "@/components/ui/command";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { useLocale, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { matchesSearch, searchTerms } from "@/lib/search-match";
import { type TimeZoneChoice, timeZoneChoices } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";
import { browserTimeZone, zoneLabel } from "./schedule";

export function ZonePicker({
  id,
  value,
  onChange,
  disabled,
  now,
  className,
}: { id?: string; value: string; onChange: (zone: string) => void; disabled: boolean; now: number; className: string }) {
  const t = useT();
  const locale = useLocale();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [zones, setZones] = useState<TimeZoneChoice[]>([]);
  const needle = searchTerms(query);
  const city = value.split("/").pop()?.replaceAll("_", " ") ?? value;
  const shown = `${city} (${zoneLabel(value, locale, now)})`;
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        // Built on open: about 400 formatters.
        if (next) setZones(timeZoneChoices([value, browserTimeZone()]));
        else setQuery("");
      }}
      modal={true}
    >
      <PopoverTrigger asChild={true}>
        <button
          id={id}
          type="button"
          disabled={disabled}
          aria-label={`${t("scheduledTasks.form.timeZone")}, ${shown}`}
          title={value}
          className={cn(className, "flex max-w-64 cursor-pointer items-center disabled:cursor-not-allowed")}
        >
          <span className="min-w-0 truncate">{shown}</span>
          <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={2} className="size-4 shrink-0 text-muted-foreground" />
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" sideOffset={4} className="w-80 gap-0 rounded-lg p-1">
        <Command value={value} shouldFilter={false} className="rounded-none bg-transparent p-0">
          <CommandInput
            value={query}
            onValueChange={setQuery}
            aria-label={t("scheduledTasks.form.timeZoneSearch")}
            placeholder={t("scheduledTasks.form.timeZoneSearch")}
          />
          <CommandList className="hover-scrollbar max-h-64 overscroll-contain">
            {zones
              .filter(({ id, label, offset }) => matchesSearch(needle, id, label, offset))
              .map(({ id, label, offset }) => (
                <CommandItem
                  key={id}
                  value={id}
                  data-checked={id === value}
                  onSelect={() => {
                    setOpen(false);
                    setQuery("");
                    onChange(id);
                  }}
                  // About 400 rows: the browser skips laying out the ones off screen.
                  className="cursor-pointer [contain-intrinsic-size:auto_2rem] [content-visibility:auto]"
                >
                  <span className="min-w-0 truncate">{label}</span>
                  <span className="shrink-0 text-xs text-muted-foreground tabular-nums">{offset}</span>
                </CommandItem>
              ))}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}
