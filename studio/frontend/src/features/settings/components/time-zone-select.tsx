// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Command,
  CommandEmpty,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Switch } from "@/components/ui/switch";
import { getLocale, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { matchesSearch, searchTerms } from "@/lib/search-match";
import {
  type TimeZoneChoice,
  browserTimeZone,
  setTimeFormat,
  setTimeZone,
  timeZoneChoices,
  useTimeFormat,
  useTimeZone,
  withTimeFormat,
} from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";

const SYSTEM = "system";

/** Time zone picker with the 24-hour clock switch at its foot, so one control sets both. */
export function TimeZoneSelect() {
  const t = useT();
  const zone = useTimeZone();
  // Subscribes: the switch reads the stored clock through withTimeFormat.
  useTimeFormat();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [highlighted, setHighlighted] = useState("");
  const [scrolled, setScrolled] = useState(false);
  const checked = zone ?? SYSTEM;
  const systemLabel = t("settings.general.display.timeZoneSystem");
  const label = t("settings.general.display.time");
  // The clock in force, so "System default" on a 24-hour locale reads as on.
  const locale = getLocale();
  const hourCycle = new Intl.DateTimeFormat(
    locale,
    withTimeFormat({ hour: "numeric" }, locale),
  ).resolvedOptions().hourCycle;
  const is24Hour = hourCycle === "h23" || hourCycle === "h24";
  const [zones, setZones] = useState<TimeZoneChoice[]>([]);
  const browserZone = browserTimeZone();

  const close = (next: boolean) => {
    setOpen(next);
    if (next) {
      // Built on open, not per render: ~400 formatters.
      setZones(timeZoneChoices([browserZone, zone]));
      setHighlighted(checked);
    } else {
      setQuery("");
      setScrolled(false);
    }
  };
  // Not cmdk's filter: its sort throws on rows inside the scroll div.
  const needle = searchTerms(query);
  const showSystem = matchesSearch(needle, systemLabel, browserZone);
  const shownZones = zones.filter(({ id, label, offset }) =>
    matchesSearch(needle, id, label, offset),
  );
  const search = (next: string) => {
    setQuery(next);
    const terms = searchTerms(next);
    const first = zones.find(({ id, label, offset }) =>
      matchesSearch(terms, id, label, offset),
    );
    setHighlighted(
      terms.length > 0 && !matchesSearch(terms, systemLabel, browserZone)
        ? (first?.id ?? "")
        : SYSTEM,
    );
  };
  const pick = (value: string) => {
    close(false);
    if (value !== checked) {
      setTimeZone(value === SYSTEM ? undefined : value);
    }
  };

  return (
    // Non-modal gets no wheel scrolling inside the Settings dialog.
    <Popover open={open} onOpenChange={close} modal={true}>
      <PopoverTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          aria-expanded={open}
          className="flex h-8 w-auto min-w-48 max-w-72 cursor-pointer items-center justify-between gap-1.5 rounded-full border border-border bg-background px-3.5 text-sm outline-none transition-colors hover:bg-accent/50 focus-visible:border-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]"
        >
          <span data-time-zone-label={true} className="min-w-0 truncate">
            {(zone ?? browserZone).replaceAll("_", " ")}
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
        className="w-80 gap-0 rounded-lg p-1"
      >
        <Command
          value={highlighted}
          onValueChange={setHighlighted}
          shouldFilter={false}
          className="rounded-none bg-transparent p-0"
        >
          <CommandInput
            value={query}
            onValueChange={search}
            aria-label={t("settings.general.display.timeZoneSearch")}
            placeholder={t("settings.general.display.timeZoneSearch")}
          />
          <CommandList className="max-h-none overflow-visible">
            <CommandEmpty>
              {t("settings.general.display.timeZoneNoResults")}
            </CommandEmpty>
            {showSystem ? (
              <CommandItem
                value={SYSTEM}
                keywords={[systemLabel, browserZone]}
                data-checked={checked === SYSTEM}
                onSelect={pick}
                className="cursor-pointer"
              >
                <span className="min-w-0 truncate">{systemLabel}</span>
                <span className="min-w-0 truncate text-xs text-muted-foreground">
                  {browserZone.replaceAll("_", " ")}
                </span>
              </CommandItem>
            ) : null}
            <div
              onScroll={(event) =>
                setScrolled(event.currentTarget.scrollTop > 0)
              }
              className={cn(
                "hover-scrollbar max-h-64 overflow-y-auto overscroll-contain",
                scrolled &&
                  "[mask-image:linear-gradient(to_bottom,transparent_0,#000_14px)]",
              )}
            >
              {shownZones.map(({ id, label, offset }) => (
                <CommandItem
                  key={id}
                  value={id}
                  keywords={[label, offset]}
                  data-checked={checked === id}
                  onSelect={pick}
                  className="cursor-pointer"
                >
                  <span className="min-w-0 truncate">{label}</span>
                  <span className="shrink-0 text-xs text-muted-foreground tabular-nums">
                    {offset}
                  </span>
                </CommandItem>
              ))}
            </div>
          </CommandList>
        </Command>
        <label className="mt-1 flex cursor-pointer items-center justify-between gap-3 border-t border-border/60 px-2 pt-2 pb-1 text-sm">
          {t("settings.general.display.timeFormat24")}
          <Switch
            checked={is24Hour}
            onCheckedChange={(next) => setTimeFormat(next ? "24h" : "12h")}
          />
        </label>
      </PopoverContent>
    </Popover>
  );
}
