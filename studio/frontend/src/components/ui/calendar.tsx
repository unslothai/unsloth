// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import * as React from "react";
import {
  type DayButton,
  DayPicker,
  type DayPickerLocale,
  getDefaultClassNames,
  type Numerals,
} from "react-day-picker";

import { Button, buttonVariants } from "@/components/ui/button";
import {
  ChevronDownStandardIcon,
  ChevronLeftStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { getLocale, type Locale, subscribeLocale, useLocale } from "@/i18n";
import { HugeiconsIcon } from "@hugeicons/react";

// DayPicker's translations (month and weekday names, first day of the week, screen-reader labels),
// one chunk per app locale. English is its built-in default.
const DAY_PICKER_LOCALES: Record<Locale, (() => Promise<DayPickerLocale>) | null> = {
  en: null,
  "zh-CN": () => import("react-day-picker/locale/zh-CN").then((m) => m.zhCN),
  "zh-TW": () => import("react-day-picker/locale/zh-TW").then((m) => m.zhTW),
  ja: () => import("react-day-picker/locale/ja").then((m) => m.ja),
  ko: () => import("react-day-picker/locale/ko").then((m) => m.ko),
  es: () => import("react-day-picker/locale/es").then((m) => m.es),
  "es-419": () => import("react-day-picker/locale/es").then((m) => m.es),
  "pt-BR": () => import("react-day-picker/locale/pt-BR").then((m) => m.ptBR),
  fr: () => import("react-day-picker/locale/fr").then((m) => m.fr),
  de: () => import("react-day-picker/locale/de").then((m) => m.de),
  it: () => import("react-day-picker/locale/it").then((m) => m.it),
  ru: () => import("react-day-picker/locale/ru").then((m) => m.ru),
  sv: () => import("react-day-picker/locale/sv").then((m) => m.sv),
  hi: () => import("react-day-picker/locale/hi").then((m) => m.hi),
  ar: () => import("react-day-picker/locale/ar").then((m) => m.ar),
  he: () => import("react-day-picker/locale/he").then((m) => m.he),
  id: () => import("react-day-picker/locale/id").then((m) => m.id),
  vi: () => import("react-day-picker/locale/vi").then((m) => m.vi),
  tr: () => import("react-day-picker/locale/tr").then((m) => m.tr),
  pl: () => import("react-day-picker/locale/pl").then((m) => m.pl),
  uk: () => import("react-day-picker/locale/uk").then((m) => m.uk),
  th: () => import("react-day-picker/locale/th").then((m) => m.th),
  fa: () => import("react-day-picker/locale/fa-IR").then((m) => m.faIR),
  cs: () => import("react-day-picker/locale/cs").then((m) => m.cs),
  nl: () => import("react-day-picker/locale/nl").then((m) => m.nl),
};

const loadedDayPickerLocales = new Map<Locale, DayPickerLocale>();
const dayPickerLocaleListeners = new Set<() => void>();

function loadDayPickerLocale(locale: Locale) {
  const load = DAY_PICKER_LOCALES[locale];
  if (!load || loadedDayPickerLocales.has(locale)) return;
  load()
    .then((dayPickerLocale) => {
      loadedDayPickerLocales.set(locale, dayPickerLocale);
      for (const listener of dayPickerLocaleListeners) listener();
    })
    // A chunk that fails to load leaves the calendar in English.
    .catch(() => {});
}

// Loaded with the app locale, not when a calendar opens: swapping the locale in under an open
// calendar re-renders the day that holds focus, and focus falls back to the dialog.
loadDayPickerLocale(getLocale());
subscribeLocale(() => loadDayPickerLocale(getLocale()));

function subscribeDayPickerLocales(listener: () => void) {
  dayPickerLocaleListeners.add(listener);
  return () => {
    dayPickerLocaleListeners.delete(listener);
  };
}

/** The app locale's DayPicker locale and digits; English until its chunk arrives. */
function useDayPickerLocale(): { locale?: DayPickerLocale; numerals: Numerals } {
  const locale = useLocale();
  const dayPickerLocale = React.useSyncExternalStore(subscribeDayPickerLocales, () =>
    loadedDayPickerLocales.get(locale),
  );
  const numerals = React.useMemo(
    // Persian digits for Persian, matching the dates Intl writes elsewhere.
    () => new Intl.NumberFormat(locale).resolvedOptions().numberingSystem as Numerals,
    [locale],
  );
  return { locale: dayPickerLocale, numerals };
}

function Calendar({
  className,
  classNames,
  showOutsideDays = true,
  captionLayout = "label",
  buttonVariant = "ghost",
  formatters,
  components,
  ...props
}: React.ComponentProps<typeof DayPicker> & {
  buttonVariant?: React.ComponentProps<typeof Button>["variant"];
}) {
  const defaultClassNames = getDefaultClassNames();
  const appLocale = useDayPickerLocale();

  return (
    <DayPicker
      locale={appLocale.locale}
      numerals={appLocale.numerals}
      showOutsideDays={showOutsideDays}
      className={cn(
        "p-3 [--cell-radius:var(--radius-4xl)] [--cell-size:--spacing(8)] bg-background group/calendar [[data-slot=card-content]_&]:bg-transparent [[data-slot=popover-content]_&]:bg-transparent",
        String.raw`rtl:**:[.rdp-button\_next>svg]:rotate-180`,
        String.raw`rtl:**:[.rdp-button\_previous>svg]:rotate-180`,
        className,
      )}
      captionLayout={captionLayout}
      formatters={{
        formatMonthDropdown: (date) =>
          date.toLocaleString("default", { month: "short" }),
        ...formatters,
      }}
      classNames={{
        root: cn("w-fit", defaultClassNames.root),
        months: cn(
          "flex gap-4 flex-col md:flex-row relative",
          defaultClassNames.months,
        ),
        month: cn("flex flex-col w-full gap-4", defaultClassNames.month),
        nav: cn(
          "flex items-center gap-1 w-full absolute top-0 inset-x-0 justify-between",
          defaultClassNames.nav,
        ),
        button_previous: cn(
          buttonVariants({ variant: buttonVariant }),
          "size-(--cell-size) aria-disabled:opacity-50 p-0 select-none",
          defaultClassNames.button_previous,
        ),
        button_next: cn(
          buttonVariants({ variant: buttonVariant }),
          "size-(--cell-size) aria-disabled:opacity-50 p-0 select-none",
          defaultClassNames.button_next,
        ),
        month_caption: cn(
          "flex items-center justify-center h-(--cell-size) w-full px-(--cell-size)",
          defaultClassNames.month_caption,
        ),
        dropdowns: cn(
          "w-full flex items-center text-sm font-medium justify-center h-(--cell-size) gap-1.5",
          defaultClassNames.dropdowns,
        ),
        dropdown_root: cn(
          "relative cn-calendar-dropdown-root rounded-(--cell-radius)",
          defaultClassNames.dropdown_root,
        ),
        dropdown: cn(
          "absolute bg-popover inset-0 opacity-0",
          defaultClassNames.dropdown,
        ),
        caption_label: cn(
          "select-none font-medium",
          captionLayout === "label"
            ? "text-sm"
            : "cn-calendar-caption-label rounded-(--cell-radius) flex items-center gap-1 text-sm  [&>svg]:text-muted-foreground [&>svg]:size-3.5",
          defaultClassNames.caption_label,
        ),
        table: "w-full border-collapse",
        weekdays: cn("flex", defaultClassNames.weekdays),
        weekday: cn(
          "text-muted-foreground rounded-(--cell-radius) flex-1 font-normal text-[calc(0.8rem*var(--ui-font-scale,1))] select-none",
          defaultClassNames.weekday,
        ),
        week: cn("flex w-full mt-2", defaultClassNames.week),
        week_number_header: cn(
          "select-none w-(--cell-size)",
          defaultClassNames.week_number_header,
        ),
        week_number: cn(
          "text-[calc(0.8rem*var(--ui-font-scale,1))] select-none text-muted-foreground",
          defaultClassNames.week_number,
        ),
        day: cn(
          // Rounds a range's ends at the row's edges. A single selected day is already a circle: one
          // corner at --cell-radius beside rounded-full ones scales that corner to nothing.
          "relative w-full rounded-(--cell-radius) h-full p-0 text-center [&:last-child[data-selected=true]_button:not([data-selected-single=true])]:rounded-r-(--cell-radius) group/day aspect-square select-none",
          props.showWeekNumber
            ? "[&:nth-child(2)[data-selected=true]_button:not([data-selected-single=true])]:rounded-l-(--cell-radius)"
            : "[&:first-child[data-selected=true]_button:not([data-selected-single=true])]:rounded-l-(--cell-radius)",
          defaultClassNames.day,
        ),
        range_start: cn(
          "rounded-l-(--cell-radius) bg-muted relative after:bg-muted after:absolute after:inset-y-0 after:w-4 after:right-0 -z-0 isolate",
          defaultClassNames.range_start,
        ),
        range_middle: cn("rounded-none", defaultClassNames.range_middle),
        range_end: cn(
          "rounded-r-(--cell-radius) bg-muted relative after:bg-muted-200 after:absolute after:inset-y-0 after:w-4 after:left-0 -z-0 isolate",
          defaultClassNames.range_end,
        ),
        today: cn(
          // Squared to join a range; a single selected today drops it, or its corners show past the circle.
          "bg-muted text-foreground rounded-(--cell-radius) data-[selected=true]:rounded-none [&:has([data-selected-single=true])]:bg-transparent",
          defaultClassNames.today,
        ),
        outside: cn(
          "text-muted-foreground aria-selected:text-muted-foreground",
          defaultClassNames.outside,
        ),
        disabled: cn(
          "text-muted-foreground opacity-50",
          defaultClassNames.disabled,
        ),
        hidden: cn("invisible", defaultClassNames.hidden),
        ...classNames,
      }}
      components={{
        Root: ({ className, rootRef, ...props }) => {
          return (
            <div
              data-slot="calendar"
              ref={rootRef}
              className={cn(className)}
              {...props}
            />
          );
        },
        Chevron: ({ className, orientation, ...props }) => {
          if (orientation === "left") {
            return (
              <HugeiconsIcon
                icon={ChevronLeftStandardIcon}
                strokeWidth={2}
                className={cn("size-4", className)}
                {...props}
              />
            );
          }

          if (orientation === "right") {
            return (
              <HugeiconsIcon
                icon={ChevronRightStandardIcon}
                strokeWidth={2}
                className={cn("size-4", className)}
                {...props}
              />
            );
          }

          return (
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              strokeWidth={2}
              className={cn("size-4", className)}
              {...props}
            />
          );
        },
        DayButton: CalendarDayButton,
        WeekNumber: ({ children, ...props }) => {
          return (
            <td {...props}>
              <div className="flex size-(--cell-size) items-center justify-center text-center">
                {children}
              </div>
            </td>
          );
        },
        ...components,
      }}
      {...props}
    />
  );
}

function CalendarDayButton({
  className,
  day,
  modifiers,
  ...props
}: React.ComponentProps<typeof DayButton>) {
  const defaultClassNames = getDefaultClassNames();

  const ref = React.useRef<HTMLButtonElement>(null);
  React.useEffect(() => {
    if (modifiers.focused) ref.current?.focus();
  }, [modifiers.focused]);

  return (
    // The dark: repeats keep a selected day green under the pointer: dark:hover from the ghost
    // variant sorts after plain data-* selectors and would win.
    <Button
      ref={ref}
      variant="ghost"
      size="icon"
      data-day={day.date.toLocaleDateString()}
      data-selected-single={
        modifiers.selected &&
        !modifiers.range_start &&
        !modifiers.range_end &&
        !modifiers.range_middle
      }
      data-range-start={modifiers.range_start}
      data-range-end={modifiers.range_end}
      data-range-middle={modifiers.range_middle}
      className={cn(
        "data-[selected-single=true]:bg-primary data-[selected-single=true]:text-primary-foreground dark:data-[selected-single=true]:bg-primary dark:data-[selected-single=true]:text-primary-foreground dark:data-[range-start=true]:bg-primary dark:data-[range-start=true]:text-primary-foreground dark:data-[range-end=true]:bg-primary dark:data-[range-end=true]:text-primary-foreground data-[range-middle=true]:bg-muted data-[range-middle=true]:text-foreground data-[range-start=true]:bg-primary data-[range-start=true]:text-primary-foreground data-[range-end=true]:bg-primary data-[range-end=true]:text-primary-foreground group-data-[focused=true]/day:border-ring group-data-[focused=true]/day:ring-ring dark:hover:text-foreground relative isolate z-10 flex aspect-square size-auto w-full min-w-(--cell-size) flex-col gap-1 border-0 leading-none font-normal group-data-[focused=true]/day:relative group-data-[focused=true]/day:z-10 group-data-[focused=true]/day:ring-1 data-[range-end=true]:rounded-(--cell-radius) data-[range-end=true]:rounded-r-(--cell-radius) data-[range-middle=true]:rounded-none data-[range-start=true]:rounded-(--cell-radius) data-[range-start=true]:rounded-l-(--cell-radius) [&>span]:text-xs [&>span]:opacity-70",
        defaultClassNames.day,
        className,
      )}
      {...props}
    />
  );
}

export { Calendar, CalendarDayButton };
