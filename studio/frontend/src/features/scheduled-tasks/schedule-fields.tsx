// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  InformationCircleIcon,
  MinusSignIcon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type Dispatch,
  type ReactNode,
  type SetStateAction,
  useId,
  useState,
} from "react";
import { Calendar } from "@/components/ui/calendar";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { useTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import {
  clockFace,
  formUsesStart,
  formatDay,
  INTERVAL_UNITS,
  type IntervalUnit,
  intervalUnitName,
  ISO_WEEKDAYS,
  localDateKey,
  MAX_EVERY,
  nextMonthDateKey,
  REPEAT_KINDS,
  type RepeatKind,
  type ScheduleForm,
  weekdayName,
  zoneDateKey,
} from "./schedule";

const REPEAT_LABELS: Record<RepeatKind, TranslationKey> = {
  once: "scheduledTasks.form.once",
  hourly: "scheduledTasks.form.hourly",
  daily: "scheduledTasks.form.daily",
  weekdays: "scheduledTasks.form.weekdays",
  weekly: "scheduledTasks.form.weekly",
  monthly: "scheduledTasks.form.monthly",
  custom: "scheduledTasks.form.custom",
};
const DAYS_OF_MONTH = Array.from({ length: 31 }, (_, index) => index + 1);

export function Row({
  id,
  label,
  hint,
  description,
  descriptionId,
  children,
}: {
  id?: string;
  label: string;
  hint?: string;
  description?: ReactNode;
  descriptionId?: string;
  children: ReactNode;
}) {
  const line = (
    <div
      className={cn(
        "flex min-h-14 flex-wrap items-center justify-between gap-x-4 gap-y-2 px-5 py-2 [&>:last-child]:ms-auto",
        description && "min-h-12 pb-0",
      )}
    >
      <span className="flex items-center gap-1.5">
        {id ? (
          <label htmlFor={id} className="text-ui-15 text-foreground">
            {label}
          </label>
        ) : (
          <span className="text-ui-15 text-foreground">{label}</span>
        )}
        {hint && (
          <Tooltip>
            <TooltipTrigger asChild={true}>
              <button
                type="button"
                aria-label={hint}
                className="relative inline-flex rounded text-muted-foreground transition-colors after:absolute after:-inset-1.5 after:content-[''] hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              >
                <HugeiconsIcon
                  icon={InformationCircleIcon}
                  className="size-[var(--ui-icon-size-hint)]"
                />
              </button>
            </TooltipTrigger>
            <TooltipContent className="max-w-[calc(300px*var(--ui-space-scale,1))] text-ui-11 leading-snug">
              {hint}
            </TooltipContent>
          </Tooltip>
        )}
      </span>
      {children}
    </div>
  );
  if (!description) return line;
  return (
    <div>
      {line}
      <p
        id={descriptionId}
        role="note"
        className="px-5 pb-3 text-ui-13 leading-snug text-muted-foreground"
      >
        <bdi>{description}</bdi>
      </p>
    </div>
  );
}

// Dark mode separates by fill, not outline: a white wash on the card surface, no borders or dividers.
export const CARD =
  "flex flex-col divide-y divide-border overflow-hidden rounded-[20px] border border-border dark:divide-y-0 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]";
export const BARE_SELECT =
  "-mr-1.5 h-9 w-auto gap-1.5 border-none bg-transparent px-3.5 text-ui-15 text-muted-foreground shadow-none hover:text-foreground focus-visible:ring-1 dark:bg-transparent";
const STEPPER =
  "flex h-7 shrink-0 items-center rounded-full border border-border bg-background p-0.5 transition-colors has-[input:focus-visible]:border-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:has-[input:focus-visible]:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]";
const STEP_BUTTON =
  "relative after:absolute after:inset-x-0 after:-inset-y-1.5 after:content-[''] flex aspect-square h-full cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-[rgb(0_0_0_/_calc(0.06*var(--contrast-wash-gain,1)))] hover:text-foreground active:bg-[rgb(0_0_0_/_calc(0.1*var(--contrast-wash-gain,1)))] disabled:cursor-default disabled:bg-transparent disabled:opacity-35 dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:active:bg-[rgb(255_255_255_/_calc(0.15*var(--contrast-wash-gain,1)))] [-webkit-tap-highlight-color:transparent]";

export function CountStepper({
  id,
  value,
  min,
  max,
  step: by = 1,
  disabled,
  onChange,
}: {
  id: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  disabled?: boolean;
  onChange: (value: number) => void;
}) {
  const step = (direction: 1 | -1) => {
    const from = Number.isNaN(value) ? min - direction * by : value;
    onChange(Math.min(max, Math.max(min, Math.round(from) + direction * by)));
  };
  const button = (direction: 1 | -1) => (
    <button
      type="button"
      tabIndex={-1}
      aria-hidden={true}
      disabled={disabled || (direction === -1 ? value <= min : value >= max)}
      onMouseDown={(event) => event.preventDefault()}
      onClick={() => step(direction)}
      className={STEP_BUTTON}
    >
      <HugeiconsIcon
        icon={direction === 1 ? PlusSignIcon : MinusSignIcon}
        strokeWidth={2}
        className="size-3"
      />
    </button>
  );
  return (
    <span className={cn(STEPPER, disabled && "opacity-50")}>
      {button(-1)}
      <input
        id={id}
        type="number"
        inputMode="numeric"
        min={min}
        max={max}
        step={1}
        autoComplete="off"
        value={Number.isNaN(value) ? "" : value}
        onChange={(event) => onChange(event.target.valueAsNumber)}
        disabled={disabled}
        className={cn(
          max > 999 ? "w-9" : "w-6",
          "h-full min-w-0 bg-transparent text-center text-ui-14 text-foreground tabular-nums outline-none disabled:cursor-not-allowed dark:[color-scheme:dark]",
        )}
      />
      {button(1)}
    </span>
  );
}

// Its scroll buttons paint the base popover colour, which shows as bands on the lifted dark menu.
export const LONG_LIST =
  "max-h-[min(--spacing(72),var(--radix-select-content-available-height))] [&_[data-slot^=select-scroll]]:bg-transparent";

const HOURS = Array.from({ length: 24 }, (_, hour) => hour);
const MINUTES = Array.from({ length: 60 }, (_, minute) => minute);
const NO_ICON = "hidden";
const SEGMENT =
  "h-9 w-auto gap-0 border-none bg-transparent px-0.5 text-ui-15 text-muted-foreground tabular-nums shadow-none hover:text-foreground focus-visible:ring-1 dark:bg-transparent";

function ClockPicker({
  id,
  label,
  value,
  onChange,
  disabled,
}: {
  id?: string;
  label: string;
  value: string;
  onChange: (next: string) => void;
  disabled: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const face = clockFace(locale);
  const [hour, minute] = value.split(":").map(Number);
  const set = (nextHour: number, nextMinute: number) =>
    onChange(
      `${String(nextHour).padStart(2, "0")}:${String(nextMinute).padStart(2, "0")}`,
    );
  const pm = hour >= 12;
  const hourItems = face.twelve
    ? HOURS.slice(0, 12).map((h) => h + (pm ? 12 : 0))
    : HOURS;
  const period = face.twelve && (
    <Select
      value={pm ? "pm" : "am"}
      onValueChange={(next) =>
        set((hour % 12) + (next === "pm" ? 12 : 0), minute)
      }
      disabled={disabled}
    >
      <SelectTrigger
        aria-label={`${label}, ${face.periods[0]}/${face.periods[1]}`}
        className={cn(SEGMENT, face.periodFirst ? "mr-1" : "ml-1")}
        iconClassName={NO_ICON}
      >
        <SelectValue />
      </SelectTrigger>
      <SelectContent align="end">
        <SelectItem value="am">{face.periods[0]}</SelectItem>
        <SelectItem value="pm">{face.periods[1]}</SelectItem>
      </SelectContent>
    </Select>
  );
  return (
    <span className="flex items-center">
      {face.periodFirst && period}
      <Select
        value={String(hour)}
        onValueChange={(next) => set(Number(next), minute)}
        disabled={disabled}
      >
        <SelectTrigger
          id={id}
          aria-label={`${label}, ${t("scheduledTasks.form.hour")}`}
          className={SEGMENT}
          iconClassName={NO_ICON}
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent align="end" className={LONG_LIST}>
          {hourItems.map((h) => (
            <SelectItem key={h} value={String(h)}>
              {face.twelve ? String(h % 12 || 12) : String(h).padStart(2, "0")}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <span aria-hidden={true} className="text-ui-15 text-muted-foreground">
        :
      </span>
      <Select
        value={String(minute)}
        onValueChange={(next) => set(hour, Number(next))}
        disabled={disabled}
      >
        <SelectTrigger
          aria-label={`${label}, ${t("scheduledTasks.form.minute")}`}
          className={SEGMENT}
          iconClassName={NO_ICON}
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent align="end" className={LONG_LIST}>
          {MINUTES.map((m) => (
            <SelectItem key={m} value={String(m)}>
              {String(m).padStart(2, "0")}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {!face.periodFirst && period}
    </span>
  );
}

function keyDay(key: string): Date {
  const [year, month, day] = key.split("-").map(Number);
  return new Date(year, month - 1, day);
}

function DateField({
  id,
  label,
  value,
  min,
  onChange,
  disabled,
  className,
}: {
  id?: string;
  label: string;
  value: string;
  min?: string;
  onChange: (day: string) => void;
  disabled: boolean;
  className?: string;
}) {
  const locale = useLocale();
  const [open, setOpen] = useState(false);
  const day = keyDay(value);
  const first = min ? keyDay(min) : undefined;
  const text = formatDay(value, locale);
  return (
    <Popover open={open} onOpenChange={setOpen} modal={true}>
      <PopoverTrigger asChild={true}>
        <button
          id={id}
          type="button"
          aria-label={`${label}, ${text}`}
          disabled={disabled}
          className={cn(
            BARE_SELECT,
            "flex cursor-pointer items-center disabled:cursor-not-allowed",
            className,
          )}
        >
          <bdi>{text}</bdi>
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
        className="w-auto rounded-lg p-2"
      >
        <Calendar
          mode="single"
          required={true}
          selected={day}
          defaultMonth={day}
          startMonth={first}
          showOutsideDays={false}
          // Six rows every month, so paging never resizes the popover and flips its side.
          fixedWeeks={true}
          disabled={first && { before: first }}
          onSelect={(picked) => {
            onChange(localDateKey(picked));
            setOpen(false);
          }}
        />
      </PopoverContent>
    </Popover>
  );
}

function WeekdayToggles({
  selected,
  onToggle,
  disabled,
}: {
  selected: readonly number[];
  onToggle: (day: number) => void;
  disabled: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  return (
    <div
      role="group"
      aria-label={t("scheduledTasks.form.days")}
      className="flex flex-wrap justify-end gap-1"
    >
      {ISO_WEEKDAYS.map((day) => {
        const on = selected.includes(day);
        return (
          <button
            key={day}
            type="button"
            aria-pressed={on}
            title={weekdayName(day, locale, "long")}
            disabled={disabled}
            onClick={() => onToggle(day)}
            className={cn(
              "h-8 min-w-11 cursor-pointer rounded-full px-2.5 text-ui-13 font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50",
              on
                ? "bg-primary text-primary-foreground"
                : "bg-muted text-muted-foreground hover:text-foreground dark:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:text-foreground/75",
            )}
          >
            {weekdayName(day, locale, "short")}
          </button>
        );
      })}
    </div>
  );
}

// Select values cannot be empty, so null (the model's default, no project) has a stand-in.
const MINUTES_KIND = "minutes";

type FieldProps = {
  form: ScheduleForm;
  onChange: Dispatch<SetStateAction<ScheduleForm>>;
  timeZone: string;
  now: Date;
  disabled: boolean;
};

/** When a task or an agent's job runs: how often, then only the choices that repeat needs. */
export function ScheduleFields({
  form,
  onChange,
  timeZone,
  now,
  disabled,
  minutes = null,
  onMinutes,
  children,
}: FieldProps & {
  /** Offered with `onMinutes`: a plain interval in minutes, used instead of the form while set. */
  minutes?: number | null;
  onMinutes?: (minutes: number | null) => void;
  children?: ReactNode;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const ids = useId();
  const unit = form.repeat === "custom" ? form.unit : null;
  const pickDays = form.repeat === "weekly" || unit === "weeks";
  const pickMonthDay = form.repeat === "monthly" || unit === "months";
  const hourWindow = form.repeat === "hourly" && form.windowed;
  const patch = (next: Partial<ScheduleForm>) =>
    onChange((current) => ({ ...current, ...next }));
  const toggleDay = (field: "days" | "hourDays", day: number) =>
    onChange((current) => ({
      ...current,
      [field]: current[field].includes(day)
        ? current[field].filter((entry) => entry !== day)
        : [...current[field], day],
    }));
  return (
    <>
      <div className={CARD}>
        <Row id={`${ids}-repeat`} label={t("scheduledTasks.form.repeat")}>
          <Select
            value={minutes ? MINUTES_KIND : form.repeat}
            onValueChange={(value) => {
              onMinutes?.(value === MINUTES_KIND ? 30 : null);
              if (value !== MINUTES_KIND)
                patch({ repeat: value as RepeatKind });
            }}
            disabled={disabled}
          >
            <SelectTrigger id={`${ids}-repeat`} className={BARE_SELECT}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              {onMinutes && (
                <SelectItem value={MINUTES_KIND}>
                  {t("claw.jobs.minutesKind")}
                </SelectItem>
              )}
              {REPEAT_KINDS.map((kind) => (
                <SelectItem key={kind} value={kind}>
                  {t(REPEAT_LABELS[kind])}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Row>
        {minutes !== null ? (
          <Row id={`${ids}-minutes`} label={t("claw.jobs.intervalMinutes")}>
            <CountStepper
              id={`${ids}-minutes`}
              value={minutes}
              min={5}
              max={1440}
              step={5}
              disabled={disabled}
              onChange={(next) => onMinutes?.(next)}
            />
          </Row>
        ) : (
          <>
            {form.repeat === "custom" && (
              <Row id={`${ids}-every`} label={t("scheduledTasks.form.every")}>
                <span className="flex min-w-0 flex-wrap items-center justify-end gap-x-0.5 gap-y-1">
                  <CountStepper
                    id={`${ids}-every`}
                    value={form.every}
                    min={1}
                    max={MAX_EVERY}
                    disabled={disabled}
                    onChange={(every) => patch({ every })}
                  />
                  <Select
                    value={form.unit}
                    onValueChange={(value) =>
                      patch({ unit: value as IntervalUnit })
                    }
                    disabled={disabled}
                  >
                    <SelectTrigger
                      aria-label={t("scheduledTasks.form.every")}
                      className={cn(
                        BARE_SELECT,
                        "min-w-0 ps-2.5 *:data-[slot=select-value]:block *:data-[slot=select-value]:truncate",
                      )}
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent align="end">
                      {INTERVAL_UNITS.map((unit) => (
                        <SelectItem key={unit} value={unit}>
                          {intervalUnitName(unit, form.every, locale)}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </span>
              </Row>
            )}
            {form.repeat === "hourly" && (
              <Row
                id={`${ids}-hours`}
                label={t("scheduledTasks.form.intervalHours")}
              >
                <CountStepper
                  id={`${ids}-hours`}
                  value={form.hours}
                  min={1}
                  max={24}
                  disabled={disabled}
                  onChange={(hours) => patch({ hours })}
                />
              </Row>
            )}
            {form.repeat === "hourly" && (
              <Row
                id={`${ids}-between`}
                label={t("scheduledTasks.form.between")}
              >
                <span className="flex items-center gap-2">
                  {form.windowed && (
                    <span className="flex items-center">
                      <ClockPicker
                        label={`${t("scheduledTasks.form.between")}, ${t("scheduledTasks.form.windowFrom")}`}
                        value={form.windowFrom}
                        onChange={(windowFrom) => patch({ windowFrom })}
                        disabled={disabled}
                      />
                      <span
                        aria-hidden={true}
                        className="px-1.5 text-ui-15 text-muted-foreground"
                      >
                        –
                      </span>
                      <ClockPicker
                        label={`${t("scheduledTasks.form.between")}, ${t("scheduledTasks.form.windowTo")}`}
                        value={form.windowTo}
                        onChange={(windowTo) => patch({ windowTo })}
                        disabled={disabled}
                      />
                    </span>
                  )}
                  <Switch
                    id={`${ids}-between`}
                    checked={form.windowed}
                    onCheckedChange={(windowed) => patch({ windowed })}
                    disabled={disabled}
                  />
                </span>
              </Row>
            )}
            {hourWindow && (
              <Row label={t("scheduledTasks.form.days")}>
                <WeekdayToggles
                  selected={form.hourDays}
                  onToggle={(day) => toggleDay("hourDays", day)}
                  disabled={disabled}
                />
              </Row>
            )}
            {form.repeat === "once" && (
              <Row id={`${ids}-date`} label={t("scheduledTasks.form.date")}>
                <DateField
                  id={`${ids}-date`}
                  value={form.date}
                  label={t("scheduledTasks.form.date")}
                  min={zoneDateKey(now, timeZone)}
                  onChange={(date) => patch({ date })}
                  disabled={disabled}
                />
              </Row>
            )}
            {pickMonthDay && (
              <Row
                id={`${ids}-day`}
                label={t("scheduledTasks.form.dayOfMonth")}
              >
                <Select
                  value={String(form.dayOfMonth)}
                  onValueChange={(value) =>
                    patch({ dayOfMonth: Number(value) })
                  }
                  disabled={disabled}
                >
                  <SelectTrigger id={`${ids}-day`} className={BARE_SELECT}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent align="end" className={LONG_LIST}>
                    {DAYS_OF_MONTH.map((day) => (
                      <SelectItem key={day} value={String(day)}>
                        {day}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </Row>
            )}
            {pickDays && (
              <Row label={t("scheduledTasks.form.days")}>
                <WeekdayToggles
                  selected={form.days}
                  onToggle={(day) => toggleDay("days", day)}
                  disabled={disabled}
                />
              </Row>
            )}
            {formUsesStart(form) && (
              <Row
                id={`${ids}-start`}
                label={t("scheduledTasks.form.starts")}
                hint={t("scheduledTasks.form.startsHint")}
              >
                <DateField
                  id={`${ids}-start`}
                  label={t("scheduledTasks.form.starts")}
                  value={form.start}
                  onChange={(start) => patch({ start })}
                  disabled={disabled}
                />
              </Row>
            )}
            {form.repeat !== "hourly" && (
              <Row id={`${ids}-time`} label={t("scheduledTasks.form.time")}>
                <ClockPicker
                  id={`${ids}-time`}
                  label={t("scheduledTasks.form.time")}
                  value={form.time}
                  onChange={(time) => patch({ time })}
                  disabled={disabled}
                />
              </Row>
            )}
          </>
        )}
        {children}
      </div>
      {minutes === null && form.repeat === "hourly" && !form.windowed && (
        <p className="-mt-2 px-1 text-ui-13 text-muted-foreground">
          {t("scheduledTasks.form.hourlyNote")}
        </p>
      )}
      {minutes === null && pickMonthDay && form.dayOfMonth > 28 && (
        <p className="-mt-2 px-1 text-ui-13 text-muted-foreground">
          {t("scheduledTasks.form.lastDayNote")}
        </p>
      )}
    </>
  );
}

export function EndsRow({
  form,
  onChange,
  timeZone,
  now,
  disabled,
}: FieldProps) {
  const t = useT();
  const ids = useId();
  const patch = (next: Partial<ScheduleForm>) =>
    onChange((current) => ({ ...current, ...next }));
  if (form.repeat === "once") return null;
  return (
    <Row id={`${ids}-ends`} label={t("scheduledTasks.form.ends")}>
      <span className="flex flex-wrap items-center justify-end">
        {form.until !== "" && (
          <DateField
            label={t("scheduledTasks.form.endsOn")}
            value={form.until}
            min={zoneDateKey(now, timeZone)}
            onChange={(until) => patch({ until })}
            disabled={disabled}
            className="mr-0"
          />
        )}
        <Select
          value={form.until === "" ? "never" : "on"}
          onValueChange={(value) =>
            patch({
              until: value === "never" ? "" : nextMonthDateKey(now, timeZone),
            })
          }
          disabled={disabled}
        >
          <SelectTrigger id={`${ids}-ends`} className={BARE_SELECT}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="end">
            <SelectItem value="never">
              {t("scheduledTasks.form.endsNever")}
            </SelectItem>
            <SelectItem value="on">
              {t("scheduledTasks.form.endsOn")}
            </SelectItem>
          </SelectContent>
        </Select>
      </span>
    </Row>
  );
}
