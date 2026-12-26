// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Calendar } from "@/components/ui/calendar";
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useLocale, useT } from "@/i18n";
import { type FormEvent, useId, useMemo, useState } from "react";
import { zoneLabel } from "../../scheduled-tasks/schedule";
import { sleepSlotTime, sleepTimeSlots } from "../utils/chat-sleep";

const MORNING_MINUTES = 9 * 60;
const FOOTER_BUTTON =
  "h-auto px-[calc(18px*var(--ui-space-scale,1))] py-[calc(9px*var(--ui-space-scale,1))] text-ui-15";

export function SleepUntilDialog({
  open,
  onOpenChange,
  onConfirm,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onConfirm: (until: number) => void;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        showCloseButton={false}
        aria-describedby={undefined}
        className="px-9 pt-9 pb-8 sm:max-w-[calc(28rem*var(--ui-space-scale,1))]"
      >
        <SleepUntilForm onOpenChange={onOpenChange} onConfirm={onConfirm} />
      </DialogContent>
    </Dialog>
  );
}

function SleepUntilForm({
  onOpenChange,
  onConfirm,
}: {
  onOpenChange: (open: boolean) => void;
  onConfirm: (until: number) => void;
}) {
  const t = useT();
  const locale = useLocale();
  const timeId = useId();
  const [now] = useState(() => new Date());
  const [day, setDay] = useState(
    () => new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1),
  );
  const [picked, setPicked] = useState(MORNING_MINUTES);

  const slots = useMemo(() => sleepTimeSlots(day, now), [day, now]);
  const minutes = slots.includes(picked) ? picked : slots[0];
  const until = minutes === undefined ? null : sleepSlotTime(day, minutes);

  const timeFormat = useMemo(
    () => new Intl.DateTimeFormat(locale, { hour: "numeric", minute: "2-digit" }),
    [locale],
  );
  const dayFormat = useMemo(
    () => new Intl.DateTimeFormat(locale, // Gregorian like the calendar below, even where a locale defaults otherwise (Thai, Persian).
      { weekday: "short", month: "short", day: "numeric", calendar: "gregory" }),
    [locale],
  );
  const timeZone = Intl.DateTimeFormat().resolvedOptions().timeZone;
  const zone = useMemo(
    () => zoneLabel(timeZone, locale, until ?? now.getTime()),
    [timeZone, locale, until, now],
  );

  function submit(event: FormEvent) {
    event.preventDefault();
    if (until === null) return;
    onConfirm(until);
    onOpenChange(false);
  }

  return (
    <form onSubmit={submit} className="grid gap-5">
      <DialogHeader className="gap-1">
        <DialogTitle>{t("shell.sleep.dialogTitle")}</DialogTitle>
        {until === null ? (
          <p role="alert" className="text-ui-15 text-muted-foreground">
            {t("shell.sleep.dialogNoTimeLeft")}
          </p>
        ) : (
          <p aria-live="polite" className="text-ui-15 text-muted-foreground">
            {t("shell.sleep.dialogWhen", {
              date: dayFormat.format(until),
              time: timeFormat.format(until),
            })}
          </p>
        )}
      </DialogHeader>
      <Calendar
        mode="single"
        required
        selected={day}
        onSelect={setDay}
        defaultMonth={day}
        startMonth={now}
        disabled={{ before: now }}
        showOutsideDays={false}
        className="w-full bg-transparent p-0 [--cell-size:--spacing(10)] [&_td]:w-(--cell-size) [&_th]:w-(--cell-size) [&_td]:flex-none [&_th]:flex-none [&_tr]:justify-between"
      />
      <div className="flex items-center justify-between gap-3 border-t border-border/70 pt-4">
        <label htmlFor={timeId} className="text-sm text-muted-foreground">
          {t("shell.sleep.dialogTime")}
        </label>
        <Select
          value={minutes === undefined ? "" : String(minutes)}
          onValueChange={(value) => setPicked(Number(value))}
          disabled={slots.length === 0}
        >
          <SelectTrigger id={timeId} title={timeZone} className="min-w-36 tabular-nums">
            <SelectValue>
              {until === null ? null : `${timeFormat.format(until)} ${zone}`}
            </SelectValue>
          </SelectTrigger>
          <SelectContent
            scrollButtons={false}
            className="max-h-[min(--spacing(72),var(--radix-select-content-available-height))]"
          >
            {slots.map((slot) => (
              <SelectItem key={slot} value={String(slot)} className="tabular-nums">
                {timeFormat.format(sleepSlotTime(day, slot))}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <DialogFooter className="gap-2">
        <Button
          type="button"
          variant="ghost"
          className={FOOTER_BUTTON}
          onClick={() => onOpenChange(false)}
        >
          {t("shell.sleep.cancel")}
        </Button>
        <Button type="submit" variant="dark" className={FOOTER_BUTTON} disabled={until === null}>
          {t("shell.sleep.confirm")}
        </Button>
      </DialogFooter>
    </form>
  );
}
