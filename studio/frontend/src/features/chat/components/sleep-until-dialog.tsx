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
import { sleepSlotTime, sleepTimeSlots } from "../utils/chat-sleep";

const MORNING_MINUTES = 9 * 60;

/** The "Custom…" step of Sleep: a day and a time of day, in the user's own time zone. */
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
      {/* Cancel closes it: a second close control in the corner would say the same thing. */}
      <DialogContent
        showCloseButton={false}
        // The title says it all; there is no description to point at.
        aria-describedby={undefined}
        className="sm:max-w-[calc(26rem*var(--ui-space-scale,1))]"
      >
        {/* Mounted per opening, so each starts from its own defaults. */}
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
  // "Now" as of opening: the days and times on offer do not shift while the dialog is read.
  const [now] = useState(() => new Date());
  // Tomorrow morning, the commonest pick.
  const [day, setDay] = useState(
    () => new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1),
  );
  const [picked, setPicked] = useState(MORNING_MINUTES);

  const slots = useMemo(() => sleepTimeSlots(day, now), [day, now]);
  // Today's earlier times are gone: fall to the first one left.
  const minutes = slots.includes(picked) ? picked : slots[0];
  const until = minutes === undefined ? null : sleepSlotTime(day, minutes);

  const timeFormat = useMemo(
    () => new Intl.DateTimeFormat(locale, { hour: "numeric", minute: "2-digit" }),
    [locale],
  );
  const dayFormat = useMemo(
    () => new Intl.DateTimeFormat(locale, // Gregorian, as the calendar below is, even where the locale's default is not (Thai, Persian).
      { weekday: "short", month: "short", day: "numeric", calendar: "gregory" }),
    [locale],
  );

  function submit(event: FormEvent) {
    event.preventDefault();
    if (until === null) return;
    onConfirm(until);
    onOpenChange(false);
  }

  return (
    <form onSubmit={submit} className="grid gap-4">
      <DialogHeader>
        {/* The title is the answer: the moment the day and time below resolve to. */}
        <DialogTitle aria-live="polite">
          {until === null
            ? t("shell.sleep.dialogTitle")
            : t("shell.sleep.dialogTitleAt", {
                date: dayFormat.format(until),
                time: timeFormat.format(until),
              })}
        </DialogTitle>
        {until === null ? (
          <p role="alert" className="text-sm text-muted-foreground">
            {t("shell.sleep.dialogNoTimeLeft")}
          </p>
        ) : null}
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
        // Fixed-size day circles spread across the width, rather than circles that grow with it.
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
          <SelectTrigger id={timeId} className="w-36 tabular-nums">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {slots.map((slot) => (
              <SelectItem key={slot} value={String(slot)} className="tabular-nums">
                {timeFormat.format(sleepSlotTime(day, slot))}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <DialogFooter>
        <Button type="button" variant="outline" onClick={() => onOpenChange(false)}>
          {t("shell.sleep.cancel")}
        </Button>
        <Button type="submit" variant="dark" disabled={until === null}>
          {t("shell.sleep.confirm")}
        </Button>
      </DialogFooter>
    </form>
  );
}
