// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { useLocale, useT } from "@/i18n";
import { PlayIcon } from "@/lib/play-icon";
import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";
import { clawJobAction, patchClawSettings } from "../api";
import { useClawView } from "../chat/use-claw-view";
import { useClawStore } from "../store";
import type { ClawJobs, ClawSettings } from "../types";
import {
  BARE_SELECT,
  JobItem,
  MinutesSelect,
  ROW_BUTTON,
  Setting,
  useJobActions,
} from "./job-item";
import { outcomeLabel, useWhen } from "./run-labels";
import { RunList } from "./run-list";

const INTERVALS = [5, 10, 15, 30, 60, 120, 240, 720, 1440];
const HALF_HOURS = Array.from(
  { length: 48 },
  (_, index) =>
    `${String(index >> 1).padStart(2, "0")}:${index % 2 ? "30" : "00"}`,
);

/** Listed, not a time field: that follows the browser's 12 or 24 hours, and the times beside it are 24. */
function TimeSelect({
  value,
  label,
  onChange,
}: {
  value: string;
  label: string;
  onChange: (value: string) => void;
}): ReactElement {
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger
        className={BARE_SELECT}
        iconClassName="hidden"
        aria-label={label}
      >
        <SelectValue />
      </SelectTrigger>
      <SelectContent
        align="end"
        className="max-h-[min(--spacing(64),var(--radix-select-content-available-height))]"
      >
        {[...new Set([...HALF_HOURS, value])].sort().map((time) => (
          <SelectItem key={time} value={time}>
            {time}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

export function HeartbeatItem({
  beat,
  reload,
  name,
}: {
  beat: ClawJobs["heartbeat"];
  reload: () => void;
  name: string;
}): ReactElement {
  const t = useT();
  const locale = useLocale();
  const when = useWhen();
  const { openConversation } = useClawView();
  const { act, openRun } = useJobActions(reload);
  const [open, setOpen] = useState(false);
  const patch = (heartbeat: Partial<ClawSettings["heartbeat"]>) =>
    act(() => patchClawSettings({ heartbeat }));
  const quiet = Boolean(beat.quiet_start && beat.quiet_end);
  const last = beat.last_run;
  const failed = last?.status === "failed" || Boolean(last?.retry_at);
  const interval = (minutes: number) => {
    const hours = minutes >= 60 && minutes % 60 === 0;
    return new Intl.NumberFormat(locale, {
      style: "unit",
      unit: hours ? "hour" : "minute",
      unitDisplay: "short",
    }).format(hours ? minutes / 60 : minutes);
  };
  const status = beat.running ? (
    <span className="flex items-center gap-1.5">
      <Spinner className="size-3" />
      {t("claw.jobs.outcome.running")}
    </span>
  ) : beat.enabled ? (
    beat.tasks.length === 0 ? (
      t("claw.jobs.heartbeatNoTasks", { minutes: beat.every_minutes, name })
    ) : (
      t("claw.jobs.heartbeatSummary", {
        minutes: beat.every_minutes,
        next: when(beat.next_run_at) || "-",
      })
    )
  ) : (
    t("claw.jobs.heartbeatOff", { name })
  );
  const quietLabel = t("claw.jobs.quietHours");
  return (
    <div data-claw-heartbeat="">
      <JobItem
        icon={
          <span className="text-ui-20 leading-none" aria-hidden={true}>
            💓
          </span>
        }
        title={t("claw.jobs.heartbeat")}
        status={status}
        problem={
          beat.enabled && last && failed ? outcomeLabel(last, t, when) : null
        }
        problemTitle={last?.error ?? undefined}
        filled={true}
        dimmed={!beat.enabled}
        open={open}
        onToggle={() => setOpen((shown) => !shown)}
        actions={
          <>
            {beat.running ? (
              <Button
                size="sm"
                variant="ghost"
                onClick={() =>
                  openRun(beat.running?.thread_id as string, "heartbeat")
                }
              >
                {t("claw.jobs.openLive")}
              </Button>
            ) : open ? (
              <button
                type="button"
                aria-label={t("claw.jobs.run")}
                title={t("claw.jobs.run")}
                onClick={() => act(() => clawJobAction("heartbeat", "run"))}
                className={ROW_BUTTON}
              >
                <PlayIcon strokeWidth={1.75} className="size-4" />
              </button>
            ) : null}
            <Switch
              checked={beat.enabled}
              onCheckedChange={(enabled) => patch({ enabled })}
              aria-label={t("claw.jobs.heartbeat")}
            />
          </>
        }
      >
        <Setting label={t("claw.jobs.checkEvery")}>
          <MinutesSelect
            value={beat.every_minutes}
            choices={INTERVALS}
            label={t("claw.jobs.checkEvery")}
            format={interval}
            onChange={(everyMinutes) => patch({ every_minutes: everyMinutes })}
          />
        </Setting>
        <Setting label={quietLabel} hint={t("claw.jobs.quietHoursHint")}>
          {quiet ? (
            <span className="mr-1 flex items-center text-muted-foreground">
              <TimeSelect
                value={beat.quiet_start as string}
                label={`${quietLabel}: ${t("scheduledTasks.form.windowFrom")}`}
                onChange={(quietStart) => patch({ quiet_start: quietStart })}
              />
              <span aria-hidden={true}>–</span>
              <TimeSelect
                value={beat.quiet_end as string}
                label={`${quietLabel}: ${t("scheduledTasks.form.windowTo")}`}
                onChange={(quietEnd) => patch({ quiet_end: quietEnd })}
              />
            </span>
          ) : null}
          <Switch
            size="sm"
            className="mr-2"
            checked={quiet}
            aria-label={quietLabel}
            onCheckedChange={(on) =>
              patch(
                on
                  ? { quiet_start: "22:00", quiet_end: "07:00" }
                  : { quiet_start: null, quiet_end: null },
              )
            }
            data-claw-quiet=""
          />
        </Setting>
        <button
          type="button"
          onClick={() => {
            useClawStore.setState({ memoryFile: "HEARTBEAT.md" });
            openConversation(null, "memory");
          }}
          className="flex min-h-11 cursor-pointer items-center justify-between gap-3 text-left text-ui-13 text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        >
          {t("claw.jobs.editHeartbeat")}
          <span className="flex items-center gap-1 text-muted-foreground tabular-nums">
            {beat.tasks.length}
            <HugeiconsIcon
              icon={ArrowRight01Icon}
              strokeWidth={1.75}
              className="size-3.5"
            />
          </span>
        </button>
        <RunList slug="heartbeat" latest={last} openRun={openRun} />
      </JobItem>
    </div>
  );
}
