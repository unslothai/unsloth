// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Switch } from "@/components/ui/switch";
import {
  BARE_SELECT,
  CARD,
  Row,
} from "@/features/scheduled-tasks/schedule-fields";
import { TimeField } from "@/features/scheduled-tasks/time-field";
import { useLocale, useT } from "@/i18n";
import type { ReactElement } from "react";
import { useClawView } from "../chat/use-claw-view";
import { useClawStore } from "../store";
import type { ClawJobs, ClawSettings } from "../types";
import { ClawModelChoice, ModelGone } from "../pickers";
import { FailedRun, MinutesSelect } from "./job-item";
import { failureReason } from "./run-labels";

const INTERVALS = [5, 10, 15, 30, 60, 120, 240, 720, 1440];
const QUIET = `${BARE_SELECT} mr-0 rounded-full px-2 [&>svg]:hidden`;

export function HeartbeatDialog({
  beat,
  patch,
  onRetry,
  onClose,
}: {
  beat: ClawJobs["heartbeat"];
  patch: (heartbeat: Partial<ClawSettings["heartbeat"]>) => void;
  onRetry: () => void;
  onClose: () => void;
}): ReactElement {
  const t = useT();
  const locale = useLocale();
  const { openConversation } = useClawView();
  const last = beat.last_run;
  const quiet = Boolean(beat.quiet_start && beat.quiet_end);
  const quietLabel = t("claw.jobs.quietHours");
  const interval = (minutes: number) => {
    const hours = minutes >= 60 && minutes % 60 === 0;
    return new Intl.NumberFormat(locale, {
      style: "unit",
      unit: hours ? "hour" : "minute",
      unitDisplay: "short",
    }).format(hours ? minutes / 60 : minutes);
  };
  return (
    <Dialog open={true} onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        className="dialog-soft-surface flex flex-col gap-4 sm:max-w-lg"
        data-claw-heartbeat-dialog=""
      >
        <DialogHeader>
          <DialogTitle>{t("claw.jobs.heartbeat")}</DialogTitle>
          <DialogDescription>{t("claw.jobs.heartbeatOff")}</DialogDescription>
        </DialogHeader>
        {!beat.running && last?.status === "failed" ? (
          <FailedRun
            reason={failureReason(last, t)}
            onRetry={() => {
              onRetry();
              onClose();
            }}
          />
        ) : null}
        <div className={CARD}>
          <Row label={t("claw.jobs.checkEvery")}>
            <MinutesSelect
              value={beat.every_minutes}
              choices={INTERVALS}
              label={t("claw.jobs.checkEvery")}
              format={interval}
              onChange={(everyMinutes) =>
                patch({ every_minutes: everyMinutes })
              }
              className={BARE_SELECT}
            />
          </Row>
          <Row
            label={t("scheduledTasks.form.model")}
            description={beat.model_problem ? <ModelGone model={beat.model} /> : undefined}
          >
            <ClawModelChoice value={beat.model} onChange={(model) => patch({ model })} />
          </Row>
          <Row label={quietLabel} hint={t("claw.jobs.quietHoursHint")}>
            {quiet ? (
              <span className="mr-1 flex items-center text-muted-foreground">
                <TimeField
                  value={beat.quiet_start as string}
                  label={`${quietLabel}: ${t("scheduledTasks.form.windowFrom")}`}
                  onChange={(quietStart) => patch({ quiet_start: quietStart })}
                  className={QUIET}
                />
                <span aria-hidden={true}>–</span>
                <TimeField
                  value={beat.quiet_end as string}
                  label={`${quietLabel}: ${t("scheduledTasks.form.windowTo")}`}
                  onChange={(quietEnd) => patch({ quiet_end: quietEnd })}
                  className={QUIET}
                />
              </span>
            ) : null}
            <Switch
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
          </Row>
        </div>
        <DialogFooter>
          <Button
            type="button"
            variant="muted"
            onClick={() => {
              onClose();
              useClawStore.setState({ memoryFile: "HEARTBEAT.md" });
              openConversation(null, "memory");
            }}
          >
            {t("claw.jobs.editHeartbeat")}
          </Button>
          <Button type="button" onClick={onClose}>
            {t("common.done")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
