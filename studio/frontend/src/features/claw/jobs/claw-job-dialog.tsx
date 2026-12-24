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
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import {
  type TaskSchedule,
  browserTimeZone,
  defaultScheduleForm,
  formFromSchedule,
  sameSchedule,
  scheduleFormComplete,
  scheduleFromForm,
} from "@/features/scheduled-tasks/schedule";
import {
  BARE_SELECT,
  CARD,
  PeriodRows,
  Row,
  ScheduleFields,
} from "@/features/scheduled-tasks/schedule-fields";
import { EffortRow } from "@/features/scheduled-tasks/effort-row";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { useT } from "@/i18n";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useId, useState } from "react";
import {
  createClawJob,
  getClawJob,
  patchClawJob,
  previewClawSchedule,
} from "../api";
import { useClawStore } from "../store";
import type { ClawJob, ClawSchedule, ClawSchedulePreview } from "../types";
import { ClawModelChoice, ModelGone, useIsCloudModel } from "../pickers";
import { FailedRun, MinutesSelect } from "./job-item";
import { jobName, jobTitle } from "./job-name";
import { failureReason, useWhen } from "./run-labels";

const PREVIEW_DELAY_MS = 300;
const DELIVER = ["on_finding", "always", "never"] as const;
const TIME_LIMITS = [0, 5, 10, 15, 30, 60, 120];

const plainInterval = (schedule: ClawSchedule) => schedule.kind === "interval";

function sameClawSchedule(a: ClawSchedule, b: ClawSchedule): boolean {
  return plainInterval(a) || plainInterval(b)
    ? JSON.stringify(a) === JSON.stringify(b)
    : sameSchedule(a as TaskSchedule, b as TaskSchedule);
}

function useSchedulePreview(text: string): ClawSchedulePreview | null {
  const [read, setRead] = useState<{
    text: string;
    preview: ClawSchedulePreview;
  } | null>(null);
  useEffect(() => {
    if (!text) return;
    let live = true;
    const timer = window.setTimeout(() => {
      previewClawSchedule(text).then(
        (preview) => live && setRead({ text, preview }),
        () => undefined,
      );
    }, PREVIEW_DELAY_MS);
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [text]);
  return read && read.text === text ? read.preview : null;
}

export function ClawJobDialog({
  job,
  taken = [],
  onClose,
  onSaved,
  onRetry,
}: {
  job: ClawJob | null;
  taken?: readonly string[];
  onClose: () => void;
  onSaved: () => void;
  onRetry?: () => void;
}): ReactElement {
  const t = useT();
  const when = useWhen();
  const ids = useId();
  const fades = useScrollFades();
  const [name, setName] = useState("");
  const [goal, setGoal] = useState("");
  const [savedGoal, setSavedGoal] = useState<string | null>(job ? null : "");
  const zone =
    useClawStore((state) => state.status?.timezone) || browserTimeZone();
  const [now] = useState(() => new Date());
  const [minutes, setMinutes] = useState(
    job?.spec.kind === "interval" ? job.spec.minutes : null,
  );
  const [form, setForm] = useState(() =>
    job &&
    job.spec.kind !== "interval" &&
    (job.spec.kind !== "once" || job.spec.at)
      ? formFromSchedule(job.spec, now, zone)
      : defaultScheduleForm(now, zone),
  );
  const [deliver, setDeliver] = useState<ClawJob["deliver"]>(
    job?.deliver ?? "on_finding",
  );
  const [model, setModel] = useState(job?.model ?? null);
  const [effort, setEffort] = useState(job?.reasoning_effort ?? null);
  const agentModel = useClawStore((state) => state.status?.model.id ?? null);
  const cloud = useIsCloudModel(model);
  const gone = model !== null && model === job?.model && Boolean(job.model_problem);
  const [limit, setLimit] = useState(job?.timeout_minutes ?? 0);
  const [more, setMore] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const slug = job?.slug;
  useEffect(() => {
    if (!slug) return;
    let live = true;
    getClawJob(slug).then(
      (detail) => {
        if (!live) return;
        setGoal(detail.goal);
        setSavedGoal(detail.goal);
      },
      (reason: unknown) =>
        live &&
        setError(reason instanceof Error ? reason.message : String(reason)),
    );
    return () => {
      live = false;
    };
  }, [slug]);
  const schedule: ClawSchedule =
    minutes === null ? scheduleFromForm(form) : { kind: "interval", minutes };
  const scheduleChanged = !job || !sameClawSchedule(schedule, job.spec);
  const complete =
    minutes === null
      ? scheduleFormComplete(form)
      : Number.isInteger(minutes) && minutes >= 5 && minutes <= 1440;
  const typed = JSON.stringify(schedule);
  const preview = useSchedulePreview(scheduleChanged && complete ? typed : "");
  const loading = savedGoal === null;
  const valid =
    !loading &&
    goal.trim() !== "" &&
    complete &&
    !(scheduleChanged && preview?.error);
  const save = async () => {
    if (!valid || busy) return;
    setBusy(true);
    setError(null);
    try {
      if (job) {
        await patchClawJob(job.slug, {
          ...(scheduleChanged ? { schedule: typed } : {}),
          ...(goal.trim() === savedGoal ? {} : { goal: goal.trim() }),
          ...(deliver === job.deliver ? {} : { deliver }),
          ...(limit === job.timeout_minutes ? {} : { timeout_minutes: limit }),
          ...(model === job.model ? {} : { model }),
          ...(effort === job.reasoning_effort ? {} : { reasoning_effort: effort }),
        });
      } else {
        await createClawJob({
          // A name with no Latin letters or digits leaves the backend nothing to file it under.
          name: /[a-z0-9]/i.test(name) ? name.trim() : jobName(goal, taken),
          schedule: typed,
          goal: goal.trim(),
          deliver,
          model,
          reasoning_effort: effort,
        });
      }
      onSaved();
      onClose();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      setBusy(false);
    }
  };
  return (
    <Dialog open={true} onOpenChange={(open) => !open && !busy && onClose()}>
      <DialogContent
        className="dialog-soft-surface flex max-h-[85vh] flex-col gap-4 sm:max-w-xl"
        onKeyDown={(event) => {
          if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
            event.preventDefault();
            void save();
          }
        }}
        data-claw-job-dialog=""
      >
        <DialogHeader>
          <DialogTitle>
            {job
              ? t("claw.jobs.editTitle", { name: jobTitle(job.slug) })
              : t("claw.jobs.newJob")}
          </DialogTitle>
          <DialogDescription className="sr-only">
            {t("claw.jobs.goalPlaceholder")}
          </DialogDescription>
        </DialogHeader>
        {loading ? (
          error ? null : (
            <Spinner className="mx-auto my-10 size-5" />
          )
        ) : (
          <div
            ref={fades.attach}
            onScroll={fades.onScroll}
            className={cn(
              fades.className,
              "panel-scroll-fade hover-scrollbar -mx-6 min-h-0 overflow-y-auto overscroll-contain px-6 py-1",
            )}
          >
            <div className="flex flex-col gap-3">
              {onRetry &&
              !job?.running &&
              job?.last_run?.status === "failed" ? (
                <FailedRun
                  reason={failureReason(job.last_run, t)}
                  onRetry={() => {
                    onRetry();
                    onClose();
                  }}
                />
              ) : null}
              <div className={CARD}>
                <Textarea
                  value={goal}
                  autoFocus={true}
                  disabled={busy}
                  aria-label={t("scheduledTasks.form.instructions")}
                  placeholder={t("claw.jobs.goalPlaceholder")}
                  onChange={(event) => setGoal(event.target.value)}
                  className="max-h-64 min-h-24 resize-none rounded-none border-none bg-transparent px-5 py-3.5 text-ui-15 shadow-none focus-visible:ring-0 md:text-ui-15 dark:bg-transparent dark:focus-visible:bg-transparent"
                />
              </div>
              <ScheduleFields
                form={form}
                onChange={setForm}
                timeZone={zone}
                now={now}
                disabled={busy}
                minutes={minutes}
                onMinutes={setMinutes}
              />
              <div className={CARD} data-claw-job-model="">
                <Row
                  id={`${ids}-model`}
                  label={t("scheduledTasks.form.model")}
                  description={
                    gone ? (
                      <ModelGone model={model} />
                    ) : model && !cloud ? (
                      <span className="text-ui-13 text-muted-foreground">{t("claw.jobs.modelHint")}</span>
                    ) : undefined
                  }
                >
                  <ClawModelChoice value={model} onChange={setModel} disabled={busy} />
                </Row>
                <EffortRow
                  id={`${ids}-effort`}
                  model={model ?? agentModel}
                  value={effort}
                  onChange={setEffort}
                  disabled={busy}
                  defaultLabel={t("claw.jobs.sameModel")}
                  note={effort === null ? null : t("claw.jobs.effortHint")}
                />
              </div>
              <div className={CARD}>
                <Row id={`${ids}-deliver`} label={t("claw.jobs.delivers")}>
                  <Select
                    value={deliver}
                    onValueChange={(value) =>
                      setDeliver(value as ClawJob["deliver"])
                    }
                    disabled={busy}
                  >
                    <SelectTrigger
                      id={`${ids}-deliver`}
                      className={cn(BARE_SELECT, "[&_[data-note]]:hidden")}
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent
                      align="end"
                      className="pill-menu w-72"
                    >
                      {DELIVER.map((value) => (
                        <SelectItem
                          key={value}
                          value={value}
                          textValue={t(`claw.jobs.deliver.${value}`)}
                          data-choice={value}
                        >
                          <span className="flex flex-col gap-0.5 whitespace-normal">
                            {t(`claw.jobs.deliver.${value}`)}
                            <span
                              className="text-ui-12 leading-snug text-muted-foreground!"
                              data-note=""
                            >
                              {t(`claw.jobs.deliverHint.${value}`)}
                            </span>
                          </span>
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </Row>
              </div>
              <button
                type="button"
                aria-expanded={more}
                onClick={() => setMore((shown) => !shown)}
                className="flex w-fit cursor-pointer items-center gap-1 rounded-md px-1 text-ui-14 text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                data-claw-job-more=""
              >
                {t("scheduledTasks.form.advanced")}
                <HugeiconsIcon
                  icon={ChevronRightStandardIcon}
                  strokeWidth={2}
                  className={cn(
                    "size-4 transition-transform motion-reduce:transition-none",
                    more ? "rotate-90" : "rtl:rotate-180",
                  )}
                />
              </button>
              {more ? (
                <div className={CARD}>
                  {job ? null : (
                    <Row id={`${ids}-name`} label={t("claw.jobs.name")}>
                      <Input
                        id={`${ids}-name`}
                        value={name}
                        maxLength={48}
                        autoComplete="off"
                        placeholder={jobName(goal, taken)}
                        disabled={busy}
                        onChange={(event) => setName(event.target.value)}
                        className="w-56 max-w-full"
                      />
                    </Row>
                  )}
                  {minutes === null ? (
                    <PeriodRows
                      form={form}
                      onChange={setForm}
                      timeZone={zone}
                      now={now}
                      disabled={busy}
                    />
                  ) : null}
                  {job ? (
                    <Row label={t("claw.jobs.timeLimit")}>
                      <MinutesSelect
                        value={limit}
                        choices={TIME_LIMITS}
                        label={t("claw.jobs.timeLimit")}
                        format={(count) =>
                          count === 0
                            ? t("settings.general.downloads.speedLimitNoLimit")
                            : t("claw.jobs.minutes", { count })
                        }
                        onChange={setLimit}
                        className={BARE_SELECT}
                      />
                    </Row>
                  ) : null}
                </div>
              ) : null}
            </div>
          </div>
        )}
        {error ? (
          <p role="alert" className="px-1 text-ui-13 text-destructive">
            {error}
          </p>
        ) : null}
        <DialogFooter className="items-center">
          <output
            className={cn(
              "min-w-0 flex-1 px-1 text-ui-13 first-letter:uppercase",
              preview?.error ? "text-destructive" : "text-muted-foreground",
            )}
            data-claw-schedule-note=""
          >
            {preview?.error ??
              (preview
                ? t("claw.jobs.firstRun", { when: when(preview.next_run_at) })
                : null)}
          </output>
          <Button
            type="button"
            variant="muted"
            disabled={busy}
            onClick={onClose}
          >
            {t("common.cancel")}
          </Button>
          <Button
            type="button"
            disabled={!valid || busy}
            onClick={() => void save()}
          >
            {busy
              ? t("common.saving")
              : job
                ? t("common.save")
                : t("scheduledTasks.form.create")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
