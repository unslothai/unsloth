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
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { useT } from "@/i18n";
import { type ReactElement, useEffect, useId, useState } from "react";
import {
  createClawJob,
  getClawJob,
  patchClawJob,
  previewClawSchedule,
} from "../api";
import type { ClawJob, ClawSchedulePreview } from "../types";
import { DeliverSelect } from "./deliver-select";
import { useWhen } from "./run-labels";

// Typed as they are read: the schedule parser takes English, whatever Studio's language.
const EXAMPLES = [
  "every 2h",
  "daily 09:00",
  "weekdays 08:30",
  "mon,thu 18:00",
  "tomorrow 09:00",
];
const PREVIEW_DELAY_MS = 300;
const LABEL = "text-sm font-medium text-foreground";

/** What a typed schedule means, or why it can't be used; null while empty or being read. */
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
  onClose,
  onSaved,
}: {
  job: ClawJob | null;
  onClose: () => void;
  onSaved: () => void;
}): ReactElement {
  const t = useT();
  const when = useWhen();
  const ids = useId();
  const [name, setName] = useState("");
  const [goal, setGoal] = useState("");
  const [savedGoal, setSavedGoal] = useState<string | null>(job ? null : "");
  const [schedule, setSchedule] = useState(job?.schedule ?? "");
  const [deliver, setDeliver] = useState<ClawJob["deliver"]>(
    job?.deliver ?? "on_finding",
  );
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
  const typed = schedule.trim();
  // A one-time job that already ran keeps its past schedule while the rest is edited.
  const scheduleChanged = !job || typed !== job.schedule;
  const preview = useSchedulePreview(scheduleChanged ? typed : "");
  const loading = savedGoal === null;
  const valid =
    !loading &&
    goal.trim() !== "" &&
    typed !== "" &&
    (job !== null || name.trim() !== "") &&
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
        });
      } else {
        await createClawJob({
          name: name.trim(),
          schedule: typed,
          goal: goal.trim(),
          deliver,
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
        className="corner-squircle dialog-soft-surface flex flex-col gap-5 sm:max-w-xl"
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
              ? t("claw.jobs.editTitle", { name: job.slug })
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
          <>
            {job ? null : (
              <div className="flex flex-col gap-2">
                <label htmlFor={`${ids}-name`} className={LABEL}>
                  {t("claw.jobs.name")}
                </label>
                <Input
                  id={`${ids}-name`}
                  value={name}
                  maxLength={48}
                  autoFocus={true}
                  autoComplete="off"
                  placeholder="morning-news"
                  disabled={busy}
                  onChange={(event) => setName(event.target.value)}
                />
              </div>
            )}
            <div className="flex flex-col gap-2">
              <label htmlFor={`${ids}-goal`} className={LABEL}>
                {t("scheduledTasks.form.instructions")}
              </label>
              <Textarea
                id={`${ids}-goal`}
                value={goal}
                disabled={busy}
                placeholder={t("claw.jobs.goalPlaceholder")}
                onChange={(event) => setGoal(event.target.value)}
                className="max-h-64 min-h-28 rounded-2xl px-4 py-3 text-sm"
              />
            </div>
            <div className="flex flex-col gap-2">
              <label htmlFor={`${ids}-schedule`} className={LABEL}>
                {t("claw.jobs.schedule")}
              </label>
              <Input
                id={`${ids}-schedule`}
                value={schedule}
                maxLength={200}
                autoComplete="off"
                spellCheck={false}
                placeholder={EXAMPLES[1]}
                disabled={busy}
                aria-invalid={Boolean(preview?.error)}
                aria-describedby={`${ids}-schedule-note`}
                onChange={(event) => setSchedule(event.target.value)}
              />
              <output
                id={`${ids}-schedule-note`}
                className={
                  preview?.error
                    ? "min-h-5 px-1 text-ui-13 text-destructive"
                    : "min-h-5 px-1 text-ui-13 text-muted-foreground"
                }
                data-claw-schedule-note=""
              >
                {preview?.error
                  ? preview.error
                  : preview?.schedule
                    ? `${preview.schedule} · ${t("claw.jobs.firstRun", { when: when(preview.next_run_at) })}`
                    : null}
              </output>
              <div className="flex flex-wrap gap-1.5">
                {EXAMPLES.map((example) => (
                  <button
                    key={example}
                    type="button"
                    disabled={busy}
                    aria-pressed={typed === example}
                    onClick={() => setSchedule(example)}
                    className="cursor-pointer rounded-full bg-muted px-3 py-1 text-ui-12 text-muted-foreground transition-colors hover:text-foreground aria-pressed:text-foreground disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {example}
                  </button>
                ))}
              </div>
            </div>
            <div className="flex items-center justify-between gap-4">
              <span className="flex min-w-0 flex-col gap-0.5">
                <span className={LABEL}>{t("claw.jobs.delivers")}</span>
                <span className="text-ui-13 text-muted-foreground">
                  {t(`claw.jobs.deliverHint.${deliver}`)}
                </span>
              </span>
              <DeliverSelect value={deliver} onChange={setDeliver} />
            </div>
          </>
        )}
        {error ? (
          <p role="alert" className="px-1 text-ui-13 text-destructive">
            {error}
          </p>
        ) : null}
        <DialogFooter>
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
