// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  ArrowDown01Icon,
  ArrowRight01Icon,
  Clock01Icon,
  MoreHorizontalIcon,
  PauseIcon,
  TrashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useAui } from "@assistant-ui/react";
import { type ReactElement, useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { type TranslationKey, useT } from "@/i18n";
import { browserTimeZone } from "@/lib/time-format";
import { PlayIcon } from "@/lib/play-icon";
import { cn } from "@/lib/utils";
import {
  clawJobAction,
  deleteClawJob,
  getClawJobRuns,
  getClawJobs,
  patchClawJob,
  patchClawSettings,
} from "../api";
import { elapsedLabel } from "../chat/claw-state";
import { useClawView } from "../chat/use-claw-view";
import { NumberInput } from "../settings/fields";
import { onClawEffect, useClawStore } from "../store";
import { clawTime } from "../time-zone";
import type { ClawJob, ClawJobs, ClawRun } from "../types";
import { useNow } from "../use-now";

// Studio's Scheduled page row button and columns.
const ROW_BUTTON =
  "flex size-9 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition hover:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50 data-[state=open]:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:data-[state=open]:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]";
const ROW =
  "rounded-xl px-5 py-4 transition-colors duration-150 hover:bg-muted/70 dark:hover:bg-[rgb(255_255_255_/_calc(0.055*var(--contrast-wash-gain,1)))]";
const TIME_LIMITS = [5, 10, 15, 30, 60, 120];
// The columns switch on the pane's own width (a container query), not the window's: with
// Studio's sidebar open, a 1024 px window leaves too little room for them.
const SCHEDULE_COLUMN = "hidden w-36 shrink-0 truncate @3xl/jobs:block";
const NEXT_COLUMN = "hidden w-32 shrink-0 truncate @3xl/jobs:block";
const DELIVER_COLUMN = "hidden w-48 shrink-0 @3xl/jobs:block";
const ACTIONS_COLUMN = "flex min-w-[calc(4.75rem*var(--ui-space-scale,1))] shrink-0 items-center justify-end gap-1";

function useWhen(): (ms: number | null) => string {
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  return useCallback((ms: number | null) => clawTime(ms, zone), [zone]);
}

function outcomeLabel(run: ClawRun, t: ReturnType<typeof useT>): string {
  if (run.status === "running") return t("claw.jobs.outcome.running");
  if (run.status === "queued") return t("claw.jobs.outcome.queued");
  if (run.status === "failed") {
    return t("claw.jobs.outcome.failed", { reason: run.error || run.error_code || "error" });
  }
  const outcome = (run.outcome ?? "").replace(/-repeat$/, "");
  if ((run.outcome ?? "").endsWith("-repeat")) return t("claw.jobs.outcome.repeat");
  if (outcome === "finding" || outcome === "nothing" || outcome === "unreported") {
    return t(`claw.jobs.outcome.${outcome}` as TranslationKey);
  }
  return outcome;
}

/** Jobs the claw keeps: each one's schedule, what it delivers, its runs (each a thread to open). */
export function ClawJobsPane(): ReactElement {
  const t = useT();
  const zone = useClawStore((state) => state.status?.timezone);
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const { setPane } = useClawView();
  const aui = useAui();
  const [data, setData] = useState<ClawJobs | null>(null);
  const [failed, setFailed] = useState(false);
  const load = useCallback(() => {
    getClawJobs().then(
      (next) => {
        setData(next);
        setFailed(false);
      },
      () => setFailed(true),
    );
  }, []);
  useEffect(() => {
    load();
    const timer = window.setInterval(load, 15_000);
    const off = onClawEffect((effect) => {
      // A turn may have changed the heartbeat checklist with the heartbeat tool.
      if (effect.kind === "jobsChanged" || effect.kind === "settingsChanged" || effect.kind === "turnFinished") load();
    });
    return () => {
      window.clearInterval(timer);
      off();
    };
  }, [load]);
  if (!data) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-sm text-muted-foreground">
        {failed ? t("claw.jobs.loadFailed") : <Spinner className="size-5" />}
      </div>
    );
  }
  const example = t("claw.jobs.emptyExample");
  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col px-6 pb-10 font-heading @container/jobs max-sm:px-4 sm:px-10" data-claw-pane="jobs">
      <p className="text-ui-15 text-muted-foreground">{t("claw.jobs.intro", { name })}</p>
      <HeartbeatCard data={data} reload={load} name={name} />
      {data.jobs.length === 0 ? (
        <div className="mt-12 flex flex-col items-center gap-2 text-center" data-claw-jobs-empty="">
          <span className="mb-2 flex size-12 items-center justify-center rounded-2xl bg-muted text-foreground/70">
            <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-6" />
          </span>
          <p className="max-w-sm text-sm text-muted-foreground">{t("claw.jobs.empty", { name })}</p>
          <Button
            variant="outline"
            className="mt-3 h-auto min-h-9 max-w-md whitespace-normal border-none bg-background py-2 shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] dark:bg-card dark:shadow-none"
            onClick={() => {
              setPane("chat");
              aui.composer().setText(example);
              window.setTimeout(
                () => document.querySelector<HTMLTextAreaElement>(".aui-composer-input")?.focus(),
                50,
              );
            }}
          >
            “{example}”
          </Button>
        </div>
      ) : (
        <div className="mt-8 flex flex-col">
          {zone && zone !== browserTimeZone() ? (
            <p className="px-5 pb-3 text-ui-13 text-muted-foreground">
              {t("claw.jobs.timesIn", { zone, name })}{" "}
              <button
                type="button"
                onClick={() => setPane("settings")}
                className="cursor-pointer font-medium text-foreground underline-offset-2 hover:underline"
              >
                {t("claw.jobs.changeZone")}
              </button>
            </p>
          ) : null}
          <div className="flex items-center gap-4 px-5 pb-2 text-ui-14 font-medium text-muted-foreground">
            <span className="min-w-0 flex-1">{t("claw.jobs.name")}</span>
            <span className={SCHEDULE_COLUMN}>{t("claw.jobs.schedule")}</span>
            <span className={NEXT_COLUMN}>{t("claw.jobs.next")}</span>
            <span title={t("claw.jobs.deliversHint")} className={cn(DELIVER_COLUMN, "cursor-help")}>
              {t("claw.jobs.delivers")}
            </span>
            <span className={ACTIONS_COLUMN} />
          </div>
          {data.jobs.map((job) => (
            <JobRow key={job.slug} job={job} reload={load} />
          ))}
        </div>
      )}
    </div>
  );
}

/** The heartbeat: what it is, whether it runs, how often, and its checklist. */
/** A job action that reloads the list after it or says why it failed, and a run's conversation
 * opened under its job's name. */
function useJobActions(reload: () => void) {
  const t = useT();
  const { openConversation } = useClawView();
  return {
    act: (action: () => Promise<unknown>) => {
      void action().then(reload, (error: unknown) =>
        toast.error(t("claw.jobs.actionFailed"), {
          description: error instanceof Error ? error.message : String(error),
        }),
      );
    },
    openRun: (threadId: string, name: string) => {
      useClawStore.setState((state) => ({ runThreads: { ...state.runThreads, [threadId]: name } }));
      openConversation(threadId);
    },
  };
}

function HeartbeatCard({
  data,
  reload,
  name,
}: {
  data: ClawJobs;
  reload: () => void;
  name: string;
}): ReactElement {
  const t = useT();
  const when = useWhen();
  const { openConversation } = useClawView();
  const { act, openRun } = useJobActions(reload);
  const beat = data.heartbeat;
  const patch = (heartbeat: { enabled?: boolean; every_minutes?: number }) =>
    act(() => patchClawSettings({ heartbeat }));
  const minutes = beat.every_minutes;
  const summary = !beat.enabled
    ? t("claw.jobs.heartbeatOff", { name })
    : beat.tasks.length === 0
      ? t("claw.jobs.heartbeatNoTasks", { minutes, name })
      : beat.tasks.length === 1
        ? t("claw.jobs.heartbeatSummaryOne", { minutes, next: when(beat.next_run_at) || "-" })
        : t("claw.jobs.heartbeatSummary", {
            minutes,
            next: when(beat.next_run_at) || "-",
            count: beat.tasks.length,
          });
  return (
    <div className="mt-8 flex flex-col gap-3 border-b border-border/60 px-5 pb-6" data-claw-heartbeat="">
      <div className="flex items-start gap-4">
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <span className="text-ui-15 font-semibold text-foreground">{t("claw.jobs.heartbeat")}</span>
          <span className="text-ui-13 text-muted-foreground">
            {beat.running ? (
              <span className="flex items-center gap-1.5">
                <Spinner className="size-3" />
                {t("claw.jobs.outcome.running")}
              </span>
            ) : (
              summary
            )}
          </span>
        </div>
        <Switch
          checked={beat.enabled}
          onCheckedChange={(enabled) => patch({ enabled })}
          aria-label={t("claw.jobs.heartbeat")}
          className="mt-1"
        />
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <label className="flex items-center gap-2 text-sm font-medium text-foreground">
          {t("claw.jobs.every")}
          <NumberInput
            compact={true}
            value={minutes}
            min={5}
            max={1440}
            label={`${t("claw.jobs.every")} (${t("claw.jobs.everyHint")})`}
            onSave={(every_minutes) => patch({ every_minutes })}
          />
          <span className="text-xs font-normal text-muted-foreground">{t("claw.jobs.everyHint")}</span>
        </label>
        <span className="flex items-center gap-2">
          {beat.running ? (
            <Button size="sm" variant="outline" onClick={() => openRun(beat.running?.thread_id as string, "heartbeat")}>
              {t("claw.jobs.openLive")}
            </Button>
          ) : (
            // As a job row's Run now: one check of the list, on or off; an empty list says so.
            <Button size="sm" variant="outline" onClick={() => act(() => clawJobAction("heartbeat", "run"))}>
              <PlayIcon strokeWidth={1.75} className="size-icon" />
              {t("claw.jobs.run")}
            </Button>
          )}
          <Button
            size="sm"
            variant="outline"
            onClick={() => {
              useClawStore.setState({ memoryFile: "HEARTBEAT.md" });
              openConversation(null, "memory");
            }}
          >
            {t("claw.jobs.editHeartbeat")}
          </Button>
        </span>
      </div>
    </div>
  );
}

function DeliverSelect({ job, act }: { job: ClawJob; act: (action: () => Promise<unknown>) => void }): ReactElement {
  const t = useT();
  return (
    <Select
      value={job.deliver}
      onValueChange={(deliver) => act(() => patchClawJob(job.slug, { deliver: deliver as ClawJob["deliver"] }))}
    >
      <SelectTrigger
        size="sm"
        className="w-full"
        aria-label={t("claw.jobs.delivers")}
        title={t("claw.jobs.deliversHint")}
      >
        {/* The trigger names the choice; the menu also says what each one does. */}
        <SelectValue>{t(`claw.jobs.deliver.${job.deliver}`)}</SelectValue>
      </SelectTrigger>
      <SelectContent className="max-w-80">
        {(["on_finding", "always", "never"] as const).map((value) => (
          <SelectItem key={value} value={value} textValue={t(`claw.jobs.deliver.${value}`)}>
            <span className="flex flex-col">
              <span>{t(`claw.jobs.deliver.${value}`)}</span>
              <span className="text-ui-12 text-muted-foreground">{t(`claw.jobs.deliverHint.${value}`)}</span>
            </span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

function JobRow({ job, reload }: { job: ClawJob; reload: () => void }): ReactElement {
  const t = useT();
  const when = useWhen();
  const { act, openRun } = useJobActions(reload);
  const [expanded, setExpanded] = useState(false);
  const [runs, setRuns] = useState<ClawRun[] | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const now = useNow(job.running ? 1000 : null);
  useEffect(() => {
    if (!expanded) return;
    getClawJobRuns(job.slug).then(
      (result) => {
        setRuns(result.runs);
        // The Chat tab names a run's thread after its job.
        const named = Object.fromEntries(
          result.runs.filter((run) => run.thread_id).map((run) => [run.thread_id as string, job.slug]),
        );
        useClawStore.setState((state) => ({ runThreads: { ...state.runThreads, ...named } }));
      },
      () => setRuns([]),
    );
  }, [expanded, job.slug, job.last_run?.id, job.running]);
  const last = job.last_run;
  const next = job.running ? (
    <span className="flex items-center gap-1.5 text-foreground">
      <Spinner className="size-3" />
      {t("claw.jobs.running", { time: elapsedLabel(job.last_run?.started_at ?? now, now) })}
    </span>
  ) : !job.enabled ? (
    t("claw.jobs.paused")
  ) : (
    when(job.next_run_at) || "-"
  );
  const lastText = last
    ? `${outcomeLabel(last, t)}${last.finished_at ? `, ${when(last.finished_at)}` : ""}`
    : t("claw.jobs.notRunYet");
  const failures =
    job.failures === 1 ? t("claw.jobs.failuresOne") : t("claw.jobs.failures", { count: job.failures });
  return (
    <div data-claw-job={job.slug}>
      <div className={cn("group/task-row flex items-center gap-4", ROW)}>
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <button
            type="button"
            onClick={() => setExpanded((open) => !open)}
            className="flex min-w-0 cursor-pointer items-center gap-2 rounded-md text-left focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            aria-expanded={expanded}
          >
            <span className={cn("truncate text-ui-15 font-semibold text-foreground", !job.enabled && "text-muted-foreground")}>
              {job.slug}
            </span>
            <HugeiconsIcon
              icon={expanded ? ArrowDown01Icon : ArrowRight01Icon}
              strokeWidth={1.75}
              className="size-4 shrink-0 text-muted-foreground"
            />
            {job.failures > 0 ? (
              <span className="shrink-0 rounded-full bg-destructive/10 px-2 py-0.5 text-ui-11 font-medium text-destructive">
                {failures}
              </span>
            ) : null}
          </button>
          <p className="truncate text-ui-13 text-muted-foreground @3xl/jobs:hidden" title={job.schedule}>
            {job.schedule}
          </p>
          <p
            className={cn("truncate text-ui-13 text-muted-foreground", last?.status === "failed" && "text-destructive")}
            title={last?.message ?? last?.error ?? undefined}
          >
            {t("claw.jobs.lastRun")}: {lastText}
          </p>
        </div>
        <span className={cn(SCHEDULE_COLUMN, "text-ui-15 text-foreground/85")} title={job.schedule}>
          {job.schedule}
        </span>
        <span className={cn(NEXT_COLUMN, "text-ui-15 text-muted-foreground")}>{next}</span>
        <span className={DELIVER_COLUMN}>
          <DeliverSelect job={job} act={act} />
        </span>
        <div className={ACTIONS_COLUMN}>
          {job.running ? (
            <Button size="sm" variant="ghost" onClick={() => openRun(job.running?.thread_id as string, job.slug)}>
              {t("claw.jobs.openLive")}
            </Button>
          ) : (
            <button
              type="button"
              aria-label={t("claw.jobs.run")}
              title={t("claw.jobs.run")}
              onClick={() => act(() => clawJobAction(job.slug, "run"))}
              className={cn(
                ROW_BUTTON,
                "opacity-0 group-hover/task-row:opacity-100 group-focus-within/task-row:opacity-100 [@media(pointer:coarse)]:opacity-100",
              )}
            >
              <PlayIcon strokeWidth={1.75} className="size-4.5" />
            </button>
          )}
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <button type="button" className={ROW_BUTTON} aria-label={t("claw.jobs.more")} title={t("claw.jobs.more")}>
                <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={1.75} className="size-5" />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent
              align="end"
              className="app-user-menu menu-soft-surface menu-flat-destructive ring-0 w-52 font-heading rounded-[14px] border-0"
            >
              {/* As on Studio's Scheduled page: Pause and Resume live in the row's menu. */}
              <DropdownMenuItem onSelect={() => act(() => clawJobAction(job.slug, job.enabled ? "pause" : "resume"))}>
                {job.enabled ? (
                  <HugeiconsIcon icon={PauseIcon} strokeWidth={1.75} className="size-icon" />
                ) : (
                  <PlayIcon strokeWidth={1.75} className="size-icon" />
                )}
                {job.enabled ? t("claw.jobs.pause") : t("claw.jobs.resume")}
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuLabel className="text-muted-foreground">{t("claw.jobs.timeLimit")}</DropdownMenuLabel>
              <DropdownMenuRadioGroup
                value={String(job.timeout_minutes)}
                onValueChange={(value) => act(() => patchClawJob(job.slug, { timeout_minutes: Number(value) }))}
              >
                {[...new Set([...TIME_LIMITS, job.timeout_minutes])].sort((a, b) => a - b).map((minutes) => (
                  <DropdownMenuRadioItem key={minutes} value={String(minutes)}>
                    {t("claw.jobs.minutes", { count: minutes })}
                  </DropdownMenuRadioItem>
                ))}
              </DropdownMenuRadioGroup>
              <DropdownMenuSeparator />
              <DropdownMenuItem variant="destructive" onSelect={() => setConfirmDelete(true)}>
                <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
                {t("claw.jobs.delete")}
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>
      {expanded ? (
        <div className="mb-2 flex flex-col px-5 text-ui-13" data-claw-runs="">
          {/* On narrow widths the row's columns are hidden: they are listed here instead. */}
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-4 gap-y-2 border-b border-border/60 pb-3 @3xl/jobs:hidden" data-claw-job-details="">
            <dt className="text-muted-foreground">{t("claw.jobs.next")}</dt>
            <dd>{next}</dd>
            <dt className="text-muted-foreground">{t("claw.jobs.delivers")}</dt>
            <dd>
              <DeliverSelect job={job} act={act} />
            </dd>
          </dl>
          {runs === null ? (
            <Spinner className="my-3 size-4" />
          ) : runs.length === 0 ? (
            <span className="py-2 text-muted-foreground">{t("claw.jobs.noRuns")}</span>
          ) : (
            runs.map((run) => (
              <div key={run.id} className="flex min-w-0 items-center gap-4 py-2">
                <span className="w-12 shrink-0 tabular-nums text-muted-foreground @3xl/jobs:w-24">
                  {when(run.started_at ?? run.finished_at)}
                </span>
                <span
                  className={cn(
                    "min-w-0 flex-1 text-foreground @3xl/jobs:flex-none @3xl/jobs:shrink-0",
                    run.status === "failed" && "text-destructive",
                  )}
                  title={run.error_code ?? undefined}
                >
                  {outcomeLabel(run, t)}
                </span>
                {/* The run's own message, where there is room; Open run shows all of it. */}
                <span className="hidden min-w-0 flex-1 truncate text-muted-foreground @3xl/jobs:block">
                  {run.status === "failed" ? "" : (run.message ?? "")}
                </span>
                {run.thread_id ? (
                  <button
                    type="button"
                    onClick={() => openRun(run.thread_id as string, job.slug)}
                    className="shrink-0 cursor-pointer font-medium text-foreground underline-offset-2 hover:underline"
                  >
                    {run.status === "running" ? t("claw.jobs.openLive") : t("claw.jobs.open")}
                  </button>
                ) : null}
              </div>
            ))
          )}
        </div>
      ) : null}
      <ConfirmDestructiveDialog
        open={confirmDelete}
        onOpenChange={setConfirmDelete}
        title={t("claw.jobs.deleteConfirm", { name: job.slug })}
        description={t("claw.jobs.deleteBody")}
        confirmLabel={t("claw.jobs.delete")}
        onConfirm={() => act(() => deleteClawJob(job.slug))}
      />
    </div>
  );
}
