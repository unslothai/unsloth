// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  ArrowDown01Icon,
  ArrowRight01Icon,
  Clock01Icon,
  FavouriteIcon,
  MoreHorizontalIcon,
  PauseIcon,
  PlayIcon,
  TrashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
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
import { onClawEffect, useClawStore } from "../store";
import { browserTimeZone } from "../time-zone";
import type { ClawJob, ClawJobs, ClawRun } from "../types";

const ROW_BUTTON =
  "flex size-8 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";
const TIME_LIMITS = [5, 10, 15, 30, 60, 120];

/** A job time in the claw's zone, the zone its schedules are written in. */
function when(ms: number | null, zone: string | undefined): string {
  if (!ms) return "";
  const date = new Date(ms);
  const time = { hour: "2-digit", minute: "2-digit", timeZone: zone } as const;
  const day = (value: Date) => value.toLocaleDateString("en-CA", { timeZone: zone });
  if (day(date) === day(new Date())) return date.toLocaleTimeString([], time);
  if (Math.abs(ms - Date.now()) < 6 * 86_400_000) {
    return date.toLocaleString([], { weekday: "short", ...time });
  }
  return date.toLocaleString([], { month: "short", day: "numeric", ...time });
}

function useWhen(): (ms: number | null) => string {
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  return useCallback((ms: number | null) => when(ms, zone), [zone]);
}

function outcomeLabel(run: ClawRun, t: ReturnType<typeof useT>): string {
  if (run.status === "running") return t("claw.jobs.outcome.running");
  if (run.status === "queued") return t("claw.jobs.outcome.queued");
  if (run.status === "failed") return t("claw.jobs.outcome.failed", { code: run.error_code ?? "error" });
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
      if (effect.kind === "jobsChanged" || effect.kind === "settingsChanged") load();
    });
    return () => {
      window.clearInterval(timer);
      off();
    };
  }, [load]);
  if (!data) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-ui-14 text-muted-foreground">
        {failed ? t("claw.jobs.loadFailed") : <Spinner className="size-5" />}
      </div>
    );
  }
  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col gap-6 px-5 pb-16 font-heading sm:px-8" data-claw-pane="jobs">
      <HeartbeatCard data={data} reload={load} />
      {data.jobs.length === 0 ? (
        <div className="flex flex-col items-center gap-3 rounded-[20px] border border-dashed border-border px-6 py-12 text-center">
          <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.5} className="size-7 text-muted-foreground" />
          <p className="text-ui-15 text-muted-foreground">{t("claw.jobs.empty")}</p>
          <p className="max-w-md text-ui-15 italic">“{t("claw.jobs.emptyExample")}”</p>
        </div>
      ) : (
        <div className="flex flex-col">
          {zone && zone !== browserTimeZone() ? (
            <p className="px-4 pb-2 text-ui-12 text-muted-foreground">{t("claw.jobs.timesIn", { zone })}</p>
          ) : null}
          <div className="hidden grid-cols-[minmax(0,1.4fr)_minmax(0,1.1fr)_7rem_8.5rem_minmax(0,1.2fr)_7.5rem] gap-3 px-4 pb-2 text-ui-12 font-medium text-muted-foreground md:grid">
            <span>{t("claw.jobs.name")}</span>
            <span>{t("claw.jobs.schedule")}</span>
            <span>{t("claw.jobs.next")}</span>
            <span>{t("claw.jobs.delivers")}</span>
            <span>{t("claw.jobs.lastRun")}</span>
            <span />
          </div>
          {data.jobs.map((job) => (
            <JobRow key={job.slug} job={job} reload={load} />
          ))}
        </div>
      )}
    </div>
  );
}

function HeartbeatCard({ data, reload }: { data: ClawJobs; reload: () => void }): ReactElement {
  const t = useT();
  const when = useWhen();
  const { openConversation } = useClawView();
  const beat = data.heartbeat;
  const toggle = (enabled: boolean) => {
    void patchClawSettings({ heartbeat: { enabled } }).then(reload, (error: unknown) =>
      toast.error(t("claw.jobs.actionFailed"), { description: String(error) }),
    );
  };
  const summary = !beat.enabled
    ? t("claw.jobs.heartbeatOff")
    : beat.tasks.length === 0
      ? t("claw.jobs.heartbeatNoTasks", { minutes: beat.every_minutes })
      : t("claw.jobs.heartbeatSummary", {
          minutes: beat.every_minutes,
          next: when(beat.next_run_at) || "-",
          count: beat.tasks.length,
        });
  return (
    <div className="flex flex-wrap items-center gap-3 rounded-[20px] border border-border px-5 py-4 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]" data-claw-heartbeat="">
      <HugeiconsIcon icon={FavouriteIcon} strokeWidth={1.75} className="size-5 text-rose-500" />
      <div className="flex min-w-0 flex-1 flex-col">
        <span className="text-ui-15 font-semibold">{t("claw.jobs.heartbeat")}</span>
        <span className="line-clamp-2 text-ui-13 text-muted-foreground">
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
      <Button
        size="sm"
        variant="ghost"
        onClick={() => {
          useClawStore.setState({ memoryFile: "HEARTBEAT.md" });
          openConversation(null, "memory");
        }}
      >
        {t("claw.jobs.editHeartbeat")}
      </Button>
      <Switch checked={beat.enabled} onCheckedChange={toggle} aria-label={t("claw.jobs.heartbeat")} />
    </div>
  );
}

function JobRow({ job, reload }: { job: ClawJob; reload: () => void }): ReactElement {
  const t = useT();
  const when = useWhen();
  const { openConversation } = useClawView();
  const [expanded, setExpanded] = useState(false);
  const [runs, setRuns] = useState<ClawRun[] | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!job.running) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [job.running]);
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
  const act = (action: () => Promise<unknown>) => {
    void action().then(reload, (error: unknown) =>
      toast.error(t("claw.jobs.actionFailed"), {
        description: error instanceof Error ? error.message : String(error),
      }),
    );
  };
  const openRun = (threadId: string) => {
    useClawStore.setState((state) => ({ runThreads: { ...state.runThreads, [threadId]: job.slug } }));
    openConversation(threadId);
  };
  const last = job.last_run;
  const next = job.running
    ? null
    : !job.enabled
      ? t("claw.jobs.paused")
      : when(job.next_run_at) || "-";
  return (
    <div className="border-t border-border/60 first:border-t-0" data-claw-job={job.slug}>
      <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 rounded-xl px-4 py-3 transition-colors hover:bg-muted/50 md:grid-cols-[minmax(0,1.4fr)_minmax(0,1.1fr)_7rem_8.5rem_minmax(0,1.2fr)_7.5rem]">
        <button
          type="button"
          onClick={() => setExpanded((open) => !open)}
          className="flex min-w-0 items-center gap-1.5 text-left"
          aria-expanded={expanded}
        >
          <HugeiconsIcon
            icon={expanded ? ArrowDown01Icon : ArrowRight01Icon}
            strokeWidth={2}
            className="size-3.5 shrink-0 text-muted-foreground"
          />
          <span className={cn("truncate text-ui-15 font-semibold", !job.enabled && "text-muted-foreground")}>
            {job.slug}
          </span>
          {job.failures > 0 ? (
            <span className="shrink-0 rounded-full bg-destructive/10 px-2 py-0.5 text-ui-11 font-medium text-destructive">
              {t("claw.jobs.failures", { count: job.failures })}
            </span>
          ) : null}
        </button>
        <span className="col-start-1 row-start-2 truncate pl-5 text-ui-13 text-muted-foreground md:col-start-auto md:row-start-auto md:pl-0 md:text-ui-14 md:text-foreground/85">
          {job.schedule}
        </span>
        <span className="hidden text-ui-14 text-muted-foreground md:block">
          {job.running ? (
            <span className="flex items-center gap-1.5 text-foreground">
              <Spinner className="size-3" />
              {t("claw.jobs.running", { time: elapsedLabel(job.last_run?.started_at ?? now, now) })}
            </span>
          ) : (
            next
          )}
        </span>
        <span className="hidden md:block">
          <Select
            value={job.deliver}
            onValueChange={(deliver) =>
              act(() => patchClawJob(job.slug, { deliver: deliver as ClawJob["deliver"] }))
            }
          >
            <SelectTrigger size="sm" className="h-8 w-full border-none bg-transparent px-2 text-ui-14 shadow-none hover:bg-muted dark:bg-transparent" aria-label={t("claw.jobs.delivers")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {(["on_finding", "always", "never"] as const).map((value) => (
                <SelectItem key={value} value={value}>
                  {t(`claw.jobs.deliver.${value}`)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </span>
        <span className="hidden truncate text-ui-14 text-muted-foreground md:block" title={last?.message ?? last?.error ?? undefined}>
          {last ? `${outcomeLabel(last, t)}${last.finished_at ? `, ${when(last.finished_at)}` : ""}` : t("claw.jobs.notRunYet")}
        </span>
        <span className="row-span-2 flex items-center justify-end gap-0.5 md:row-span-1">
          {job.running ? (
            <Button size="sm" variant="ghost" onClick={() => openRun(job.running?.thread_id as string)}>
              {t("claw.jobs.openLive")}
            </Button>
          ) : (
            <button type="button" className={ROW_BUTTON} title={t("claw.jobs.run")} aria-label={t("claw.jobs.run")} onClick={() => act(() => clawJobAction(job.slug, "run"))}>
              <HugeiconsIcon icon={PlayIcon} strokeWidth={1.75} className="size-4" />
            </button>
          )}
          <button
            type="button"
            className={ROW_BUTTON}
            title={job.enabled ? t("claw.jobs.pause") : t("claw.jobs.resume")}
            aria-label={job.enabled ? t("claw.jobs.pause") : t("claw.jobs.resume")}
            onClick={() => act(() => clawJobAction(job.slug, job.enabled ? "pause" : "resume"))}
          >
            <HugeiconsIcon icon={job.enabled ? PauseIcon : PlayIcon} strokeWidth={1.75} className="size-4" />
          </button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <button type="button" className={ROW_BUTTON} aria-label={t("claw.jobs.more")}>
                <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={1.75} className="size-4" />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="app-user-menu menu-soft-surface menu-flat-destructive w-52 rounded-[14px] border-0 font-heading ring-0">
              <DropdownMenuLabel className="text-ui-12 font-medium text-muted-foreground">
                {t("claw.jobs.timeLimit")}
              </DropdownMenuLabel>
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
        </span>
      </div>
      {expanded ? (
        <div className="mb-3 ml-9 mr-4 flex flex-col gap-1 rounded-xl bg-muted/40 px-3 py-2 text-ui-13" data-claw-runs="">
          {runs === null ? (
            <Spinner className="m-2 size-4" />
          ) : runs.length === 0 ? (
            <span className="p-1 text-muted-foreground">{t("claw.jobs.noRuns")}</span>
          ) : (
            runs.map((run) => (
              <div key={run.id} className="flex min-w-0 items-center gap-3 py-1">
                <span className="w-24 shrink-0 tabular-nums text-muted-foreground">
                  {when(run.started_at ?? run.finished_at)}
                </span>
                <span className={cn("shrink-0", run.status === "failed" && "text-destructive")}>
                  {outcomeLabel(run, t)}
                </span>
                <span className="min-w-0 flex-1 truncate text-muted-foreground">{run.message ?? run.error ?? ""}</span>
                {run.thread_id ? (
                  <Button size="sm" variant="ghost" className="h-7" onClick={() => openRun(run.thread_id as string)}>
                    {run.status === "running" ? t("claw.jobs.openLive") : t("claw.jobs.open")}
                  </Button>
                ) : null}
              </div>
            ))
          )}
        </div>
      ) : null}
      <AlertDialog open={confirmDelete} onOpenChange={setConfirmDelete}>
        <AlertDialogContent className="gap-5 p-7 ring-0">
          <AlertDialogHeader>
            <AlertDialogTitle>{t("claw.jobs.deleteConfirm", { name: job.slug })}</AlertDialogTitle>
            <AlertDialogDescription className="sr-only">{t("claw.jobs.deleteConfirm", { name: job.slug })}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel variant="muted">{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction variant="destructive" onClick={() => act(() => deleteClawJob(job.slug))}>
              {t("claw.jobs.delete")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
