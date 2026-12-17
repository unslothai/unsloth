// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  ArrowDown01Icon,
  ArrowReloadHorizontalIcon,
  ArrowRight01Icon,
  Clock01Icon,
  FavouriteIcon,
  MoreHorizontalIcon,
  PauseIcon,
  PlayIcon,
  TrashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useAui } from "@assistant-ui/react";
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
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { type TranslationKey, useT } from "@/i18n";
import { browserTimeZone } from "@/lib/time-format";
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
import { clawTime } from "../time-zone";
import type { ClawJob, ClawJobs, ClawRun } from "../types";

const ROW_BUTTON =
  "flex h-8 items-center gap-1.5 rounded-full px-2.5 text-ui-13 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";
const ICON_BUTTON =
  "flex size-8 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";
const TIME_LIMITS = [5, 10, 15, 30, 60, 120];
// The actions column has a fixed width, so the header row lines up with the job rows.
// The table switches on its own width (a container query), not the window's: with Studio's
// sidebar open, a 1024 px window leaves too little room for six columns.
const GRID =
  "@4xl/jobs:grid-cols-[minmax(0,1.2fr)_minmax(0,1.1fr)_5.5rem_11.5rem_minmax(0,1.2fr)_13.5rem]";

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
  const example = t("claw.jobs.emptyExample");
  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-6 px-5 pb-16 font-heading @container/jobs sm:px-8" data-claw-pane="jobs">
      <p className="px-1 text-ui-13 leading-snug text-muted-foreground">{t("claw.jobs.intro", { name })}</p>
      <HeartbeatCard data={data} reload={load} name={name} />
      {data.jobs.length === 0 ? (
        <div className="flex flex-col items-center gap-3 rounded-[20px] border border-dashed border-border px-6 py-12 text-center" data-claw-jobs-empty="">
          <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.5} className="size-7 text-muted-foreground" />
          <p className="text-ui-15 text-muted-foreground">{t("claw.jobs.empty", { name })}</p>
          <button
            type="button"
            onClick={() => {
              setPane("chat");
              aui.composer().setText(example);
              window.setTimeout(
                () => document.querySelector<HTMLTextAreaElement>(".aui-composer-input")?.focus(),
                50,
              );
            }}
            className="max-w-md rounded-xl bg-muted/60 px-4 py-2.5 text-ui-15 transition-colors hover:bg-muted"
          >
            “{example}”
          </button>
        </div>
      ) : (
        <div className="flex flex-col">
          {zone && zone !== browserTimeZone() ? (
            <p className="px-4 pb-2 text-ui-12 text-muted-foreground">
              {t("claw.jobs.timesIn", { zone, name })}{" "}
              <button
                type="button"
                onClick={() => setPane("settings")}
                className="underline underline-offset-2 hover:text-foreground"
              >
                {t("claw.jobs.changeZone")}
              </button>
            </p>
          ) : null}
          <div className={cn("hidden gap-3 px-4 pb-2 text-ui-12 font-medium text-muted-foreground @4xl/jobs:grid", GRID)}>
            <span>{t("claw.jobs.name")}</span>
            <span>{t("claw.jobs.schedule")}</span>
            <span>{t("claw.jobs.next")}</span>
            <span title={t("claw.jobs.deliversHint")} className="cursor-help underline decoration-dotted underline-offset-2">
              {t("claw.jobs.delivers")}
            </span>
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

/** A number saved when it is left or entered, kept within its range. */
function MinutesField({
  value,
  min,
  max,
  label,
  onSave,
}: {
  value: number;
  min: number;
  max: number;
  label: string;
  onSave: (value: number) => void;
}): ReactElement {
  const [draft, setDraft] = useState(String(value));
  const [shown, setShown] = useState(value);
  if (shown !== value) {
    setShown(value);
    setDraft(String(value));
  }
  const commit = () => {
    const parsed = Math.round(Number(draft));
    if (!Number.isFinite(parsed)) {
      setDraft(String(value));
      return;
    }
    const clamped = Math.min(max, Math.max(min, parsed));
    setDraft(String(clamped));
    if (clamped !== value) onSave(clamped);
  };
  return (
    <Input
      type="number"
      inputMode="numeric"
      min={min}
      max={max}
      value={draft}
      aria-label={label}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") (event.target as HTMLInputElement).blur();
      }}
      className="h-8 w-20 rounded-full text-center tabular-nums"
    />
  );
}

/** The heartbeat: what it is, whether it runs, how often, and its checklist. */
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
  const beat = data.heartbeat;
  const patch = (heartbeat: { enabled?: boolean; every_minutes?: number }) => {
    void patchClawSettings({ heartbeat }).then(reload, (error: unknown) =>
      toast.error(t("claw.jobs.actionFailed"), { description: String(error) }),
    );
  };
  const minutes = beat.every_minutes;
  const summary = !beat.enabled
    ? t("claw.jobs.heartbeatOff", { name, minutes })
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
    <div className="flex flex-col gap-3 rounded-[20px] border border-border px-5 py-4 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]" data-claw-heartbeat="">
      <div className="flex items-start gap-3">
        <HugeiconsIcon icon={FavouriteIcon} strokeWidth={1.75} className="mt-0.5 size-5 shrink-0 text-rose-500" />
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="text-ui-15 font-semibold">{t("claw.jobs.heartbeat")}</span>
          <span className="text-ui-13 leading-snug text-muted-foreground">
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
          className="mt-0.5"
        />
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3 pl-8">
        <label className="flex items-center gap-2 text-ui-13 text-muted-foreground">
          {t("claw.jobs.every")}
          <MinutesField
            value={minutes}
            min={5}
            max={1440}
            label={`${t("claw.jobs.every")} (${t("claw.jobs.everyHint")})`}
            onSave={(every_minutes) => patch({ every_minutes })}
          />
          <span className="text-ui-12">{t("claw.jobs.everyHint")}</span>
        </label>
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
        className="h-8 w-full border-none bg-transparent px-2 text-ui-14 shadow-none hover:bg-muted dark:bg-transparent"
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
    <div className="border-t border-border/60 first:border-t-0" data-claw-job={job.slug}>
      <div className={cn("grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-3 gap-y-1 rounded-xl px-4 py-3 transition-colors hover:bg-muted/50", GRID)}>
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
              {failures}
            </span>
          ) : null}
        </button>
        <span
          className="col-start-1 row-start-2 pl-5 text-ui-13 leading-snug text-muted-foreground @4xl/jobs:col-start-auto @4xl/jobs:row-start-auto @4xl/jobs:pl-0 @4xl/jobs:text-ui-14 @4xl/jobs:text-foreground/85"
          title={job.schedule}
        >
          {job.schedule}
        </span>
        <span className="hidden text-ui-14 text-muted-foreground @4xl/jobs:block">{next}</span>
        <span className="hidden @4xl/jobs:block">
          <DeliverSelect job={job} act={act} />
        </span>
        <span className="hidden truncate text-ui-14 text-muted-foreground @4xl/jobs:block" title={last?.message ?? last?.error ?? undefined}>
          {lastText}
        </span>
        <span className="row-span-2 flex items-center justify-end gap-0.5 @4xl/jobs:row-span-1">
          {job.running ? (
            <Button size="sm" variant="ghost" onClick={() => openRun(job.running?.thread_id as string)}>
              {t("claw.jobs.openLive")}
            </Button>
          ) : (
            <button type="button" className={ROW_BUTTON} onClick={() => act(() => clawJobAction(job.slug, "run"))}>
              <HugeiconsIcon icon={PlayIcon} strokeWidth={1.75} className="size-3.5" />
              {t("claw.jobs.run")}
            </button>
          )}
          <button
            type="button"
            className={ROW_BUTTON}
            onClick={() => act(() => clawJobAction(job.slug, job.enabled ? "pause" : "resume"))}
          >
            <HugeiconsIcon icon={job.enabled ? PauseIcon : ArrowReloadHorizontalIcon} strokeWidth={1.75} className="size-3.5" />
            {job.enabled ? t("claw.jobs.pause") : t("claw.jobs.resume")}
          </button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <button type="button" className={ICON_BUTTON} aria-label={t("claw.jobs.more")} title={t("claw.jobs.more")}>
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
          {/* On narrow widths the row's columns are hidden: they are listed here instead. */}
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-3 gap-y-1 border-b border-border/50 pb-2 @4xl/jobs:hidden" data-claw-job-details="">
            <dt className="text-muted-foreground">{t("claw.jobs.next")}</dt>
            <dd>{next}</dd>
            <dt className="text-muted-foreground">{t("claw.jobs.delivers")}</dt>
            <dd>
              <DeliverSelect job={job} act={act} />
            </dd>
            <dt className="text-muted-foreground">{t("claw.jobs.lastRun")}</dt>
            <dd className="truncate">{lastText}</dd>
          </dl>
          {runs === null ? (
            <Spinner className="m-2 size-4" />
          ) : runs.length === 0 ? (
            <span className="p-1 text-muted-foreground">{t("claw.jobs.noRuns")}</span>
          ) : (
            runs.map((run) => (
              <div key={run.id} className="flex min-w-0 items-center gap-3 py-1">
                <span className="w-12 shrink-0 tabular-nums text-muted-foreground @3xl/jobs:w-24">
                  {when(run.started_at ?? run.finished_at)}
                </span>
                <span
                  className={cn(
                    "min-w-0 flex-1 @3xl/jobs:flex-none @3xl/jobs:shrink-0",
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
                  <Button size="sm" variant="ghost" className="h-7 shrink-0" onClick={() => openRun(run.thread_id as string)}>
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
            <AlertDialogDescription className="text-pretty leading-relaxed">
              {t("claw.jobs.deleteBody")}
            </AlertDialogDescription>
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
