// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Activity01Icon,
  ArrowDown01Icon,
  ArrowRight01Icon,
  ArrowRight02Icon,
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
import type { ClawJob, ClawJobs, ClawRun } from "../types";
import { useNow } from "../use-now";
import { outcomeLabel, useWhen, verdictDot } from "./run-labels";

const ROW_BUTTON =
  "flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition hover:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50 data-[state=open]:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:data-[state=open]:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]";
const ROW =
  "rounded-xl px-4 py-3 transition-colors duration-150 hover:bg-muted/60";
const TIME_LIMITS = [5, 10, 15, 30, 60, 120];
const ACTIONS_COLUMN =
  "flex min-w-[calc(4.25rem*var(--ui-space-scale,1))] shrink-0 items-center justify-end gap-0.5";

export function ClawJobsPane(): ReactElement {
  const t = useT();
  const zone = useClawStore((state) => state.status?.timezone);
  const name =
    useClawStore((state) => state.status?.name) || t("claw.defaultName");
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
      if (
        effect.kind === "jobsChanged" ||
        effect.kind === "settingsChanged" ||
        effect.kind === "turnFinished"
      )
        load();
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
    <div
      className="mx-auto flex w-full max-w-[calc(44rem*var(--ui-space-scale,1))] flex-col px-6 pb-10 font-heading @container/jobs"
      data-claw-pane="jobs"
    >
      <div className="flex flex-col gap-1">
        <h2 className="text-ui-15 font-semibold text-foreground">
          {t("claw.tabs.jobs")}
        </h2>
        <p className="text-ui-13 text-muted-foreground">
          {t("claw.jobs.intro", { name })}
        </p>
      </div>
      <HeartbeatCard data={data} reload={load} name={name} />
      {data.jobs.length === 0 ? (
        <div
          className="mt-12 flex flex-col items-center gap-1.5 text-center"
          data-claw-jobs-empty=""
        >
          <span className="mb-2 flex size-12 items-center justify-center rounded-2xl bg-muted text-muted-foreground">
            <HugeiconsIcon
              icon={Clock01Icon}
              strokeWidth={1.75}
              className="size-5"
            />
          </span>
          <p className="text-sm text-foreground">
            {t("claw.jobs.empty", { name })}
          </p>
          <button
            type="button"
            className="max-w-md cursor-pointer text-ui-13 text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
            onClick={() => {
              setPane("chat");
              aui.composer().setText(example);
              window.setTimeout(
                () =>
                  document
                    .querySelector<HTMLTextAreaElement>(".aui-composer-input")
                    ?.focus(),
                50,
              );
            }}
          >
            “{example}”
          </button>
        </div>
      ) : (
        <div className="mt-6 flex flex-col gap-0.5">
          {zone && zone !== browserTimeZone() ? (
            <p className="px-4 pb-2 text-ui-12 text-muted-foreground">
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
          {data.jobs.map((job) => (
            <JobRow key={job.slug} job={job} reload={load} />
          ))}
        </div>
      )}
    </div>
  );
}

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
      useClawStore.setState((state) => ({
        runThreads: { ...state.runThreads, [threadId]: name },
      }));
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
  const summary = beat.enabled
    ? beat.tasks.length === 0
      ? t("claw.jobs.heartbeatNoTasks", { minutes, name })
      : beat.tasks.length === 1
        ? t("claw.jobs.heartbeatSummaryOne", {
            minutes,
            next: when(beat.next_run_at) || "-",
          })
        : t("claw.jobs.heartbeatSummary", {
            minutes,
            next: when(beat.next_run_at) || "-",
            count: beat.tasks.length,
          })
    : t("claw.jobs.heartbeatOff", { name });
  const [beforeMinutes, afterMinutes = ""] = t("claw.jobs.minutes", {
    count: "\u0001",
  }).split("\u0001");
  return (
    <div
      className="mt-6 rounded-2xl bg-muted/50 px-5 py-4 dark:bg-muted/40"
      data-claw-heartbeat=""
    >
      <div className="flex items-center gap-3">
        <HugeiconsIcon
          icon={Activity01Icon}
          strokeWidth={1.75}
          className="size-4 shrink-0 text-muted-foreground"
        />
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="text-sm font-medium text-foreground">
            {t("claw.jobs.heartbeat")}
          </span>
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
        />
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2 pl-7">
        <div
          className="flex items-center gap-2 text-ui-13 text-muted-foreground [&_[data-slot=number-input]]:w-20 [&_input]:w-20 [&_input]:rounded-full"
          title={t("claw.jobs.everyHint")}
        >
          {t("claw.jobs.every")} {beforeMinutes.trim()}
          <NumberInput
            compact={true}
            value={minutes}
            min={5}
            max={1440}
            label={`${t("claw.jobs.every")} (${t("claw.jobs.everyHint")})`}
            onSave={(every_minutes) => patch({ every_minutes })}
          />
          {afterMinutes.trim()}
        </div>
        <span className="ml-auto flex items-center gap-1">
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
          ) : (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => act(() => clawJobAction("heartbeat", "run"))}
            >
              <PlayIcon strokeWidth={1.75} className="size-icon" />
              {t("claw.jobs.run")}
            </Button>
          )}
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
        </span>
      </div>
    </div>
  );
}

function DeliverSelect({
  job,
  act,
}: {
  job: ClawJob;
  act: (action: () => Promise<unknown>) => void;
}): ReactElement {
  const t = useT();
  return (
    <Select
      value={job.deliver}
      onValueChange={(deliver) =>
        act(() =>
          patchClawJob(job.slug, { deliver: deliver as ClawJob["deliver"] }),
        )
      }
    >
      <SelectTrigger
        size="sm"
        className="max-w-44 border-transparent bg-muted text-ui-13 text-muted-foreground shadow-none hover:text-foreground"
        aria-label={t("claw.jobs.delivers")}
        title={`${t("claw.jobs.delivers")}: ${t("claw.jobs.deliversHint")}`}
      >
        <SelectValue>{t(`claw.jobs.deliver.${job.deliver}`)}</SelectValue>
      </SelectTrigger>
      <SelectContent className="max-w-80">
        {(["on_finding", "always", "never"] as const).map((value) => (
          <SelectItem
            key={value}
            value={value}
            textValue={t(`claw.jobs.deliver.${value}`)}
          >
            <span className="flex flex-col">
              <span>{t(`claw.jobs.deliver.${value}`)}</span>
              <span className="text-ui-12 text-muted-foreground">
                {t(`claw.jobs.deliverHint.${value}`)}
              </span>
            </span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

function JobRow({
  job,
  reload,
}: { job: ClawJob; reload: () => void }): ReactElement {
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
        const named = Object.fromEntries(
          result.runs
            .filter((run) => run.thread_id)
            .map((run) => [run.thread_id as string, job.slug]),
        );
        useClawStore.setState((state) => ({
          runThreads: { ...state.runThreads, ...named },
        }));
      },
      () => setRuns([]),
    );
  }, [expanded, job.slug, job.last_run?.id, job.running]);
  const last = job.last_run;
  const next = job.running ? (
    <span className="inline-flex items-center gap-1.5 text-foreground">
      <Spinner className="size-3" />
      {t("claw.jobs.running", {
        time: elapsedLabel(job.last_run?.started_at ?? now, now),
      })}
    </span>
  ) : job.enabled ? (
    `${t("claw.jobs.next")} ${when(job.next_run_at) || "-"}`
  ) : (
    t("claw.jobs.paused")
  );
  const lastText = last
    ? `${t("claw.jobs.lastRun")}: ${outcomeLabel(last, t)}`
    : t("claw.jobs.notRunYet");
  const failures =
    job.failures === 1
      ? t("claw.jobs.failuresOne")
      : t("claw.jobs.failures", { count: job.failures });
  return (
    <div data-claw-job={job.slug}>
      <div className={cn("group/task-row flex items-center gap-3", ROW)}>
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <button
            type="button"
            onClick={() => setExpanded((open) => !open)}
            className="flex min-w-0 cursor-pointer items-center gap-1.5 rounded-md text-left focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            aria-expanded={expanded}
          >
            <span
              className={cn(
                "truncate text-sm font-medium text-foreground",
                !job.enabled && "text-muted-foreground",
              )}
            >
              {job.slug}
            </span>
            <HugeiconsIcon
              icon={expanded ? ArrowDown01Icon : ArrowRight01Icon}
              strokeWidth={1.75}
              className="size-3.5 shrink-0 text-muted-foreground"
            />
            {job.failures > 0 ? (
              <span className="shrink-0 rounded-full bg-destructive/10 px-2 py-0.5 text-ui-11 font-medium text-destructive">
                {failures}
              </span>
            ) : null}
          </button>
          <p className="flex min-w-0 items-center gap-1.5 text-ui-13 text-muted-foreground">
            <span className="shrink-0 truncate" title={job.schedule}>
              {job.schedule}
            </span>
            <span aria-hidden={true}>·</span>
            <span className="shrink-0">{next}</span>
            <span aria-hidden={true} className={cn(job.running && "hidden")}>
              ·
            </span>
            <span
              className={cn(
                "min-w-0 truncate",
                last?.status === "failed" && "text-destructive",
                job.running && "hidden",
              )}
              title={
                [
                  last?.finished_at ? when(last.finished_at) : "",
                  last?.message ?? last?.error ?? "",
                ]
                  .filter(Boolean)
                  .join(" · ") || undefined
              }
            >
              {lastText}
            </span>
          </p>
        </div>
        <span className="hidden shrink-0 @lg/jobs:block">
          <DeliverSelect job={job} act={act} />
        </span>
        <div className={ACTIONS_COLUMN}>
          {job.running ? (
            <Button
              size="sm"
              variant="ghost"
              onClick={() =>
                openRun(job.running?.thread_id as string, job.slug)
              }
            >
              {t("claw.jobs.openLive")}
            </Button>
          ) : (
            <button
              type="button"
              aria-label={t("claw.jobs.run")}
              title={t("claw.jobs.run")}
              onClick={() => act(() => clawJobAction(job.slug, "run"))}
              className={ROW_BUTTON}
            >
              <PlayIcon strokeWidth={1.75} className="size-4" />
            </button>
          )}
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <button
                type="button"
                className={ROW_BUTTON}
                aria-label={t("claw.jobs.more")}
                title={t("claw.jobs.more")}
              >
                <HugeiconsIcon
                  icon={MoreHorizontalIcon}
                  strokeWidth={1.75}
                  className="size-4"
                />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent
              align="end"
              className="app-user-menu menu-soft-surface menu-flat-destructive ring-0 w-52 font-heading rounded-[14px] border-0"
            >
              <DropdownMenuItem
                onSelect={() =>
                  act(() =>
                    clawJobAction(job.slug, job.enabled ? "pause" : "resume"),
                  )
                }
              >
                {job.enabled ? (
                  <HugeiconsIcon
                    icon={PauseIcon}
                    strokeWidth={1.75}
                    className="size-icon"
                  />
                ) : (
                  <PlayIcon strokeWidth={1.75} className="size-icon" />
                )}
                {job.enabled ? t("claw.jobs.pause") : t("claw.jobs.resume")}
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuLabel className="text-muted-foreground">
                {t("claw.jobs.timeLimit")}
              </DropdownMenuLabel>
              <DropdownMenuRadioGroup
                value={String(job.timeout_minutes)}
                onValueChange={(value) =>
                  act(() =>
                    patchClawJob(job.slug, { timeout_minutes: Number(value) }),
                  )
                }
              >
                {[...new Set([...TIME_LIMITS, job.timeout_minutes])]
                  .sort((a, b) => a - b)
                  .map((minutes) => (
                    <DropdownMenuRadioItem
                      key={minutes}
                      value={String(minutes)}
                    >
                      {t("claw.jobs.minutes", { count: minutes })}
                    </DropdownMenuRadioItem>
                  ))}
              </DropdownMenuRadioGroup>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                variant="destructive"
                onSelect={() => setConfirmDelete(true)}
              >
                <HugeiconsIcon
                  icon={TrashIcon}
                  strokeWidth={1.75}
                  className="size-icon"
                />
                {t("claw.jobs.delete")}
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>
      {expanded ? (
        <div className="mb-2 flex flex-col px-4 text-ui-13" data-claw-runs="">
          <div
            className="flex items-center gap-2 py-2 @lg/jobs:hidden"
            data-claw-job-details=""
          >
            <DeliverSelect job={job} act={act} />
          </div>
          {runs === null ? (
            <Spinner className="my-3 size-4" />
          ) : runs.length === 0 ? (
            <span className="py-2 text-muted-foreground">
              {t("claw.jobs.noRuns")}
            </span>
          ) : (
            runs.map((run) => (
              <div
                key={run.id}
                className="flex min-h-8 min-w-0 items-center gap-3"
              >
                <span className="w-16 shrink-0 tabular-nums text-muted-foreground">
                  {when(run.started_at ?? run.finished_at)}
                </span>
                <span
                  className={cn(
                    "flex min-w-0 max-w-[45%] shrink-0 items-center gap-2 text-foreground",
                    run.status === "failed" && "text-destructive",
                  )}
                  title={run.error_code ?? undefined}
                >
                  <span
                    className={cn(
                      "size-1.5 shrink-0 rounded-full",
                      verdictDot(run),
                    )}
                  />
                  <span className="truncate">{outcomeLabel(run, t)}</span>
                </span>
                <span
                  className="min-w-0 flex-1 truncate text-muted-foreground"
                  title={run.message ?? undefined}
                >
                  {run.status === "failed" ? "" : (run.message ?? "")}
                </span>
                {run.thread_id ? (
                  <button
                    type="button"
                    onClick={() => openRun(run.thread_id as string, job.slug)}
                    aria-label={
                      run.status === "running"
                        ? t("claw.jobs.openLive")
                        : t("claw.jobs.open")
                    }
                    title={
                      run.status === "running"
                        ? t("claw.jobs.openLive")
                        : t("claw.jobs.open")
                    }
                    className={cn(ROW_BUTTON, "size-8")}
                  >
                    <HugeiconsIcon
                      icon={ArrowRight02Icon}
                      strokeWidth={1.75}
                      className="size-4"
                    />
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
