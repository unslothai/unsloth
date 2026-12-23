// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { CARD } from "@/features/scheduled-tasks/schedule-fields";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { useLocale, useT } from "@/i18n";
import { useTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { Clock04Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useState } from "react";
import { getClawJobRuns } from "../api";
import { useClawStore } from "../store";
import { clawClock, clawDay } from "../time-zone";
import type { ClawRun } from "../types";
import { MENU } from "./job-item";
import { useModelName } from "../pickers";
import { failureReason, outcomeLabel, useWhen, verdictDot } from "./run-labels";

type OpenRun = (threadId: string, name: string) => void;

const RECENT = 6;

export function RunHistory({
  slug,
  openRun,
  onViewAll,
}: {
  slug: string;
  openRun: OpenRun;
  onViewAll: () => void;
}): ReactElement {
  const t = useT();
  return (
    <DropdownMenuSub>
      <DropdownMenuSubTrigger data-claw-history="">
        <HugeiconsIcon icon={Clock04Icon} strokeWidth={1.75} className="size-4" />
        {t("claw.jobs.history")}
      </DropdownMenuSubTrigger>
      <DropdownMenuSubContent
        collisionPadding={12}
        className={cn(MENU, "max-h-[var(--radix-dropdown-menu-content-available-height)] w-64 overflow-y-auto")}
        data-claw-run-list={slug}
      >
        <RecentRuns slug={slug} openRun={openRun} onViewAll={onViewAll} />
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  );
}

function useRuns(slug: string): ClawRun[] | null {
  const [runs, setRuns] = useState<ClawRun[] | null>(null);
  useEffect(() => {
    let live = true;
    getClawJobRuns(slug).then(
      (result) => {
        if (!live) return;
        setRuns(result.runs);
        const named = Object.fromEntries(
          result.runs
            .filter((run) => run.thread_id)
            .map((run) => [run.thread_id as string, slug]),
        );
        useClawStore.setState((state) => ({
          runThreads: { ...state.runThreads, ...named },
        }));
      },
      () => live && setRuns([]),
    );
    return () => {
      live = false;
    };
  }, [slug]);
  return runs;
}

function RecentRuns({
  slug,
  openRun,
  onViewAll,
}: {
  slug: string;
  openRun: OpenRun;
  onViewAll: () => void;
}): ReactElement {
  const t = useT();
  const when = useWhen();
  const runs = useRuns(slug);
  if (runs === null) return <Spinner className="m-3 size-4" />;
  if (runs.length === 0)
    return (
      <p className="px-3 py-2 text-ui-13 text-muted-foreground">
        {t("claw.jobs.noRuns")}
      </p>
    );
  return (
    <>
      {runs.slice(0, RECENT).map((run) => {
        const outcome = outcomeLabel(run, t, when);
        const short =
          run.status === "failed"
            ? t("claw.jobs.failed")
            : (run.outcome === "finding" && run.message) || outcome;
        return (
          <DropdownMenuItem
            key={run.id}
            disabled={!run.thread_id}
            onSelect={() => openRun(run.thread_id as string, slug)}
            title={[outcome, run.message].filter(Boolean).join(" · ")}
          >
            <span className={cn("size-1.5 shrink-0 rounded-full", verdictDot(run))} />
            <span className="min-w-0 flex-1 truncate">{short}</span>
            <span className="shrink-0 text-ui-12 text-muted-foreground! tabular-nums">
              {when(run.started_at ?? run.finished_at)}
            </span>
          </DropdownMenuItem>
        );
      })}
      <DropdownMenuSeparator />
      <DropdownMenuItem onSelect={onViewAll} className="justify-center" data-claw-history-all="">
        {t("chatComposer.quotes.viewAll")}
      </DropdownMenuItem>
    </>
  );
}

interface RunDay {
  key: string;
  label: string;
  runs: ClawRun[];
}

function useRunDays(runs: ClawRun[] | null): RunDay[] {
  const t = useT();
  const locale = useLocale();
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  const days: RunDay[] = [];
  for (const run of runs ?? []) {
    const { key, near, label } = clawDay(runTime(run), zone, locale);
    const last = days.at(-1);
    if (last?.key === key) last.runs.push(run);
    else days.push({ key, label: near ? t(`library.chats.groups.${near}`) : label, runs: [run] });
  }
  return days;
}

const runTime = (run: ClawRun): number => run.started_at ?? run.finished_at ?? run.retry_at ?? Date.now();

function RunRow({ run, onOpen }: { run: ClawRun; onOpen: () => void }): ReactElement {
  const t = useT();
  const locale = useLocale();
  const when = useWhen();
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  const failed = run.status === "failed";
  const note = failed ? failureReason(run, t) : run.message;
  const model = useModelName(run.model);
  return (
    <li>
      <button
        type="button"
        disabled={!run.thread_id}
        onClick={onOpen}
        className="flex w-full cursor-pointer gap-3 px-4 py-3 text-start outline-none transition-colors hover:bg-accent/50 focus-visible:bg-accent/50 disabled:cursor-default disabled:hover:bg-transparent"
      >
        <span className="flex h-[1lh] shrink-0 items-center text-sm">
          <span className={cn("size-1.5 rounded-full", verdictDot(run))} />
        </span>
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="flex items-baseline justify-between gap-3">
            <span className="truncate text-sm">
              {failed ? t("claw.jobs.failed") : outcomeLabel(run, t, when)}
            </span>
            <span className="shrink-0 text-ui-12 text-muted-foreground tabular-nums">
              {clawClock(runTime(run), zone, locale)}
            </span>
          </span>
          {note ? (
            <span className="line-clamp-3 text-ui-13 leading-snug text-muted-foreground">{note}</span>
          ) : null}
          {model ? <span className="truncate text-ui-12 text-muted-foreground">{model}</span> : null}
        </span>
      </button>
    </li>
  );
}

export function RunHistoryDialog({
  slug,
  title,
  openRun,
  onClose,
}: {
  slug: string;
  title: string;
  openRun: OpenRun;
  onClose: () => void;
}): ReactElement {
  const t = useT();
  const runs = useRuns(slug);
  const days = useRunDays(runs);
  const fades = useScrollFades();
  useTimeFormat();
  return (
    <Dialog open={true} onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        className="dialog-soft-surface flex max-h-[min(80svh,40rem)] flex-col gap-5 pb-0 outline-none sm:max-w-lg"
        // The runs are still loading, so focus would land on Close and ring it.
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          (event.currentTarget as HTMLElement).focus();
        }}
        data-claw-history-dialog={slug}
      >
        <DialogHeader>
          <DialogTitle>{t("claw.jobs.history")}</DialogTitle>
          <DialogDescription>{title}</DialogDescription>
        </DialogHeader>
        {runs === null ? (
          <Spinner className="mx-auto mt-6 mb-14 size-5" />
        ) : runs.length === 0 ? (
          <p className="pt-4 pb-12 text-center text-sm text-muted-foreground">{t("claw.jobs.noRuns")}</p>
        ) : (
          <div
            ref={fades.attach}
            onScroll={fades.onScroll}
            className={cn(
              "hover-scrollbar panel-scroll-fade -mx-7 min-h-0 overflow-y-auto overscroll-contain px-7 pb-7",
              fades.className,
            )}
          >
            <div className="flex flex-col gap-5">
              {days.map((day) => (
                <section key={day.key} className="flex flex-col gap-2">
                  <h3 className="px-1 text-ui-13 font-medium text-muted-foreground">{day.label}</h3>
                  <ul className={CARD}>
                    {day.runs.map((run) => (
                      <RunRow
                        key={run.id}
                        run={run}
                        onOpen={() => {
                          onClose();
                          openRun(run.thread_id as string, slug);
                        }}
                      />
                    ))}
                  </ul>
                </section>
              ))}
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
