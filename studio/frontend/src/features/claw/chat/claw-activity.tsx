// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Clock01Icon, TrashIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useLocale, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { deleteClawConversation, getClawActivity, getClawJobs, listClawConversations } from "../api";
import { useJobActions } from "../jobs/job-item";
import { jobTitle } from "../jobs/job-name";
import { outcomeLabel, useWhen } from "../jobs/run-labels";
import { RunHistoryDialog } from "../jobs/run-list";
import { onClawEffect, useClawStore } from "../store";
import { clawClock } from "../time-zone";
import type { ClawConversation, ClawJobDay, ClawJobs } from "../types";
import { conversationTitle, conversationWhen } from "./conversation-labels";
import { type TimelineFilter, type TimelineItem, buildTimeline } from "./timeline";
import { TopicIcon } from "./topic-icon";
import { useClawView } from "./use-claw-view";

function Row({
  icon,
  title,
  schedule,
  at,
  atTitle,
  meta,
  body,
  onClick,
  trailing,
  active,
}: {
  icon: ReactNode;
  title: ReactNode;
  schedule?: string;
  at?: string | null;
  atTitle?: string;
  meta?: ReactNode;
  body?: ReactNode;
  onClick?: () => void;
  trailing?: ReactNode;
  active?: boolean;
}): ReactElement {
  const t = useT();
  return (
    <div
      className={cn(
        "group/row relative flex transition-colors",
        active ? "bg-muted/50" : onClick && "hover:bg-muted/35",
      )}
    >
      <button
        type="button"
        onClick={onClick}
        disabled={!onClick}
        aria-current={active || undefined}
        className="flex min-w-0 flex-1 cursor-pointer items-center gap-3 px-5 py-2.5 text-left focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring disabled:cursor-default"
      >
        <span
          className={cn(
            "flex size-9 shrink-0 items-center justify-center rounded-full text-foreground/80",
            active ? "bg-background" : "bg-muted",
          )}
        >
          {icon}
        </span>
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="flex min-w-0 items-baseline gap-3">
            <span className="flex min-w-0 flex-1 items-center gap-1.5 text-sm font-medium text-foreground">
              <span className="truncate">{title}</span>
              {schedule ? (
                <span
                  role="img"
                  aria-label={`${t("scheduledTasks.title")}: ${schedule}`}
                  title={schedule}
                  className="shrink-0 text-muted-foreground"
                  data-claw-scheduled=""
                >
                  <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-3.5" />
                </span>
              ) : null}
            </span>
            {at ? (
              <span
                className={cn(
                  "shrink-0 text-ui-12 text-muted-foreground tabular-nums transition-opacity",
                  trailing && "group-focus-within/row:opacity-0 group-hover/row:opacity-0 [@media(hover:none)]:mr-7 [@media(hover:none)]:opacity-100!",
                )}
                title={atTitle}
              >
                {at}
              </span>
            ) : null}
          </span>
          {meta ? <span className="truncate text-ui-12 text-muted-foreground">{meta}</span> : null}
          {body ? <span className="line-clamp-2 text-ui-12 text-muted-foreground">{body}</span> : null}
        </span>
      </button>
      {trailing}
    </div>
  );
}

function Empty({ children }: { children: ReactNode }): ReactElement {
  return <p className="px-5 py-10 text-center text-ui-13 text-muted-foreground">{children}</p>;
}

function useJobActivity(): { jobs: ClawJobs | null; days: ClawJobDay[] | null } {
  const running = useClawStore((state) => state.status?.jobs_running.length ?? 0);
  const [jobs, setJobs] = useState<ClawJobs | null>(null);
  const [days, setDays] = useState<ClawJobDay[] | null>(null);
  const load = useCallback(() => {
    getClawJobs().then(setJobs, () => undefined);
    getClawActivity().then(
      (result) => setDays(result.days),
      () => setDays((current) => current ?? []),
    );
  }, []);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a job starting or ending is the refetch trigger.
  useEffect(() => load(), [running, load]);
  useEffect(
    () =>
      onClawEffect((effect) => {
        if (effect.kind === "jobsChanged" || effect.kind === "turnFinished" || effect.kind === "settingsChanged") load();
      }),
    [load],
  );
  return { jobs, days };
}

function useConversations() {
  const current = useClawStore((state) => state.status?.thread_id ?? null);
  const [items, setItems] = useState<ClawConversation[] | null>(null);
  const [failed, setFailed] = useState(false);
  // The generation travels with the cursor, so a page asked for while the list refetches is dropped.
  const [nextPage, setNextPage] = useState<{ cursor: string; ticket: number } | null>(null);
  const [loadingMore, setLoadingMore] = useState(false);
  const [moreFailed, setMoreFailed] = useState(false);
  const [sentinel, setSentinel] = useState<HTMLDivElement | null>(null);
  const generation = useRef(0);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a new current conversation is the refetch trigger.
  useEffect(() => {
    const ticket = ++generation.current;
    listClawConversations().then(
      (result) => {
        if (ticket !== generation.current) return;
        setItems(result.items);
        setNextPage(result.next_cursor ? { cursor: result.next_cursor, ticket } : null);
        setFailed(false);
        setMoreFailed(false);
        setLoadingMore(false);
      },
      () => {
        if (ticket === generation.current) setFailed(true);
      },
    );
  }, [current]);
  useEffect(
    () =>
      onClawEffect((effect) => {
        if (effect.kind !== "turnFinished") return;
        const ticket = generation.current;
        listClawConversations().then(
          (result) => {
            if (ticket !== generation.current) return;
            const fresh = new Map(result.items.map((item) => [item.thread_id, item]));
            setItems((previous) => previous?.map((item) => fresh.get(item.thread_id) ?? item) ?? null);
          },
          () => undefined,
        );
      }),
    [],
  );
  // A new observer after each page: one does not fire again while the end stays in view.
  useEffect(() => {
    if (!sentinel || !nextPage || loadingMore || moreFailed) return;
    const { cursor, ticket } = nextPage;
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        observer.disconnect();
        setLoadingMore(true);
        listClawConversations(cursor).then(
          (result) => {
            if (ticket !== generation.current) return;
            setItems((previous) => {
              const seen = new Set((previous ?? []).map((item) => item.thread_id));
              return [...(previous ?? []), ...result.items.filter((item) => !seen.has(item.thread_id))];
            });
            setNextPage(result.next_cursor ? { cursor: result.next_cursor, ticket } : null);
            setLoadingMore(false);
          },
          () => {
            if (ticket !== generation.current) return;
            setMoreFailed(true);
            setLoadingMore(false);
          },
        );
      },
      { root: sentinel.closest("[data-claw-panel-scroll]"), rootMargin: "0px 0px 200px 0px" },
    );
    observer.observe(sentinel);
    return () => observer.disconnect();
  }, [sentinel, nextPage, loadingMore, moreFailed]);
  const forget = (threadId: string) =>
    // The cursor is the last loaded row's own key, so a row taken out does not move later pages.
    setItems((previous) => previous?.filter((item) => item.thread_id !== threadId) ?? null);
  return {
    current,
    items,
    failed,
    more: nextPage !== null,
    loadingMore,
    moreFailed,
    retry: () => setMoreFailed(false),
    setSentinel,
    forget,
  };
}

function Section({
  title,
  count,
  children,
}: { title: string; count?: number; children: ReactNode }): ReactElement {
  const [open, setOpen] = useState(true);
  return (
    <section className="flex flex-col gap-0.5">
      <h3>
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen((shown) => !shown)}
          className="group/heading flex w-full cursor-pointer items-center justify-between gap-3 px-5 py-1.5 text-left text-ui-14 font-medium text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring"
        >
          <span className="truncate">
            {title}
            {count ? <span className="ml-1.5 font-normal text-muted-foreground tabular-nums">{count}</span> : null}
          </span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={2}
            className={cn("size-4 shrink-0 text-muted-foreground transition group-hover/heading:text-foreground", !open && "-rotate-90 rtl:rotate-90")}
          />
        </button>
      </h3>
      {open ? children : null}
    </section>
  );
}

function Upcoming({ jobs }: { jobs: ClawJobs }): ReactElement {
  const t = useT();
  const when = useWhen();
  const { setPane } = useClawView();
  const waiting = jobs.jobs.filter((job) => job.enabled && !job.finished);
  const next = waiting
    .filter((job) => job.next_run_at !== null)
    .sort((a, b) => (a.next_run_at ?? 0) - (b.next_run_at ?? 0))[0];
  const none = jobs.jobs.length === 0;
  return (
    <Section title={t("scheduledTasks.title")} count={waiting.length}>
      <div data-claw-upcoming="">
        {next ? (
          <Row
            icon={<TopicIcon text={`${next.slug} ${next.title}`} fallback="⚙️" />}
            title={jobTitle(next.slug)}
            meta={`${t("scheduledTasks.columns.nextRun")} · ${when(next.next_run_at)}`}
            onClick={() => setPane("jobs")}
          />
        ) : null}
        <div className="flex justify-center px-5 pt-1.5">
          <Button
            variant="ghost"
            className="rounded-full px-5 text-ui-14 font-medium text-foreground hover:bg-muted/60"
            onClick={() => {
              if (none) useClawStore.setState({ newJobOpen: true });
              setPane("jobs");
            }}
            data-claw-all-jobs=""
          >
            {t(none ? "claw.jobs.newJob" : "claw.panel.seeAllJobs")}
          </Button>
        </div>
      </div>
    </Section>
  );
}

function JobDayRow({
  day,
  onHistory,
}: { day: ClawJobDay; onHistory: () => void }): ReactElement {
  const t = useT();
  const locale = useLocale();
  const when = useWhen();
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  const { openRun } = useJobActions(() => undefined);
  const { last, count } = day;
  const beat = day.kind === "heartbeat";
  const title = beat ? t("claw.jobs.heartbeat") : jobTitle(day.slug);
  const thread = last.thread_id;
  const outcome = (
    <span className={cn(last.status === "failed" && "text-destructive", last.status === "running" && "text-amber-600 dark:text-amber-400")}>
      {last.status === "failed" ? t("claw.jobs.failed") : outcomeLabel(last, t, when)}
    </span>
  );
  return (
    <Row
      icon={<TopicIcon text={beat ? "" : `${title} ${day.title}`} fallback={beat ? "💓" : "⚙️"} />}
      title={title}
      schedule={t("claw.conversations.jobRun")}
      at={clawClock(day.at, zone, locale)}
      meta={
        count > 1 ? (
          <>
            {t("claw.jobs.ranTimes", { count: day.more ? `${count}+` : count })}
            {" · "}
            {outcome}
          </>
        ) : (
          outcome
        )
      }
      body={last.status !== "failed" && last.message ? last.message : undefined}
      onClick={count > 1 ? onHistory : thread ? () => openRun(thread, day.slug) : undefined}
    />
  );
}

function useLiveThreads() {
  const turn = useClawStore((state) => state.status?.turn);
  const current = useClawStore((state) => state.status?.thread_id ?? null);
  const approvals = useClawStore((state) => state.status?.approvals);
  return useMemo(() => {
    const working = turn?.active ? (turn.thread_id ?? current) : null;
    const open = (approvals ?? []).filter((approval) => approval.outcome === null);
    return {
      working: new Set(working ? [working] : []),
      waiting: new Set(open.map((approval) => approval.thread_id)),
    };
  }, [turn, current, approvals]);
}

export function ClawActivityPane({ filter }: { filter: TimelineFilter }): ReactElement {
  const t = useT();
  const locale = useLocale();
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  const { conversation, openConversation } = useClawView();
  const { jobs, days: jobDays } = useJobActivity();
  const { openRun } = useJobActions(() => undefined);
  const { current, items, failed, more, loadingMore, moreFailed, retry, setSentinel, forget } = useConversations();
  const live = useLiveThreads();
  const [deleting, setDeleting] = useState<ClawConversation | null>(null);
  const [history, setHistory] = useState<ClawJobDay | null>(null);
  const shown = conversation ?? current;
  const confirmDelete = () => {
    const target = deleting;
    setDeleting(null);
    if (!target) return;
    deleteClawConversation(target.thread_id).then(
      () => {
        forget(target.thread_id);
        if (conversation === target.thread_id) openConversation(null);
      },
      (error: unknown) =>
        toast.error(t("claw.conversations.deleteFailed"), {
          description: error instanceof Error ? error.message : String(error),
        }),
    );
  };
  if ((items === null && !failed) || jobDays === null) {
    return <Spinner className="mx-auto my-10 size-4" />;
  }
  // Only recent chats can be under way or waiting, so the rest are not fetched to look for one.
  const morePages = more && !failed && (filter.status === null || filter.status === "completed");
  const timeline = buildTimeline({
    chats: items ?? [],
    current,
    jobDays,
    moreChats: morePages,
    filter,
    live,
    zone,
    locale,
  });
  const row = (item: TimelineItem) => {
    if ("jobDay" in item) {
      return <JobDayRow key={item.key} day={item.jobDay} onHistory={() => setHistory(item.jobDay)} />;
    }
    const { chat } = item;
    const isCurrent = chat.thread_id === current;
    return (
      <Row
        key={item.key}
        active={chat.thread_id === shown}
        icon={<TopicIcon text={`${chat.title ?? ""} ${chat.opening ?? ""}`} fallback="💬" />}
        title={conversationTitle(chat) ?? t(isCurrent ? "claw.actions.new" : "shell.search.untitledChat")}
        at={clawClock(item.at, zone, locale)}
        meta={isCurrent ? <span className="text-primary">{t("claw.conversations.current")}</span> : undefined}
        onClick={() => openConversation(isCurrent ? null : chat.thread_id)}
        trailing={
          isCurrent ? null : (
            <button
              type="button"
              aria-label={t("claw.conversations.delete")}
              title={t("claw.conversations.delete")}
              onClick={() => setDeleting(chat)}
              data-claw-conversation-delete=""
              className="absolute inset-y-0 right-4 my-auto flex size-7 cursor-pointer items-center justify-center rounded-full text-muted-foreground opacity-0 transition hover:bg-background hover:text-destructive group-focus-within/row:opacity-100 group-hover/row:opacity-100 [@media(hover:none)]:opacity-100"
            >
              <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-3.5" />
            </button>
          )
        }
      />
    );
  };
  const historyTitle = history?.kind === "heartbeat" ? t("claw.jobs.heartbeat") : jobTitle(history?.slug ?? "");
  return (
    <>
      <div className="flex flex-col gap-4 pt-1 pb-6" data-claw-activity="">
        {jobs && !filter.hideScheduled && filter.status === null ? <Upcoming jobs={jobs} /> : null}
        {timeline.map((day) => (
          <Section key={day.key} title={day.near ? t(`library.chats.groups.${day.near}`) : day.label}>
            {day.items.map(row)}
          </Section>
        ))}
        {failed ? (
          <Empty>{t("claw.conversations.loadFailed")}</Empty>
        ) : timeline.length === 0 && !morePages ? (
          <Empty>{t("claw.panel.empty")}</Empty>
        ) : null}
      </div>
      {morePages && !moreFailed ? (
        <div ref={setSentinel} aria-hidden={true} className="flex justify-center">
          {loadingMore ? <Spinner className="my-3 size-4" /> : <span className="h-px" />}
        </div>
      ) : null}
      {morePages && moreFailed ? (
        <p className="flex items-center justify-center gap-2 px-5 py-3 text-ui-13 text-muted-foreground">
          {t("claw.conversations.loadFailed")}
          <button type="button" onClick={retry} className="cursor-pointer font-medium text-foreground hover:underline">
            {t("picker.retry")}
          </button>
        </p>
      ) : null}
      {history ? (
        <RunHistoryDialog slug={history.slug} title={historyTitle} openRun={openRun} onClose={() => setHistory(null)} />
      ) : null}
      <ConfirmDestructiveDialog
        open={deleting !== null}
        onOpenChange={(next) => (next ? undefined : setDeleting(null))}
        title={t("claw.conversations.delete")}
        description={t("claw.conversations.deleteBody", {
          when: deleting ? conversationWhen(deleting.created_at, t) : "",
        })}
        confirmLabel={t("common.delete")}
        onConfirm={confirmDelete}
      />
    </>
  );
}
