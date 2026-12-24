// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { listClawConversations } from "../api";
import { SEARCH_MAX, useConversationSearch } from "../conversation-search";
import { outcomeLabel, useWhen } from "../jobs/run-labels";
import { onClawEffect, useClawStore } from "../store";
import type { ClawConversation } from "../types";
import { type Task, type TaskFilter, type TaskState, allJobs, buildTasks, chatKey, chatState, runAt } from "./activity-tasks";
import { conversationTitle } from "./conversation-labels";
import { TaskMark } from "./task-mark";
import { oneLine } from "./task-steps";
import { TopicIcon } from "./topic-icon";
import { useClawView } from "./use-claw-view";
import { canReopen, showTask, useCompleteTask, useJobName, useJobs, useLiveThreads } from "./use-tasks";

function useConversations() {
  const current = useClawStore((state) => state.status?.thread_id ?? null);
  const [items, setItems] = useState<ClawConversation[] | null>(null);
  const [failed, setFailed] = useState(false);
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
  const refreshes = useRef(0);
  const refresh = useCallback(() => {
    const ticket = generation.current;
    const asked = ++refreshes.current;
    listClawConversations().then(
      (result) => {
        if (ticket !== generation.current || asked !== refreshes.current) return;
        const fresh = new Map(result.items.map((item) => [item.thread_id, item]));
        setItems((previous) => previous?.map((item) => fresh.get(item.thread_id) ?? item) ?? null);
      },
      () => undefined,
    );
  }, []);
  useEffect(() => onClawEffect((effect) => effect.kind === "turnFinished" && refresh()), [refresh]);
  // Also when a turn starts: the row of a new or completed chat must be up to date before the turn ends.
  const turnActive = useClawStore((state) => state.status?.turn.active ?? false);
  useEffect(() => {
    if (turnActive) refresh();
  }, [turnActive, refresh]);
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
  return {
    current,
    items,
    failed,
    more: nextPage !== null,
    loadingMore,
    moreFailed,
    retry: () => setMoreFailed(false),
    setSentinel,
    refresh,
  };
}

const FADE_END =
  "[mask-image:linear-gradient(to_right,#000_calc(100%-2.5rem),transparent)] rtl:[mask-image:linear-gradient(to_left,#000_calc(100%-2.5rem),transparent)]";

function Row({
  state,
  icon,
  title,
  meta,
  active,
  onOpen,
  onMark,
}: {
  state: TaskState;
  icon: ReactNode;
  title: string;
  meta: string;
  active: boolean;
  onOpen: () => void;
  onMark?: () => void;
}): ReactElement {
  const t = useT();
  const done = state === "done";
  const label = t(done ? "claw.task.reopen" : "claw.task.complete");
  const mark = <TaskMark kind={done ? "check" : state} />;
  return (
    <div
      className={cn(
        "relative mx-3 rounded-[10px] transition-colors hover:bg-nav-surface-hover",
        active && "bg-nav-surface-hover",
      )}
      data-claw-task-row={state}
    >
      <button
        type="button"
        onClick={onOpen}
        aria-current={active || undefined}
        className="flex w-full cursor-pointer flex-col gap-px rounded-[10px] py-2 pr-3 pl-9 text-left text-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        <span className="flex h-5 w-full min-w-0 items-center gap-1.5">
          {icon}
          <span className="truncate font-medium text-foreground">{title}</span>
        </span>
        <span className={cn("h-5 w-full overflow-hidden whitespace-nowrap text-muted-foreground/80", FADE_END)}>{meta}</span>
      </button>
      {onMark ? (
        <Tooltip disableHoverableContent={true}>
          <TooltipTrigger asChild={true}>
            <button
              type="button"
              aria-label={`${label}: ${title}`}
              onClick={onMark}
              className="group/mark absolute top-1 left-1 flex size-7 cursor-pointer items-center justify-center rounded-full focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              data-claw-task-mark=""
            >
              <span className="group-hover/mark:hidden group-focus-visible/mark:hidden">{mark}</span>
              <TaskMark kind={done ? "undo" : "check"} className="hidden group-hover/mark:flex group-focus-visible/mark:flex" />
            </button>
          </TooltipTrigger>
          <TooltipContent side="top" className="tooltip-compact">{label}</TooltipContent>
        </Tooltip>
      ) : (
        <span className="pointer-events-none absolute top-1 left-1 flex size-7 items-center justify-center">{mark}</span>
      )}
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }): ReactElement {
  return (
    <section>
      <h3 className="px-5 pt-2 pb-3 text-sm text-muted-foreground/80">{title}</h3>
      {children}
    </section>
  );
}

const SHOWN = 8;

function More({ onClick, children }: { onClick: () => void; children: ReactNode }): ReactElement {
  return (
    <button
      type="button"
      onClick={onClick}
      className="ml-12 block cursor-pointer py-1.5 text-left text-sm font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      data-claw-more=""
    >
      {children}
    </button>
  );
}

function Empty({ children }: { children: ReactNode }): ReactElement {
  return <p className="px-5 py-10 text-center text-ui-13 text-muted-foreground">{children}</p>;
}

function SearchBox({ query, onQuery }: { query: string; onQuery: (query: string) => void }): ReactElement {
  const t = useT();
  return (
    <div className="relative mx-5 mt-1 mb-3">
      <HugeiconsIcon
        icon={Search01Icon}
        strokeWidth={1.75}
        className="pointer-events-none absolute start-3.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
      />
      <Input
        value={query}
        maxLength={SEARCH_MAX}
        onChange={(event) => onQuery(event.target.value)}
        placeholder={t("common.search")}
        aria-label={t("common.search")}
        className="ps-10"
        data-claw-search=""
      />
    </div>
  );
}

export function ClawActivityPane({
  filter,
  query,
  onQuery,
}: { filter: TaskFilter; query: string; onQuery: (query: string) => void }): ReactElement {
  const t = useT();
  const when = useWhen();
  const nameOf = useJobName();
  const { conversation, openConversation, setPane } = useClawView();
  const { jobs, settled, reload: reloadJobs } = useJobs();
  const { current, items, failed, more, loadingMore, moreFailed, retry, setSentinel, refresh } = useConversations();
  const search = useConversationSearch(query);
  const { completeJob, completeChat } = useCompleteTask(() => {
    reloadJobs();
    refresh();
    search?.reload();
  });
  const live = useLiveThreads();
  const [all, setAll] = useState(false);
  if ((items === null && !failed) || !settled) {
    return <Spinner className="mx-auto my-10 size-4" />;
  }
  const morePages = more && !failed && (filter.status === null || filter.status === "earlier");
  const groups = buildTasks({
    chats: items ?? [],
    current,
    jobs: jobs ? allJobs(jobs) : [],
    moreChats: morePages,
    filter,
    live,
  });
  const meta = (task: Task): string => {
    const parts = (...rest: (string | false | null | undefined)[]) =>
      rest.filter(Boolean).join(" · ");
    if (task.chat) {
      if (task.state === "working") return t("claw.status.workingShort");
      if (task.state === "attention") return t("claw.panel.needsAttention");
      return parts(when(task.at), oneLine(task.chat.reply));
    }
    const { job } = task;
    const run = job.last_run;
    if (task.state === "working") return t("claw.jobs.outcome.running");
    const broken = job.enabled && job.model_problem && t("claw.jobs.modelMissing");
    if (!run) {
      return parts(broken, job.next_run_at !== null && `${t("scheduledTasks.columns.nextRun")} ${when(job.next_run_at)}`);
    }
    const told = run.status === "succeeded" ? oneLine(run.message) : "";
    const paused = !job.enabled && !job.completed && t("scheduledTasks.paused");
    return parts(broken, paused, when(runAt(run)), told || outcomeLabel(run, t, when));
  };
  const row = (task: Task) => {
    const { chat, job, state } = task;
    const done = state === "done";
    if (job) {
      return (
        <Row
          key={task.key}
          state={state}
          icon={
            <TopicIcon
              small={true}
              text={job.kind === "heartbeat" ? "" : `${job.slug} ${job.title}`}
              fallback={job.kind === "heartbeat" ? "💓" : "⚙️"}
            />
          }
          title={nameOf(job)}
          meta={meta(task)}
          active={false}
          onOpen={() => showTask(task.key)}
          onMark={!done || canReopen(job) ? () => completeJob(job, !done) : undefined}
        />
      );
    }
    const isCurrent = chat.thread_id === current;
    return (
      <Row
        key={task.key}
        state={state}
        icon={<TopicIcon small={true} text={`${chat.title ?? ""} ${chat.opening ?? ""}`} fallback="💬" />}
        title={conversationTitle(chat) ?? t(isCurrent ? "shell.navigation.newChat" : "shell.search.untitledChat")}
        meta={meta(task)}
        active={chat.thread_id === conversation}
        onOpen={() => {
          openConversation(isCurrent ? null : chat.thread_id);
          showTask(task.key);
        }}
        onMark={isCurrent && state !== "working" ? () => completeChat(chat, !done) : undefined}
      />
    );
  };
  const none = jobs?.jobs.length === 0;
  // A few chats are seen at a glance.
  const box = more || (items ?? []).length > SHOWN || query ? <SearchBox query={query} onQuery={onQuery} /> : null;
  if (search) {
    return (
      <>
        {box}
        <div className="pb-6" data-claw-search-results="">
          {search.items === null ? (
            <Spinner className="mx-auto my-10 size-4" />
          ) : search.failed && search.items.length === 0 ? (
            <Empty>{t("claw.conversations.loadFailed")}</Empty>
          ) : search.items.length === 0 ? (
            <Empty>{t("shell.search.noMatches")}</Empty>
          ) : (
            search.items.map((chat) => row({ key: chatKey(chat.thread_id), at: 0, state: chatState(chat, live), chat }))
          )}
          {search.more ? <More onClick={search.more}>{t("shell.navigation.showMore")}</More> : null}
        </div>
      </>
    );
  }
  const shown = groups.attention.length + groups.current.length + groups.earlier.length;
  return (
    <>
      {box}
      <div className="flex flex-col gap-5 pb-6" data-claw-activity="">
        {groups.attention.length > 0 ? (
          <Section title={t("claw.panel.needsAttention")}>{groups.attention.map(row)}</Section>
        ) : null}
        <div>
          {groups.current.length > 0 ? (
            <Section title={t("claw.panel.current")}>
              {(all ? groups.current : groups.current.slice(0, SHOWN)).map(row)}
            </Section>
          ) : null}
          {!all && groups.current.length > SHOWN ? (
            <More onClick={() => setAll(true)}>{t("shell.navigation.showMore")}</More>
          ) : null}
          {jobs && !filter.hideScheduled && filter.status === null ? (
            <div className="flex justify-center px-5 pt-1.5">
              <Button
                variant="ghost"
                className="rounded-full px-5 text-ui-14 font-medium text-foreground hover:bg-nav-surface-hover"
                onClick={() => {
                  if (none) useClawStore.setState({ newJobOpen: true });
                  setPane("jobs");
                }}
                data-claw-all-jobs=""
              >
                {t(none ? "claw.jobs.newJob" : "claw.panel.seeAllJobs")}
              </Button>
            </div>
          ) : null}
        </div>
        {groups.earlier.length > 0 ? (
          <Section title={t("claw.panel.earlier")}>{groups.earlier.map(row)}</Section>
        ) : null}
        {failed ? (
          <Empty>{t("claw.conversations.loadFailed")}</Empty>
        ) : shown === 0 && !morePages ? (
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
    </>
  );
}
