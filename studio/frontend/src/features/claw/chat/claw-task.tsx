// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Edit03Icon, MoreHorizontalIcon, ViewIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ReactElement, type ReactNode, Suspense, lazy, useCallback, useEffect, useState } from "react";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { HEADER_ICON_BUTTON } from "@/components/media-page-link";
import { DropdownMenu, DropdownMenuContent, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { ChevronLeftStandardIcon } from "@/lib/chevron-icons";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { PlayGlyph } from "@/lib/play-icon";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { clawJobAction, clawSentFileUrl, deleteClawConversation, deleteClawJob, getClawConversationProgress, getClawJobRuns } from "../api";
import { openClawFile } from "../file-download";
import { MENU, MenuRow, useJobActions } from "../jobs/job-item";
import { jobTitle } from "../jobs/job-name";
import { failureReason, outcomeLabel, useJobSchedule, useWhen } from "../jobs/run-labels";
import { useModelName } from "../pickers";
import { onClawEffect, useClawStore } from "../store";
import type { ClawChatStep, ClawConversation, ClawJob, ClawRun } from "../types";
import { HEARTBEAT, allJobs, runAt } from "./activity-tasks";
import { conversationTitle } from "./conversation-labels";
import { type ReplyStep, replyStep } from "./reply-steps";
import { showLastMessage, showMessage, uncoverChat } from "./show-message";
import { stepLabel } from "./step-icon";
import { TaskMark, type TaskMarkKind } from "./task-mark";
import { headline, oneLine, runSteps, shorten } from "./task-steps";
import { TopicIcon } from "./topic-icon";
import { useClawView } from "./use-claw-view";
import { canReopen, showTask, useCompleteTask, useJobName, useJobs, useLiveThreads } from "./use-tasks";

const ClawJobDialog = lazy(() =>
  import("../jobs/claw-job-dialog").then((module) => ({ default: module.ClawJobDialog })),
);

interface Step {
  key: string;
  mark: TaskMarkKind;
  title: string;
  detail?: string;
  files?: ClawChatStep["files"];
  active?: boolean;
  onOpen?: () => void;
}

const LATEST = 5;
const BUTTON = "size-[calc(34px*var(--ui-space-scale,1))]! rounded-full";

function StepRow({ step: { mark, title, detail, files, active, onOpen }, last }: { step: Step; last: boolean }): ReactElement {
  const t = useT();
  const text = (
    <>
      <span className="text-sm font-medium leading-5 text-foreground [overflow-wrap:anywhere]">{title}</span>
      {detail ? <span className="line-clamp-3 text-ui-13 leading-snug text-muted-foreground/80 [overflow-wrap:anywhere]">{detail}</span> : null}
    </>
  );
  return (
    <li className={cn("relative pl-7", !last && "pb-3")} data-claw-step={mark}>
      <TaskMark kind={mark} className="absolute top-0.75 left-0" />
      {last ? null : <span aria-hidden={true} className="absolute top-5.75 bottom-1.25 left-1.5 w-0.5 rounded-full bg-border" />}
      {onOpen ? (
        <button
          type="button"
          onClick={onOpen}
          aria-current={active || undefined}
          className={cn(
            "-mx-2.5 -my-1.5 flex w-[calc(100%+1.25rem*var(--ui-space-scale,1))] cursor-pointer flex-col gap-0.5 rounded-[10px] px-2.5 py-1.5 text-left transition-colors hover:bg-nav-surface-hover focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
            active && "bg-nav-surface-hover",
          )}
          data-claw-step-open=""
        >
          {text}
        </button>
      ) : (
        <span className="flex flex-col gap-0.5">{text}</span>
      )}
      {files?.map((file) => (
        <button
          key={file.id}
          type="button"
          onClick={() => void openClawFile(clawSentFileUrl(file.id, file.name), file.name, file.mime ?? undefined)}
          title={t("claw.message.open", { name: file.name })}
          className="mt-2 mr-3 max-w-full cursor-pointer truncate text-ui-13 text-foreground underline decoration-border underline-offset-4 hover:decoration-foreground"
        >
          {file.name}
        </button>
      ))}
    </li>
  );
}

function Steps({ first, steps }: { first: Step; steps: Step[] }): ReactElement {
  const t = useT();
  const [all, setAll] = useState(false);
  const earlier = all ? 0 : Math.max(0, steps.length - LATEST);
  const shown = steps.slice(earlier);
  return (
    <ol className="flex flex-col" data-claw-progress="">
      <StepRow step={first} last={shown.length === 0} />
      {earlier > 1 ? (
        <li className="relative pb-3 pl-7">
          <span aria-hidden={true} className="absolute top-1.5 left-0.75 size-2 rounded-full bg-muted-foreground/70" />
          <span aria-hidden={true} className="absolute top-5.75 bottom-1.25 left-1.5 w-0.5 rounded-full bg-border" />
          <button
            type="button"
            onClick={() => setAll(true)}
            className="block cursor-pointer text-sm leading-5 text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            data-claw-earlier=""
          >
            {t("claw.task.earlier")}
          </button>
        </li>
      ) : null}
      {(earlier === 1 ? steps : shown).map((step, index, list) => (
        <StepRow key={step.key} step={step} last={index === list.length - 1} />
      ))}
    </ol>
  );
}

function Page({
  icon,
  title,
  about,
  menu,
  toggle,
  notice,
  children,
}: {
  icon: ReactNode;
  title: string;
  about: string;
  menu: ReactNode;
  toggle: ReactNode;
  notice: ReactNode;
  children: ReactNode;
}): ReactElement {
  const t = useT();
  const more = t("scheduledTasks.options");
  const back = `${t("browser.back")}: ${t("claw.panel.activity")}`;
  const glyph = (glyphIcon: IconSvgElement, strokeWidth: number) => (
    <HugeiconsIcon icon={glyphIcon} strokeWidth={strokeWidth} className="size-icon rtl:rotate-180" />
  );
  return (
    <>
      <div
        className={cn(
          "flex shrink-0 items-start justify-between pl-[calc(0.75rem*var(--ui-space-scale,1))] [&>*]:flex [&>*]:h-[var(--studio-chat-control-height,34px)] [&>*]:items-center",
          toggle
            ? "h-[var(--studio-chat-header-height,48px)] pt-[var(--studio-chat-header-padding-top,11px)] pr-[calc(var(--thread-scrollbar-gutter,10px)+0.5rem*var(--ui-space-scale,1)+var(--studio-chat-header-right-inset,var(--studio-window-control-inset,0px)))]"
            : "h-12 pt-3 pr-3",
        )}
      >
        <span>
          <button
            type="button"
            onClick={() => showTask(null)}
            aria-label={back}
            title={back}
            className={cn(HEADER_ICON_BUTTON, BUTTON, "justify-center")}
            data-claw-task-back=""
          >
            {glyph(ChevronLeftStandardIcon, 2)}
          </button>
        </span>
        <span className="gap-1">
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <button
                type="button"
                aria-label={`${title}: ${more}`}
                title={more}
                className={cn(HEADER_ICON_BUTTON, BUTTON, "aria-expanded:bg-nav-surface-hover")}
                data-claw-task-menu=""
              >
                {glyph(MoreHorizontalIcon, 2.25)}
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className={cn(MENU, "w-52")}>
              {menu}
            </DropdownMenuContent>
          </DropdownMenu>
          {toggle}
        </span>
      </div>
      {notice}
      <div className="flex min-h-0 flex-1 flex-col overflow-y-auto px-4 pt-3 pb-8" data-claw-panel-scroll="">
        <h2 className="flex items-start gap-1.5 text-sm font-medium leading-5 text-foreground">
          <span className="flex h-5 items-center">{icon}</span>
          <span className="min-w-0 [overflow-wrap:anywhere]">{title}</span>
        </h2>
        <p className="mt-1.5 line-clamp-4 text-sm leading-5 text-muted-foreground/80 [overflow-wrap:anywhere]">{about}</p>
        <hr className="my-6 border-border" />
        <h3 className="mb-4 text-sm font-medium text-foreground">{t("claw.task.progress")}</h3>
        {children}
      </div>
    </>
  );
}

type PageProps = { toggle: ReactNode; notice: ReactNode };

type Due = Parameters<typeof onClawEffect>[0] extends (...args: infer Args) => void ? (...args: Args) => boolean : never;

const runsChanged: Due = (effect) => effect.kind === "jobsChanged";
// A turn says the history changed on each of its steps; only a saved message shows here.
const chatChanged: Due = (effect, event) =>
  effect.kind === "turnFinished" ||
  effect.kind === "delivery" ||
  (effect.kind === "historyUpdated" && (!event || event.type === "inbound_saved"));

function useFresh<T>(load: () => Promise<T>, due: Due): { data: T | null; failed: boolean; reload: () => void } {
  const [data, setData] = useState<T | null>(null);
  const [failed, setFailed] = useState(false);
  const reload = useCallback(() => {
    load().then(
      (next) => {
        setData(next);
        setFailed(false);
      },
      () => setFailed(true),
    );
  }, [load]);
  useEffect(() => {
    reload();
    return onClawEffect((effect, event) => {
      if (due(effect, event)) reload();
    });
  }, [reload, due]);
  return { data, failed, reload };
}

function JobPage({ slug, toggle, notice }: PageProps & { slug: string }): ReactElement {
  const t = useT();
  const when = useWhen();
  const schedule = useJobSchedule();
  const nameOf = useJobName();
  const { setPane, conversation } = useClawView();
  const { jobs, settled, reload: reloadJobs } = useJobs();
  const load = useCallback(() => getClawJobRuns(slug), [slug]);
  const { data, failed, reload: reloadRuns } = useFresh(load, runsChanged);
  const reload = () => {
    reloadJobs();
    reloadRuns();
  };
  const { act, openRun } = useJobActions(reload);
  const { completeJob } = useCompleteTask(reload);
  const [editing, setEditing] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const job = jobs ? allJobs(jobs).find((one) => one.slug === slug) : undefined;
  const ownModel = useModelName(job?.model);
  const gone = settled && jobs !== null && !job;
  useEffect(() => {
    if (gone) showTask(null);
  }, [gone]);
  if (!job || (!data && !failed)) return <Loading />;
  const beat = slug === HEARTBEAT;
  const title = nameOf(job);
  const runs = data?.runs ?? [];
  const run = () => act(() => clawJobAction(slug, "run"));
  const open = (thread: string) => {
    uncoverChat();
    if (thread === conversation) showLastMessage();
    else openRun(thread, slug);
  };
  const edit = () => (beat ? setPane("jobs") : setEditing(true));
  const step = ({ run: one, count }: { run: ClawRun; count: number }): Step => {
    const at = when(runAt(one));
    const base = {
      key: one.id,
      active: one.thread_id !== null && one.thread_id === conversation,
      onOpen: one.thread_id ? () => open(one.thread_id as string) : undefined,
    };
    const dots = (...parts: string[]) => parts.filter(Boolean).join(" · ");
    if (one.status === "failed") {
      return { ...base, mark: "attention", title: t("claw.jobs.failed"), detail: dots(at, failureReason(one, t)) };
    }
    if (one.status === "running") return { ...base, mark: "working", title: t("claw.jobs.outcome.running"), detail: at };
    if (one.status === "queued") return { ...base, mark: "open", title: outcomeLabel(one, t, when) };
    if (one.outcome === "finding" && one.message) {
      const told = headline(one.message);
      return { ...base, mark: "done", title: told.title, detail: dots(at, told.rest) };
    }
    return {
      ...base,
      mark: "done",
      title: outcomeLabel(one, t, when),
      detail: dots(at, count > 1 ? t("claw.jobs.ranTimes", { count }) : ""),
    };
  };
  const last = job.last_run;
  const about = [
    schedule(job.spec),
    job.model_problem ? t("claw.jobs.modelMissing") : ownModel,
    !job.enabled && !job.completed ? t("scheduledTasks.paused") : "",
    last ? when(runAt(last)) : job.next_run_at ? `${t("scheduledTasks.columns.nextRun")} ${when(job.next_run_at)}` : "",
    last ? oneLine(last.message) || outcomeLabel(last, t, when) : "",
  ];
  const created: Step = {
    key: "created",
    mark: "done",
    title: t("claw.task.created"),
    detail: job.created_at ? when(job.created_at) : undefined,
    onOpen: edit,
  };
  return (
    <>
      <Page
        icon={<TopicIcon small={true} text={beat ? "" : `${job.slug} ${job.title}`} fallback={beat ? "💓" : "⚙️"} />}
        title={title}
        about={about.filter(Boolean).join(" · ")}
        toggle={toggle}
        notice={notice}
        menu={
          <>
            {job.running ? (
              <MenuRow icon={ViewIcon} label={t("claw.jobs.openLive")} onSelect={() => openRun(job.running?.thread_id as string, slug)} />
            ) : (
              <MenuRow icon={PlayGlyph} label={t("claw.jobs.run")} onSelect={run} />
            )}
            <MenuRow icon={Edit03Icon} label={t("scheduledTasks.edit")} onSelect={edit} />
            {canReopen(job) ? (
              <MenuRow
                icon={Tick02Icon}
                label={t(job.completed ? "claw.task.reopen" : "claw.task.complete")}
                onSelect={() => completeJob(job, !job.completed)}
              />
            ) : null}
            {beat ? null : (
              <>
                <DropdownMenuSeparator />
                <MenuRow icon={TrashIcon} label={t("claw.jobs.delete")} onSelect={() => setDeleting(true)} danger={true} />
              </>
            )}
          </>
        }
      >
        <Steps first={created} steps={runSteps(runs).map(step)} />
      </Page>
      {editing ? (
        <Suspense fallback={null}>
          <ClawJobDialog job={job as ClawJob} onClose={() => setEditing(false)} onSaved={reload} onRetry={run} />
        </Suspense>
      ) : null}
      <ConfirmDestructiveDialog
        open={deleting}
        onOpenChange={setDeleting}
        title={t("claw.jobs.deleteConfirm", { name: title })}
        description={t("claw.jobs.deleteBody")}
        confirmLabel={t("claw.jobs.delete")}
        onConfirm={() => act(() => deleteClawJob(slug))}
      />
    </>
  );
}

function ChatPage({ threadId, toggle, notice }: PageProps & { threadId: string }): ReactElement {
  const t = useT();
  const when = useWhen();
  const live = useLiveThreads();
  const { openConversation } = useClawView();
  const current = useClawStore((state) => state.status?.thread_id ?? null) === threadId;
  const load = useCallback(() => getClawConversationProgress(threadId), [threadId]);
  const { data, failed, reload } = useFresh(load, chatChanged);
  const { act } = useJobActions(() => {
    showTask(null);
    openConversation(null);
  });
  const { completeChat } = useCompleteTask(reload);
  const [deleting, setDeleting] = useState(false);
  useEffect(() => {
    if (failed && !data) showTask(null);
  }, [failed, data]);
  if (!data) return <Loading />;
  const chat: ClawConversation = data;
  const working = live.working.has(threadId);
  const step = (one: ClawChatStep, index: number): Step => {
    const onOpen = () => showMessage(one.id);
    const reply = oneLine(one.reply);
    if (one.job) {
      const kind = one.job_kind;
      const known = kind === "heartbeat" || kind === "training" || kind === "research";
      return { key: one.id, mark: one.failed ? "attention" : "done", title: known ? t(`claw.delivery.${kind}`) : jobTitle(one.job), detail: reply, onOpen };
    }
    const tools: ReplyStep[] = one.tools.map(replyStep).filter((found) => found !== null);
    const used = [...new Set(tools.map((tool) => stepLabel(tool, t)).filter(Boolean))].join(", ");
    const busy = working && index === data.steps.length - 1;
    const asked = shorten(one.ask);
    return {
      key: one.id,
      mark: busy ? "working" : one.reply || one.files.length ? "done" : "open",
      title: asked || headline(one.reply).title || t("claw.panel.files"),
      detail: busy ? t("claw.status.workingShort") : [used, reply].filter(Boolean).join(" · "),
      files: one.files,
      onOpen,
    };
  };
  const title = conversationTitle(chat) ?? t(current ? "shell.navigation.newChat" : "shell.search.untitledChat");
  return (
    <>
      <Page
        icon={<TopicIcon small={true} text={`${chat.title ?? ""} ${chat.opening ?? ""}`} fallback="💬" />}
        title={title}
        about={[when(chat.created_at), oneLine(chat.reply)].filter(Boolean).join(" · ")}
        toggle={toggle}
        notice={notice}
        menu={
          current ? (
            <MenuRow
              icon={Tick02Icon}
              label={t(chat.done ? "claw.task.reopen" : "claw.task.complete")}
              onSelect={() => completeChat(chat, !chat.done)}
            />
          ) : (
            <MenuRow icon={TrashIcon} label={t("claw.conversations.delete")} onSelect={() => setDeleting(true)} danger={true} />
          )
        }
      >
        <Steps
          first={{
            key: "started",
            mark: "done",
            title: t("claw.task.started"),
            detail: when(chat.created_at),
            onOpen: data.steps.length ? () => showMessage(data.steps[0].id) : undefined,
          }}
          steps={data.steps.map(step)}
        />
      </Page>
      <ConfirmDestructiveDialog
        open={deleting}
        onOpenChange={setDeleting}
        title={t("claw.conversations.delete")}
        description={t("claw.conversations.deleteBody", { when: when(chat.created_at) })}
        confirmLabel={t("common.delete")}
        onConfirm={() => act(() => deleteClawConversation(threadId))}
      />
    </>
  );
}

function Loading(): ReactElement {
  return <Spinner className="mx-auto my-20 size-4" />;
}

export function ClawTaskPage({ task, ...props }: PageProps & { task: string }): ReactElement {
  const id = task.slice(task.indexOf(":") + 1);
  return task.startsWith("job:") ? <JobPage slug={id} {...props} /> : <ChatPage threadId={id} {...props} />;
}
