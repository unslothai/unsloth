// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { findChatOutputTarget } from "@/components/assistant-ui/chat-output-target";
import { engineFindsSkippedContent } from "@/components/assistant-ui/math-block-containment";
import { requestJumpToMessage } from "@/components/assistant-ui/message-jump";
import { CodeSourceView } from "@/components/code-source-view";
import { DiffView } from "@/components/diff-view";
import { Spinner } from "@/components/ui/spinner";
import { useBrowserStore } from "@/features/browser";
import { KIND_ICONS as FILE_ICONS } from "@/features/library";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { CursorInWindowIcon } from "@/lib/browser-use-icon";
import {
  ChevronDownStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { titleWhenCut } from "@/lib/title-when-cut";
import { cn } from "@/lib/utils";
import { useAui, useAuiState } from "@assistant-ui/react";
import {
  Alert02Icon,
  Brain03Icon,
  BubbleChatIcon,
  Clock01Icon,
  CodeIcon,
  ComputerTerminal01Icon,
  Edit03Icon,
  HelpCircleIcon,
  InternetIcon,
  LibrariesIcon,
  Scroll01Icon,
  Telescope02Icon,
  ViewIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type ReactNode,
  memo,
  startTransition,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { create } from "zustand";
import { useShallow } from "zustand/react/shallow";
import { cancelResearchRun } from "../api/research-api";
import {
  backgroundHandoffOutput,
  stopBackgroundTask,
  useBackgroundTask,
} from "../background-tasks";
import {
  type ActivityGroup,
  type ActivityKind,
  type ActivityState,
  type ActivityTranslate,
  type ToolActivity,
  type ToolDetail,
  arrangeActivity,
  chatToolActivity,
  chunkFromOldest,
  clip,
  describeActivity,
  describeGroup,
  groupActivity,
  researchState,
  sameGroups,
  taskActivityState,
  tasksWithoutCall,
  toolDetail,
  withoutResearchCall,
} from "../lib/activity";
import { stableList } from "../lib/stable-list";
import type { TaskItem } from "../lib/task-list";
import { useChatActive } from "../runtime-provider";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useResearchRunStore } from "../stores/research-run-store";
import { RowAction } from "./edits";
import { stopSideChats, useSideChatRunning } from "./side-chat";
import {
  type ChatTask,
  StopTask,
  TaskTime,
  rereadChatTasks,
  stopTask,
  useChatTasks,
  useChatTasksPoll,
  useChatTasksThread,
} from "./task-controls";
import { PlanSection, useTaskList, useTaskListRunning } from "./task-list";

export type ActivityEntry = Pick<
  ToolActivity,
  "id" | "kind" | "subject" | "path" | "action" | "files" | "delta" | "task" | "state"
> & {
  tool?: string;
  text?: string;
  since?: number;
  /** Seconds. A call has it only while this page saw it run. */
  took?: number;
  stop?: () => Promise<unknown>;
  open?: () => void;
  detail?: () => ToolDetail | null;
};
type Item = ActivityEntry;

const useToolActivityStore = create<{ items: ToolActivity[] }>(() => ({
  items: [],
}));
const useClearedStore = create<{
  cleared: Record<string, ReadonlySet<string>>;
  unfolded: Record<string, boolean>;
}>(() => ({ cleared: {}, unfolded: {} }));
const NONE: ReadonlySet<string> = new Set();

// Not in the rows: a finished step moves to another list and remounts.
const useOpenStore = create<{ open: Record<string, boolean> }>(() => ({
  open: {},
}));
const setOpen = (id: string, open: boolean) =>
  useOpenStore.setState((state) => ({ open: { ...state.open, [id]: open } }));
const useAnyOpen = (items: readonly { id: string }[]) =>
  useOpenStore((state) => items.some(({ id }) => state.open[id]));

export function useToolsRunning(): boolean {
  const tasks = useChatTasks();
  const calls = useToolActivityStore((state) =>
    state.items.some((item) => item.state === "running"),
  );
  return calls || tasks.some((task) => task.state === "running");
}

function useActivityTranslate(): ActivityTranslate {
  const t = useT();
  return useCallback(
    (key, values) => t(`chatExtras.activity.${key}` as TranslationKey, values),
    [t],
  );
}

export function useHasToolActivity(): boolean {
  return useToolActivityStore((state) => state.items.length > 0);
}

let readPart: (messageId: string, part: number) => unknown = () => null;

const firstSeen = new Map<string, number>();
const tookSeconds = new Map<string, number>();

export function ActivityBridge() {
  const aui = useAui();
  const [stable] = useState(() => stableList<ToolActivity>());
  const calls = useAuiState(({ thread }) => {
    const live = thread.isRunning ? thread.messages.at(-1) : undefined;
    return stable(chatToolActivity(thread.messages, live));
  });
  // Compare keeps this runtime mounted, hidden.
  const shown = useChatActive();
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  useChatTasksPoll(
    shown && calls.length > 0 ? (threadId ?? null) : null,
    calls.flatMap(({ task }) => task ?? []).join(),
  );
  useEffect(() => {
    const items = shown ? [...calls] : [];
    const running = new Set(
      items.filter((item) => item.state === "running").map((item) => item.id),
    );
    for (const [id, since] of firstSeen) {
      if (running.has(id)) continue;
      if (items.some((item) => item.id === id))
        tookSeconds.set(id, (Date.now() - since) / 1000);
      firstSeen.delete(id);
    }
    for (const id of running)
      if (!firstSeen.has(id)) firstSeen.set(id, Date.now());
    useToolActivityStore.setState({ items });
  }, [calls, shown]);
  useEffect(() => {
    if (!shown) return;
    const read = (messageId: string, part: number) =>
      aui
        .thread()
        .getState()
        .messages.find((message) => message.id === messageId)?.content[part];
    readPart = read;
    return () => {
      if (readPart === read) readPart = () => null;
    };
  }, [aui, shown]);
  useEffect(() => () => useToolActivityStore.setState({ items: [] }), []);
  return null;
}

const KIND_ICONS: Partial<Record<ActivityKind, IconSvgElement>> = {
  search: InternetIcon,
  read: InternetIcon,
  browse: InternetIcon,
  browser: CursorInWindowIcon,
  edit: Edit03Icon,
  create: FILE_ICONS.document,
  python: CodeIcon,
  terminal: ComputerTerminal01Icon,
  image: FILE_ICONS.image,
  video: FILE_ICONS.video,
  canvas: FILE_ICONS.web,
  look: ViewIcon,
  docs: LibrariesIcon,
  research: Telescope02Icon,
  skill: Scroll01Icon,
  remember: Brain03Icon,
  forget: Brain03Icon,
  ask: HelpCircleIcon,
  background: Clock01Icon,
};

const HOVER_ACTION =
  "hidden shrink-0 group-focus-within/row:flex group-hover/row:flex [@media(any-pointer:coarse)]:flex";
const CARD =
  "rounded-[calc(11px*var(--ui-space-scale,1))] bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)]";
const ROW =
  "group/row relative flex h-[calc(42px*var(--ui-space-scale,1))] items-center gap-2 rounded-[inherit] pe-3.5";
const ROW_BUTTON =
  "flex h-full min-w-0 flex-1 cursor-pointer items-center gap-1.5 rounded-[inherit] ps-3.5 text-start focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none";
const MONO =
  "font-mono text-ui-12p5 leading-5 whitespace-pre-wrap [overflow-wrap:anywhere] text-muted-foreground select-text";

function RowText({ text, state, open }: { text: string; state: ActivityState; open?: boolean }) {
  return (
    <>
      {state === "failed" ? (
        <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="size-4 shrink-0 text-destructive" />
      ) : null}
      <span
        dir="auto"
        className={cn(
          "min-w-0 truncate text-left text-ui-14",
          state === "failed" && "text-destructive",
          state === "stopped" && "text-muted-foreground",
        )}
      >
        {text}
      </span>
      {open === undefined ? null : (
        <HugeiconsIcon
          icon={open ? ChevronDownStandardIcon : ChevronRightStandardIcon}
          strokeWidth={1.75}
          className="size-3.5 shrink-0 text-muted-foreground rtl:-scale-x-100"
        />
      )}
    </>
  );
}

function Output({ text }: { text: string }) {
  const pane = useRef<HTMLPreElement>(null);
  const atEnd = useRef(true);
  // biome-ignore lint/correctness/useExhaustiveDependencies: new output keeps the end in view
  useLayoutEffect(() => {
    const { current } = pane;
    if (current && atEnd.current) current.scrollTop = current.scrollHeight;
  }, [text]);
  return (
    <pre
      ref={pane}
      onScroll={({ currentTarget }) => {
        const { scrollHeight, scrollTop, clientHeight } = currentTarget;
        atEnd.current = scrollHeight - scrollTop - clientHeight < 40;
      }}
      className={cn("max-h-60 overflow-auto", MONO)}
    >
      {text}
    </pre>
  );
}

function DetailBody({ item, detail }: { item: Item; detail: ToolDetail }) {
  const t = useT();
  const { input, output } = detail;
  const receipt =
    (item.kind === "edit" || item.kind === "create") &&
    item.state === "done" &&
    /^@@ /m.test(output);
  if (receipt)
    return (
      <div dir="ltr" data-activity-detail="" className="max-h-80 overflow-auto pb-2">
        <DiffView diff={output} name={item.subject} wrap={true} className="py-0" />
      </div>
    );
  return (
    <div dir="ltr" data-activity-detail="" className="flex flex-col gap-2.5 px-3.5 pb-3.5">
      {input?.language === "bash" ? (
        <pre className={cn("max-h-60 overflow-auto", MONO)}>$ {input.text}</pre>
      ) : input ? (
        <div className="max-h-60 overflow-auto">
          <CodeSourceView
            code={input.text}
            language={input.language}
            className="h-auto overflow-visible [&_[data-streamdown=code-block-header]]:hidden"
          />
        </div>
      ) : null}
      <div className="border-t border-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] pt-2.5">
        {output ? (
          <Output text={output} />
        ) : (
          <p dir="auto" className="text-ui-13 text-muted-foreground">
            {t(item.state === "running" ? "browser.surfaces.noOutputYet" : "browser.surfaces.noOutput")}
          </p>
        )}
      </div>
    </div>
  );
}

const DETAIL_REFRESH_MS = 1000;

function CallDetail({ item }: { item: Item }) {
  const [detail, setDetail] = useState(() => item.detail?.() ?? null);
  useEffect(() => {
    const read = () => setDetail(item.detail?.() ?? null);
    read();
    if (item.state !== "running") return;
    const timer = window.setInterval(read, DETAIL_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [item]);
  return detail ? <DetailBody item={item} detail={detail} /> : null;
}

const TASK_LINES = 200;

function TaskDetail({ item, label }: { item: Item; label: string }) {
  const threadId = useChatTasksThread();
  const { lookup } = useBackgroundTask(threadId, label, TASK_LINES);
  const call = item.detail?.() ?? null;
  const task = lookup.status === "ready" ? lookup.task : null;
  return (
    <DetailBody
      item={item}
      detail={{
        input: call?.input ?? null,
        output: task ? task.tail || task.note : backgroundHandoffOutput(call?.output ?? ""),
      }}
    />
  );
}

const Row = memo(function Row({
  item,
  tr,
  inGroup = false,
}: { item: Item; tr: ActivityTranslate; inGroup?: boolean }) {
  const t = useT();
  const open = useOpenStore((state) => state.open[item.id] ?? false);
  const text = item.text ?? describeActivity(item, tr);
  const expandable = Boolean(item.detail);
  const running = item.state === "running";
  return (
    <li className={inGroup ? undefined : CARD} data-activity-row={item.state}>
      <div className={cn(ROW, inGroup && "h-[calc(34px*var(--ui-space-scale,1))]")}>
        <button
          type="button"
          aria-expanded={expandable ? open : undefined}
          onClick={expandable ? () => setOpen(item.id, !open) : item.open}
          onMouseEnter={titleWhenCut(text)}
          className={ROW_BUTTON}
        >
          <RowText text={text} state={item.state} open={expandable ? open : undefined} />
        </button>
        {expandable && item.open ? (
          <div className={HOVER_ACTION}>
            <RowAction
              icon={BubbleChatIcon}
              label={t("chatExtras.edits.showInChat")}
              onClick={item.open}
            />
          </div>
        ) : null}
        <TaskTime
          since={running ? item.since : undefined}
          took={item.took}
          className="text-ui-13"
        />
        {running && item.stop ? (
          <span className="-me-1.5 flex">
            <StopTask item={item} name={text} />
          </span>
        ) : running ? (
          <Spinner className="size-3.5 shrink-0" />
        ) : null}
      </div>
      {open && item.task ? (
        <TaskDetail item={item} label={item.task} />
      ) : open ? (
        <CallDetail item={item} />
      ) : null}
    </li>
  );
});

function GroupRow({
  id,
  items,
  tr,
  locale,
}: {
  id: string;
  items: Item[];
  tr: ActivityTranslate;
  locale: string;
}) {
  const key = `group:${id}`;
  const stepOpen = useAnyOpen(items);
  const open = useOpenStore((state) => state.open[key]) ?? stepOpen;
  const text = describeGroup(items, tr, locale);
  return (
    <li className={CARD}>
      <div className={ROW}>
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen(key, !open)}
          onMouseEnter={titleWhenCut(text)}
          className={ROW_BUTTON}
        >
          <RowText text={text} state="done" open={open} />
        </button>
      </div>
      {open ? (
        <ul className="flex flex-col border-t border-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] py-1">
          {items.map((item) => (
            <Row key={item.id} item={item} tr={tr} inGroup={true} />
          ))}
        </ul>
      ) : null}
    </li>
  );
}

type ChunkProps = { groups: readonly ActivityGroup<Item>[]; tr: ActivityTranslate; locale: string };

const CHUNK_ROWS = 20;
const FIRST_CHUNKS = 3;
const CARD_HEIGHT = "50px * var(--ui-space-scale, 1)";
// WebKit before Safari 26 cannot find text in a skipped chunk.
const SKIP_FAR_CHUNKS = engineFindsSkippedContent();

const sameChunk = (a: ChunkProps, b: ChunkProps) =>
  a.tr === b.tr && a.locale === b.locale && sameGroups(a.groups, b.groups);

const FinishedChunk = memo(function FinishedChunk({ groups, tr, locale }: ChunkProps) {
  return (
    <div
      role="none"
      className="flex flex-col gap-2"
      style={
        SKIP_FAR_CHUNKS
          ? {
              contentVisibility: "auto",
              containIntrinsicBlockSize: `auto calc(${groups.length} * ${CARD_HEIGHT})`,
            }
          : undefined
      }
    >
      {groups.map(({ id, items }) =>
        items.length > 1 ? (
          <GroupRow key={id} id={id} items={items} tr={tr} locale={locale} />
        ) : (
          <Row key={id} item={items[0] as Item} tr={tr} />
        ),
      )}
    </div>
  );
}, sameChunk);

function FinishedList({ groups, tr, locale }: ChunkProps) {
  const [all, setAll] = useState(false);
  useEffect(() => startTransition(() => setAll(true)), []);
  const chunks = chunkFromOldest(groups, CHUNK_ROWS);
  return (
    <ul className="flex flex-col gap-2">
      {(all ? chunks : chunks.slice(0, FIRST_CHUNKS)).map((chunk, at) => (
        <FinishedChunk key={chunks.length - at} groups={chunk} tr={tr} locale={locale} />
      ))}
    </ul>
  );
}

const itemsOf = new WeakMap<ToolActivity, Item>();

// One item per call, so a row whose call did not change is not drawn again.
function toolItem(tool: ToolActivity): Item {
  let item = itemsOf.get(tool);
  if (!item) {
    item = {
      ...tool,
      since: firstSeen.get(tool.id),
      took: tookSeconds.get(tool.id),
      open: () =>
        requestJumpToMessage(tool.messageId, (message) =>
          findChatOutputTarget(message, {
            partIndex: tool.part,
            toolCallId: tool.callId,
            edited: true,
          }),
        ),
      detail: () => toolDetail(readPart(tool.messageId, tool.part)),
    };
    itemsOf.set(tool, item);
  }
  return item;
}

const itemsOfTask = new WeakMap<ChatTask, Item>();

function taskItem(task: ChatTask, call?: ToolActivity): Item {
  let item = itemsOfTask.get(task);
  if (!item) {
    const python = task.kind === "python";
    const state = taskActivityState(task);
    const named = !python && (state === "running" || state === "done");
    item = {
      id: `task:${task.id}`,
      kind: python ? "python" : "terminal",
      subject: python ? "" : clip(task.command, 60),
      detail: () => ({
        input: { text: task.command, language: python ? "python" : "bash" },
        output: "",
      }),
      ...(call && toolItem(call)),
      task: task.label,
      state,
      ...(named && { text: clip(task.command, 160) }),
      since: task.since,
      took: task.elapsedS,
      stop: () => stopBackgroundTask(task.id).then(rereadChatTasks),
    };
    itemsOfTask.set(task, item);
  }
  return item;
}

function useActivityItems(chat: string): Item[] {
  const t = useT();
  const tools = useToolActivityStore((state) => state.items);
  const tasks = useChatTasks();
  const threadId = useChatRuntimeStore((state) => state.activeThreadId);
  const runId = useResearchRunStore((state) =>
    threadId ? state.latestRunByThreadId[threadId] : undefined,
  );
  const run = useResearchRunStore(
    useShallow((state) => {
      const found = runId ? state.sessions[runId]?.run : undefined;
      return {
        status: found?.status,
        title: found?.plan?.title,
        messageId: found?.assistantMessageId,
        attempt: found?.retryCount,
        startedAt: found?.startedAt ?? found?.createdAt,
        completedAt: found?.completedAt,
      };
    }),
  );
  const sideRunning = useSideChatRunning(chat);
  return useMemo(() => {
    const calls = run.status ? withoutResearchCall(tools, run.messageId) : tools;
    const items = calls.map((call) => {
      const task = call.task && tasks.find(({ label }) => label === call.task);
      return task ? taskItem(task, call) : toolItem(call);
    });
    for (const task of tasksWithoutCall(tasks, calls)) items.push(taskItem(task));
    if (runId && run.status) {
      const { startedAt, completedAt } = run;
      items.push({
        id: `research:${runId}`,
        state: researchState(run.status),
        kind: "research",
        subject: run.title ?? t("browser.surfaces.research"),
        since: startedAt,
        took: startedAt && completedAt ? (completedAt - startedAt) / 1000 : undefined,
        stop: () => cancelResearchRun(runId, run.attempt),
        open: () =>
          useBrowserStore
            .getState()
            .openSurface({ surface: "research", runId }),
      });
    }
    if (sideRunning) {
      items.push({
        id: "side",
        state: "running",
        kind: "tool",
        subject: "",
        text: t("chatExtras.activity.side"),
        stop: async () => stopSideChats(chat),
        open: () => useBrowserStore.getState().openSurface({ surface: "side" }),
      });
    }
    return items;
  }, [tools, tasks, runId, run, chat, sideRunning, t]);
}

export type RunningTask = {
  item: Item;
  text: string;
  icon: IconSvgElement;
};

export function useBackgroundWork(): { running: RunningTask[]; finished: number; failed: number } {
  const tr = useActivityTranslate();
  const chat = useBrowserStore((state) => state.chat);
  const items = useActivityItems(chat);
  const cleared = useClearedStore((state) => state.cleared[chat]) ?? NONE;
  const { running, finished, failed } = arrangeActivity(items, cleared);
  return {
    running: running.map((item) => ({
      item,
      text: item.text ?? describeActivity(item, tr),
      icon: KIND_ICONS[item.kind] ?? ComputerTerminal01Icon,
    })),
    finished: finished.length,
    failed,
  };
}

const HEADING = "text-ui-14 text-muted-foreground";
const HEADING_BUTTON =
  "cursor-pointer rounded-full transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";

function Heading({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-[calc(28px*var(--ui-space-scale,1))] items-center justify-between gap-2 px-1">
      {children}
    </div>
  );
}

export function ActivityPanel() {
  const chat = useBrowserStore((state) => state.chat);
  return (
    <ActivityView
      calls={useActivityItems(chat)}
      plan={useTaskList()}
      clearKey={chat}
      planRunning={useTaskListRunning()}
    />
  );
}

export function ActivityView({
  calls: items,
  plan,
  clearKey: chat,
  planRunning = true,
}: {
  calls: readonly ActivityEntry[];
  plan: readonly TaskItem[] | null;
  clearKey: string;
  planRunning?: boolean;
}) {
  const t = useT();
  const cleared = useClearedStore((state) => state.cleared[chat]) ?? NONE;
  const { running, finished, failed } = arrangeActivity(items, cleared);
  const showFinished = useClearedStore((state) => state.unfolded[chat]) ?? true;
  const setShowFinished = (shown: boolean) =>
    useClearedStore.setState((state) => ({
      unfolded: { ...state.unfolded, [chat]: shown },
    }));
  const clear = () =>
    useClearedStore.setState((state) => ({
      cleared: {
        ...state.cleared,
        [chat]: new Set([...cleared, ...finished.map((item) => item.id)]),
      },
    }));
  const tr = useActivityTranslate();
  const locale = useLocale();
  if (!plan && running.length === 0 && finished.length === 0) {
    return (
      <div className="flex size-full items-center justify-center p-6 text-center text-sm text-muted-foreground">
        {t("browser.surfaces.activityEmpty")}
      </div>
    );
  }
  const stoppable = running.filter((item) => item.stop);
  return (
    <div className="flex size-full min-h-0 flex-col bg-background">
      <div className="flex min-h-0 flex-1 flex-col gap-6 overflow-y-auto px-3 py-3">
        {plan ? <PlanSection items={plan} running={planRunning} /> : null}
        {running.length > 0 ? (
          <section data-activity-section="running" className="flex flex-col gap-1.5">
            <Heading>
              <h3 className={cn(HEADING, "tabular-nums")}>
                {t("browser.surfaces.activityRunning")} {running.length.toLocaleString(locale)}
              </h3>
              {stoppable.length > 1 ? (
                <button
                  type="button"
                  onClick={() => {
                    for (const item of stoppable) void stopTask(item);
                  }}
                  className={cn(HEADING, HEADING_BUTTON)}
                >
                  {t("browser.surfaces.stopAll")}
                </button>
              ) : null}
            </Heading>
            <ul className="flex flex-col gap-2">
              {running.map((item) => (
                <Row key={item.id} item={item} tr={tr} />
              ))}
            </ul>
          </section>
        ) : null}
        {finished.length > 0 ? (
          <section data-activity-section="finished" className="flex flex-col gap-1.5">
            <Heading>
              <h3 className="min-w-0">
                <button
                  type="button"
                  aria-expanded={showFinished}
                  onClick={() => setShowFinished(!showFinished)}
                  className={cn(HEADING, HEADING_BUTTON, "flex max-w-full items-center gap-1.5 tabular-nums")}
                >
                  <span className="truncate">
                    {t("browser.surfaces.finished")} {finished.length.toLocaleString(locale)}
                    {failed > 0 ? (
                      <span className="text-destructive">
                        {" · "}
                        {t("browser.surfaces.activityFailed", { count: failed })}
                      </span>
                    ) : null}
                  </span>
                  <HugeiconsIcon
                    icon={showFinished ? ChevronDownStandardIcon : ChevronRightStandardIcon}
                    strokeWidth={1.75}
                    className="size-3.5 shrink-0 rtl:-scale-x-100"
                  />
                </button>
              </h3>
              <RowAction icon={TrashIcon} label={t("browser.surfaces.activityClear")} onClick={clear} />
            </Heading>
            {showFinished ? (
              <FinishedList key={chat} groups={groupActivity(finished)} tr={tr} locale={locale} />
            ) : null}
          </section>
        ) : null}
      </div>
    </div>
  );
}
