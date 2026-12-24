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
import { formatWorkedFor } from "@/lib/format-worked-for";
import { titleWhenCut } from "@/lib/title-when-cut";
import { cn } from "@/lib/utils";
import { useAui, useAuiState } from "@assistant-ui/react";
import {
  Alert02Icon,
  Brain03Icon,
  BubbleChatIcon,
  CheckmarkCircle02Icon,
  Clock01Icon,
  CodeIcon,
  ComputerTerminal01Icon,
  Edit03Icon,
  HelpCircleIcon,
  InternetIcon,
  LibrariesIcon,
  Scroll01Icon,
  StopCircleIcon,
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
  useMemo,
  useState,
} from "react";
import { create } from "zustand";
import {
  type ActivityGroup,
  type ActivityKind,
  type ActivityTranslate,
  type ToolActivity,
  type ToolDetail,
  arrangeActivity,
  chatToolActivity,
  chunkFromOldest,
  describeActivity,
  describeGroup,
  groupActivity,
  researchState,
  sameGroups,
  toolDetail,
  withoutResearchCall,
} from "../lib/activity";
import { stableList } from "../lib/stable-list";
import type { TaskItem } from "../lib/task-list";
import { useChatActive } from "../runtime-provider";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useResearchRunStore } from "../stores/research-run-store";
import { RowAction } from "./edits";
import { useSideChatRunning } from "./side-chat";
import { PlanSection, useTaskList, useTaskListRunning } from "./task-list";

export type ActivityEntry = Pick<
  ToolActivity,
  "id" | "kind" | "subject" | "path" | "action" | "files" | "delta" | "state"
> & {
  tool?: string;
  text?: string;
  open: () => void;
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
  return useToolActivityStore((state) =>
    state.items.some((item) => item.state === "running"),
  );
}

function useActivityTranslate(): ActivityTranslate {
  const t = useT();
  return useCallback(
    (key, values) => t(`chatExtras.activity.${key}` as TranslationKey, values),
    [t],
  );
}

export function useRunningActivityLine(): string | null {
  const tr = useActivityTranslate();
  const item = useToolActivityStore((state) =>
    state.items.find((entry) => entry.state === "running"),
  );
  return item ? describeActivity(item, tr) : null;
}

export function useHasToolActivity(): boolean {
  return useToolActivityStore((state) => state.items.length > 0);
}

let readPart: (messageId: string, part: number) => unknown = () => null;

const firstSeen = new Map<string, number>();

export function ActivityBridge() {
  const aui = useAui();
  const [stable] = useState(() => stableList<ToolActivity>());
  const calls = useAuiState(({ thread }) => {
    const live = thread.isRunning ? thread.messages.at(-1) : undefined;
    return stable(chatToolActivity(thread.messages, live));
  });
  // Compare keeps this runtime mounted, hidden.
  const shown = useChatActive();
  useEffect(() => {
    const items = shown ? [...calls] : [];
    const running = new Set(
      items.filter((item) => item.state === "running").map((item) => item.id),
    );
    for (const id of firstSeen.keys())
      if (!running.has(id)) firstSeen.delete(id);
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

function StateIcon({ item }: { item: Pick<Item, "kind" | "state"> }) {
  if (item.state === "running") return <Spinner className="size-4 shrink-0" />;
  let icon = KIND_ICONS[item.kind] ?? CheckmarkCircle02Icon;
  if (item.state === "failed") icon = Alert02Icon;
  else if (item.state === "stopped" || item.state === "denied")
    icon = StopCircleIcon;
  return (
    <HugeiconsIcon
      icon={icon}
      strokeWidth={1.75}
      className={cn(
        "size-4 shrink-0",
        item.state === "failed" ? "text-destructive" : "text-muted-foreground",
      )}
    />
  );
}

const ROW =
  "group/row relative flex items-center rounded-full transition-colors hover:bg-accent";
const ROW_BUTTON =
  "peer flex min-h-menu-row min-w-0 flex-1 cursor-pointer items-center gap-2.5 rounded-full px-3 py-2 text-start focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none";

const OPEN_CORNERS = "rounded-sm";

function Elapsed({ id }: { id: string }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const since = firstSeen.get(id);
  const seconds = since === undefined ? 0 : Math.floor((now - since) / 1000);
  if (seconds < 1) return null;
  return (
    <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
      {formatWorkedFor(seconds)}
    </span>
  );
}

const DETAIL_REFRESH_MS = 1000;

function Detail({ item }: { item: Item }) {
  const [detail, setDetail] = useState(() => item.detail?.() ?? null);
  useEffect(() => {
    const read = () => setDetail(item.detail?.() ?? null);
    read();
    if (item.state !== "running") return;
    const timer = window.setInterval(read, DETAIL_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [item]);
  if (!detail) return null;
  const { input, output } = detail;
  const receipt =
    (item.kind === "edit" || item.kind === "create") &&
    item.state === "done" &&
    /^@@ /m.test(output);
  return (
    <div
      dir="ltr"
      data-activity-detail=""
      className="mt-0.5 mb-2 flex flex-col gap-1.5"
    >
      {input && !receipt ? (
        <div className="max-h-60 overflow-auto rounded-sm bg-muted/50 px-3 py-2">
          <CodeSourceView
            code={input.text}
            language={input.language}
            className="h-auto overflow-visible [&_[data-streamdown=code-block-header]]:hidden"
          />
        </div>
      ) : null}
      {receipt ? (
        <div className="max-h-80 overflow-auto rounded-sm bg-muted/50">
          <DiffView
            diff={output}
            name={item.subject}
            wrap={true}
            className="py-0"
          />
        </div>
      ) : output ? (
        <pre className="max-h-60 overflow-auto rounded-sm bg-muted/50 px-3 py-2 font-mono text-xs leading-5 whitespace-pre-wrap [overflow-wrap:anywhere] text-foreground/80 select-text">
          {output}
        </pre>
      ) : null}
    </div>
  );
}

const Row = memo(function Row({ item, tr }: { item: Item; tr: ActivityTranslate }) {
  const t = useT();
  const open = useOpenStore((state) => state.open[item.id] ?? false);
  const text = item.text ?? describeActivity(item, tr);
  const expandable = Boolean(item.detail);
  return (
    <li className="flex flex-col" data-activity-row={item.state}>
      <div className={cn(ROW, open && OPEN_CORNERS)}>
        <button
          type="button"
          aria-expanded={expandable ? open : undefined}
          onClick={expandable ? () => setOpen(item.id, !open) : item.open}
          onMouseEnter={titleWhenCut(text)}
          className={cn(ROW_BUTTON, open && OPEN_CORNERS)}
        >
          <StateIcon item={item} />
          <span
            dir="auto"
            className={cn(
              "min-w-0 flex-1 truncate text-left text-sm",
              item.state === "failed" && "text-destructive",
              (item.state === "stopped" || item.state === "denied") &&
                "text-muted-foreground",
            )}
          >
            {text}
          </span>
          {item.state === "running" ? <Elapsed id={item.id} /> : null}
        </button>
        {expandable ? (
          <div className="absolute inset-y-0 end-1.5 flex items-center rounded-full bg-accent opacity-0 transition-opacity peer-focus-visible:opacity-100 focus-within:opacity-100 group-hover/row:opacity-100 [@media(any-pointer:coarse)]:static [@media(any-pointer:coarse)]:bg-transparent [@media(any-pointer:coarse)]:opacity-100">
            <RowAction
              icon={BubbleChatIcon}
              label={t("chatExtras.edits.showInChat")}
              onClick={item.open}
            />
          </div>
        ) : null}
      </div>
      {open ? <Detail item={item} /> : null}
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
    <li className="flex flex-col">
      <div className={ROW}>
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen(key, !open)}
          onMouseEnter={titleWhenCut(text)}
          className={ROW_BUTTON}
        >
          <StateIcon item={items[0] as Item} />
          <span
            dir="auto"
            className="min-w-0 flex-1 truncate text-left text-sm text-foreground"
          >
            {text}
          </span>
          <HugeiconsIcon
            icon={open ? ChevronDownStandardIcon : ChevronRightStandardIcon}
            strokeWidth={2}
            className="size-3.5 shrink-0 text-muted-foreground rtl:-scale-x-100"
          />
        </button>
      </div>
      {open ? (
        <ul className="flex flex-col ps-[calc(26px*var(--ui-space-scale,1))]">
          {items.map((item) => (
            <Row key={item.id} item={item} tr={tr} />
          ))}
        </ul>
      ) : null}
    </li>
  );
}

type ChunkProps = { groups: readonly ActivityGroup<Item>[]; tr: ActivityTranslate; locale: string };

const CHUNK_ROWS = 20;
const FIRST_CHUNKS = 3;
const ROW_HEIGHT = "round(up, 1lh + 16px * var(--ui-space-scale, 1), 1px)";
// WebKit before Safari 26 cannot find text in a skipped chunk.
const SKIP_FAR_CHUNKS = engineFindsSkippedContent();
// Keeps its width while it takes no room, so unfolding reuses the rows' layout. The margin undoes the section's gap.
const FOLDED =
  "hidden supports-[content-visibility:hidden]:-mt-1 supports-[content-visibility:hidden]:block supports-[content-visibility:hidden]:h-0 supports-[content-visibility:hidden]:overflow-hidden supports-[content-visibility:hidden]:[content-visibility:hidden]";

const sameChunk = (a: ChunkProps, b: ChunkProps) =>
  a.tr === b.tr && a.locale === b.locale && sameGroups(a.groups, b.groups);

const FinishedChunk = memo(function FinishedChunk({ groups, tr, locale }: ChunkProps) {
  return (
    <div
      role="none"
      style={
        SKIP_FAR_CHUNKS
          ? {
              contentVisibility: "auto",
              containIntrinsicBlockSize: `auto calc(${groups.length} * ${ROW_HEIGHT})`,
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

/** Every tool call folds and unfolds this list, so it stays mounted once shown. */
function FinishedList({ groups, shown, tr, locale }: ChunkProps & { shown: boolean }) {
  const [all, setAll] = useState(false);
  useEffect(() => startTransition(() => setAll(true)), []);
  const chunks = chunkFromOldest(groups, CHUNK_ROWS);
  return (
    <ul className={shown ? undefined : FOLDED}>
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

function useActivityItems(chat: string): Item[] {
  const t = useT();
  const tools = useToolActivityStore((state) => state.items);
  const threadId = useChatRuntimeStore((state) => state.activeThreadId);
  const runId = useResearchRunStore((state) =>
    threadId ? state.latestRunByThreadId[threadId] : undefined,
  );
  const runStatus = useResearchRunStore((state) =>
    runId ? state.sessions[runId]?.run.status : undefined,
  );
  const runTitle = useResearchRunStore((state) =>
    runId ? state.sessions[runId]?.run.plan?.title : undefined,
  );
  const runMessageId = useResearchRunStore((state) =>
    runId ? state.sessions[runId]?.run.assistantMessageId : undefined,
  );
  const sideRunning = useSideChatRunning(chat);
  return useMemo(() => {
    const calls = runStatus ? withoutResearchCall(tools, runMessageId) : tools;
    const items = calls.map(toolItem);
    if (runId && runStatus) {
      items.push({
        id: `research:${runId}`,
        state: researchState(runStatus),
        kind: "research",
        subject: runTitle ?? t("browser.surfaces.research"),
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
        open: () => useBrowserStore.getState().openSurface({ surface: "side" }),
      });
    }
    return items;
  }, [tools, runId, runStatus, runTitle, runMessageId, sideRunning, t]);
}

export function useFinishedSteps(): { finished: number; failed: number } {
  const items = useActivityItems(useBrowserStore((state) => state.chat));
  const { finished, failed } = arrangeActivity(items, NONE);
  return { finished: finished.length, failed };
}

const GROUP_LABEL = "px-3 text-ui-12 font-medium text-muted-foreground";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-1">
      <h3 className={GROUP_LABEL}>{title}</h3>
      {children}
    </section>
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
  const finishedOpen = useAnyOpen(finished);
  const showFinished =
    useClearedStore((state) => state.unfolded[chat]) ??
    (running.length === 0 || finishedOpen);
  const [mounted, setMounted] = useState(showFinished);
  if (showFinished && !mounted) setMounted(true);
  const setShowFinished = (shown: boolean) =>
    useClearedStore.setState((state) => ({
      unfolded: { ...state.unfolded, [chat]: shown },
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
  return (
    <div className="flex size-full min-h-0 flex-col bg-background">
      <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-3 py-3">
        {plan ? <PlanSection items={plan} running={planRunning} /> : null}
        {running.length > 0 ? (
          <Section title={t("browser.surfaces.activityRunning")}>
            <ul className="flex flex-col">
              {running.map((item) => (
                <Row key={item.id} item={item} tr={tr} />
              ))}
            </ul>
          </Section>
        ) : null}
        {finished.length > 0 ? (
          <section className="flex flex-col gap-1">
            <div className="flex items-center gap-1 pe-1">
              <button
                type="button"
                aria-expanded={showFinished}
                onClick={() => setShowFinished(!showFinished)}
                className={cn(
                  GROUP_LABEL,
                  "flex min-w-0 flex-1 cursor-pointer items-center gap-1.5 rounded-full py-1 text-start transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                )}
              >
                <HugeiconsIcon
                  icon={
                    showFinished
                      ? ChevronDownStandardIcon
                      : ChevronRightStandardIcon
                  }
                  strokeWidth={2}
                  className="size-3.5 shrink-0 rtl:-scale-x-100"
                />
                {t("browser.surfaces.activityFinished", {
                  count: finished.length,
                })}
                {failed > 0 ? (
                  <span className="text-destructive">
                    · {t("browser.surfaces.activityFailed", { count: failed })}
                  </span>
                ) : null}
              </button>
              <button
                type="button"
                onClick={() =>
                  useClearedStore.setState((state) => ({
                    cleared: {
                      ...state.cleared,
                      [chat]: new Set([
                        ...cleared,
                        ...finished.map((item) => item.id),
                      ]),
                    },
                  }))
                }
                className="shrink-0 cursor-pointer rounded-full px-2.5 py-1 text-ui-12 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                {t("browser.surfaces.activityClear")}
              </button>
            </div>
            {mounted ? (
              <FinishedList
                key={chat}
                groups={groupActivity(finished)}
                shown={showFinished}
                tr={tr}
                locale={locale}
              />
            ) : null}
          </section>
        ) : null}
      </div>
    </div>
  );
}
