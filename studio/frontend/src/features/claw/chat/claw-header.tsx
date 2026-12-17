// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Alert02Icon, PencilEdit02Icon, PowerIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactElement,
  type ReactNode,
  cloneElement,
  isValidElement,
  useEffect,
  useState,
} from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { formatTokenCount, formatTokenCountFull } from "@/features/chat";
import { useIsMobile } from "@/hooks/use-mobile";
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { newClawConversation } from "../api";
import { CLAW_TABS, type ClawTab } from "../claw-search";
import { openApprovals } from "../events";
import { useClawStore } from "../store";
import { useNow } from "../use-now";
import { ClawApprovalTray } from "./claw-approval-tray";
import { useClawLifecycle } from "./use-claw-lifecycle";
import { ClawConversationMenu } from "./claw-conversation-menu";
import { clawRunState, elapsedLabel, modelLabel } from "./claw-state";
import { useClawView } from "./use-claw-view";

const PILL: Record<string, string> = {
  running: "bg-emerald-500/12 text-emerald-700 dark:text-emerald-400",
  starting: "bg-amber-500/12 text-amber-700 dark:text-amber-400",
  stopped: "bg-muted text-muted-foreground",
  error: "bg-destructive/10 text-destructive",
};
const DOT: Record<string, string> = {
  running: "bg-emerald-500",
  starting: "bg-amber-500 animate-pulse",
  stopped: "bg-muted-foreground/50",
  error: "bg-destructive",
};

/** Below this header width, the header's controls show as icons and the tabs as a menu. */
const COMPACT_BELOW_PX = 620;
/** Below this one, the conversation menu, New and the approvals button drop their words (their
 * names stay as tooltips), so the claw's name keeps its room. */
const TIGHT_BELOW_PX = 900;

function useElementWidth(element: HTMLElement | null): number {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      setWidth(Math.round(entry?.contentRect.width ?? 0));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [element]);
  return width;
}

/** The Claw window's header, in the chat header's slot: who and how it is, its conversations and
 * the switch on the first row; the tabs and a one-line status on the second. */
export function ClawHeader({
  showMeter,
  browserToggle,
}: {
  showMeter: boolean;
  browserToggle: ReactNode;
}): ReactElement {
  const t = useT();
  // Narrow by the header's own width, not the window's: a docked browser panel or side panel
  // takes the room, and the controls must then fold to icons rather than run under it.
  const [root, setRoot] = useState<HTMLDivElement | null>(null);
  const width = useElementWidth(root);
  const isMobile = useIsMobile() || (width > 0 && width < COMPACT_BELOW_PX);
  const tight = isMobile || (width > 0 && width < TIGHT_BELOW_PX);
  const status = useClawStore((state) => state.status);
  const { busy, start, stop } = useClawLifecycle();
  const { pane, setPane, openConversation } = useClawView();
  const state = clawRunState(status, busy);
  const name = status?.name || t("claw.defaultName");
  const turnActive = Boolean(status?.turn.active);
  const now = useNow(turnActive ? 1000 : null);
  const working =
    turnActive && status?.turn.started_at && now - status.turn.started_at > 20_000
      ? t("claw.status.working", { time: elapsedLabel(status.turn.started_at, now) })
      : turnActive
        ? t("claw.status.workingShort")
        : null;
  const newConversation = async () => {
    try {
      const { thread_id } = await newClawConversation();
      useClawStore.setState((store) =>
        store.status ? { status: { ...store.status, thread_id } } : {},
      );
      openConversation(null);
    } catch (error) {
      toast.error(t("claw.actions.newFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    }
  };

  return (
    <div
      ref={setRoot}
      // Inset as Chat's title menu (6px margin, 10px padding), so the name lines up with the title there.
      className="pointer-events-auto flex w-full min-w-0 flex-col gap-1.5 pl-[calc(6px*var(--ui-space-scale,1))]"
      data-claw-header=""
      data-compact={isMobile ? "" : undefined}
    >
      <div className="flex h-[var(--studio-chat-control-height,34px)] min-w-0 items-center gap-2">
        <span
          className="min-w-0 max-w-[40%] shrink-0 truncate pl-2.5 font-heading text-ui-16 font-semibold tracking-[-0.01em]"
          title={t("claw.header.nameHint")}
        >
          {name}
        </span>
        <span
          className={cn(
            "flex shrink-0 items-center gap-1.5 rounded-full px-2 py-0.5 text-ui-12 font-medium",
            PILL[state],
          )}
          data-claw-state={state}
          title={state === "error" ? (status?.last_error ?? undefined) : undefined}
        >
          <span className={cn("size-1.5 rounded-full", DOT[state])} />
          {status?.controller === "cli" && state === "running"
            ? t("claw.state.cli")
            : t(`claw.state.${state}` as TranslationKey)}
        </span>
        {working ? (
          <span className="hidden shrink-0 items-center gap-1.5 text-ui-13 text-muted-foreground sm:flex">
            <Spinner className="size-3" />
            {working}
          </span>
        ) : null}
        {/* What shows of each control sits 8px inside its edge, as in an icon button, so the gaps
            read even, as in Chat's icon row: ghost buttons with words get 8px sides (7px plus the
            border) instead of 12px, and the filled switch, whose own edge shows, an 8px margin. */}
        <div className="ml-auto flex shrink-0 items-center gap-1 *:data-[variant=ghost]:px-[calc(7px*var(--ui-space-scale,1))]">
          <ClawApprovalTray compact={tight} />
          {status?.thread_id ? <ClawConversationMenu compact={tight} /> : null}
          {status?.running ? (
            <Button
              variant="ghost"
              size={tight ? "icon-sm" : "sm"}
              onClick={() => void newConversation()}
              title={t("claw.actions.newTooltip")}
              aria-label={t("claw.actions.new")}
              className="text-muted-foreground"
            >
              <HugeiconsIcon icon={PencilEdit02Icon} strokeWidth={1.75} className="size-4" />
              {tight ? null : t("claw.actions.new")}
            </Button>
          ) : null}
          {isMobile || !showMeter ? null : <ClawContextMeter />}
          {isValidElement<{ ariaLabel?: string }>(browserToggle)
            ? cloneElement(browserToggle, { ariaLabel: t("claw.header.browserPanel", { name }) })
            : browserToggle}
          {status && !status.configured && !status.running ? null : status?.running ? (
            <Button
              variant="muted"
              size={isMobile ? "icon-sm" : "sm"}
              className="ml-2"
              disabled={busy !== null}
              onClick={() => void stop()}
              aria-label={t("claw.actions.stop", { name })}
              title={t("claw.actions.stopHint")}
              data-claw-action="stop"
            >
              {busy === "stop" ? (
                <Spinner className="size-3.5" />
              ) : (
                <HugeiconsIcon icon={PowerIcon} strokeWidth={2} className="size-3.5" />
              )}
              {isMobile
                ? null
                : busy === "stop"
                  ? t("claw.actions.stopping")
                  : t("claw.actions.stop", { name })}
            </Button>
          ) : (
            <Button
              variant="primary"
              size={isMobile ? "icon-sm" : "sm"}
              className="ml-2"
              disabled={busy !== null || !status}
              onClick={() => void start()}
              aria-label={t("claw.actions.start", { name })}
              title={t("claw.actions.startHint")}
              data-claw-action="start"
            >
              {busy === "start" ? (
                <Spinner className="size-3.5" />
              ) : (
                <HugeiconsIcon icon={PowerIcon} strokeWidth={2} className="size-3.5" />
              )}
              {isMobile
                ? null
                : busy === "start"
                  ? t("claw.actions.starting")
                  : t("claw.actions.start", { name })}
            </Button>
          )}
        </div>
      </div>
      <div className="flex min-w-0 items-center gap-3">
        {isMobile ? (
          <Select value={pane} onValueChange={(value) => setPane(value as ClawTab)}>
            <SelectTrigger size="sm" className="h-8 w-28 shrink-0" aria-label={t("claw.tabs.label")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {CLAW_TABS.map((tab) => (
                <SelectItem key={tab} value={tab}>
                  {t(`claw.tabs.${tab}` as TranslationKey)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        ) : (
          <div role="tablist" aria-label={t("claw.tabs.label")} className="flex shrink-0 items-center gap-0.5">
            {CLAW_TABS.map((tab) => (
              <button
                key={tab}
                type="button"
                role="tab"
                aria-selected={pane === tab}
                onClick={() => setPane(tab)}
                data-claw-tab={tab}
                className={cn(
                  "h-7 rounded-full px-3 text-ui-13 font-medium transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                  pane === tab
                    ? "bg-muted text-foreground"
                    : "text-muted-foreground hover:bg-muted/60 hover:text-foreground",
                )}
              >
                {t(`claw.tabs.${tab}` as TranslationKey)}
              </button>
            ))}
          </div>
        )}
        <ClawStatusStrip compact={isMobile} />
      </div>
    </div>
  );
}

/** The claw's conversation as the model last took it in, out of the model's window: the same
 * figure /context falls back to. Not Chat's estimate of the whole thread, which counts what
 * Studio leaves out when it fits a long conversation to the window. */
function ClawContextMeter(): ReactElement | null {
  const t = useT();
  const tokens = useClawStore((state) => state.status?.context_tokens ?? null);
  const window = useClawStore((state) => state.status?.model.context ?? null);
  if (!tokens || !window) return null;
  return (
    <span
      className="px-2 font-mono text-ui-13 tabular-nums text-chat-icon-fg"
      title={t("claw.status.contextTitle", {
        tokens: formatTokenCountFull(tokens),
        window: formatTokenCountFull(window),
      })}
      data-claw-context=""
    >
      {formatTokenCount(tokens)} / {formatTokenCount(window)}
    </span>
  );
}

/** One line of what matters now: the model, how tools run, Telegram, jobs, approvals. */
export function ClawStatusStrip({ compact = false }: { compact?: boolean }): ReactElement | null {
  const t = useT();
  const isMobile = useIsMobile() || compact;
  const status = useClawStore((state) => state.status);
  const connection = useClawStore((state) => state.connection);
  const { openSettings } = useClawView();
  if (!status) return null;
  const items: ReactNode[] = [];
  if (connection === "lost") {
    items.push(
      <span key="conn" className="flex items-center gap-1 text-amber-700 dark:text-amber-400">
        <Spinner className="size-3" />
        {t("claw.status.reconnecting")}
      </span>,
    );
  }
  if (status.running) {
    const model = status.model;
    const label = modelLabel(model.name ?? model.id) || t("claw.status.modelUnknown");
    if (model.state === "loading") {
      items.push(<span key="model">{t("claw.status.modelLoading", { model: label })}</span>);
    } else if (model.state === "idle") {
      // A model that loads when a message arrives (after Studio's idle unload, say): a normal
      // state, so neither a warning colour nor something to do.
      items.push(<span key="model">{t("claw.status.modelIdle", { model: label })}</span>);
    } else if (model.state === "none") {
      items.push(
        <button
          key="model"
          type="button"
          onClick={() => openSettings("claw")}
          data-claw-status-link="claw"
          className="text-amber-700 underline-offset-2 hover:underline dark:text-amber-400"
        >
          {t("claw.status.modelNone")}
        </button>,
      );
    } else {
      items.push(
        <span key="model" title={model.name ?? undefined}>
          {t("claw.status.modelReady", { model: label })}
        </span>,
      );
    }
  }
  // A phone has room for what needs attention only.
  if (!isMobile || status.access === "full") items.push(
    <button
      key="access"
      type="button"
      onClick={() => openSettings("approvals")}
      className={cn("underline-offset-2 hover:underline", status.access === "full" && "text-destructive")}
      data-claw-status-link="approvals"
    >
      {status.access === "full" ? t("claw.status.fullAccess") : t("claw.status.sandboxed")}
    </button>,
  );
  const telegram = status.channels.telegram;
  // While stopped the claw reads nothing from Telegram, so its state is not shown then.
  if (status.running && telegram.token_set && telegram.paired) {
    const bad = telegram.enabled && !telegram.connected;
    if (!isMobile || bad) items.push(
      <button
        key="tg"
        type="button"
        onClick={() => openSettings("telegram")}
        data-claw-status-link="telegram"
        className={cn("underline-offset-2 hover:underline", bad && "text-destructive")}
      >
        {!telegram.enabled
          ? t("claw.status.telegramOff")
          : bad
            ? t("claw.status.telegramError")
            : t("claw.status.telegramConnected")}
      </button>,
    );
  }
  const jobs = status.jobs_running;
  if (jobs.length === 1) {
    items.push(<span key="jobs">{t("claw.status.jobRunning", { name: jobs[0].slug })}</span>);
  } else if (jobs.length > 1) {
    items.push(<span key="jobs">{t("claw.status.jobsRunningMany", { count: jobs.length })}</span>);
  }
  const waiting = openApprovals(status).length;
  if (waiting > 0) {
    items.push(
      <span key="approvals" className="flex items-center gap-1 font-medium text-amber-700 dark:text-amber-400">
        <HugeiconsIcon icon={Alert02Icon} strokeWidth={2} className="size-3.5" />
        {waiting === 1 ? t("claw.status.approvalsOne") : t("claw.status.approvals", { count: waiting })}
      </span>,
    );
  }
  return (
    <div
      className="flex min-w-0 flex-1 items-center gap-1.5 overflow-hidden whitespace-nowrap text-ui-12 text-muted-foreground"
      data-claw-status-strip=""
    >
      {items.map((item, index) => (
        <span key={index} className="flex min-w-0 shrink items-center gap-1.5 truncate">
          {index > 0 ? <span aria-hidden={true}>·</span> : null}
          {item}
        </span>
      ))}
    </div>
  );
}
