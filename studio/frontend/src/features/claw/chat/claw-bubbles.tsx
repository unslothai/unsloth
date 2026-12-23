// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  MessagePrimitive,
  type ToolCallMessagePartComponent,
  useAuiState,
} from "@assistant-ui/react";
import { Alert02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ComponentProps, type FC, type ReactElement, type ReactNode, useId, useState } from "react";
import { sandboxFilePath } from "@/components/assistant-ui/sandbox-files";
import { ToolConfirmationControls } from "@/components/assistant-ui/tool-confirmation-controls";
import { ToolCardsOpenContext } from "@/components/assistant-ui/tool-fallback";
import { awaitsConfirmation } from "@/components/assistant-ui/tool-fold-exemptions";
import { SandboxMediaFigure } from "@/components/assistant-ui/tool-ui-image-generation";
import { useTraceExpanded } from "@/components/assistant-ui/trace-expanded";
import { useMessageMemo } from "@/components/assistant-ui/use-message-memo";
import { resolveReasoningGroupDuration, useChatRuntimeStore } from "@/features/chat";
import { useLocale, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { formatMessageDate } from "@/lib/format-message-date";
import { formatWorkedFor } from "@/lib/format-worked-for";
import { messageTimestamp } from "@/lib/message-timestamp";
import { useTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { approvalAction } from "../approval-text";
import { useClawBubbles, useClawThread } from "../claw-thread-context";
import { jobTitle } from "../jobs/job-name";
import { useClawStore } from "../store";
import { ApprovalIcon } from "./claw-approval-item";
import { useClawReplyDue } from "./claw-queue";
import { type JobNotice, isJobNotice, jobNotice, shownBefore } from "./job-notice";
import { useClawView } from "./use-claw-view";
import { madeMedia, replyWork, sameWork, startsNewTime } from "./reply-steps";
import { StepIcon, stepLabel } from "./step-icon";

export const CLAW_BUBBLE =
  "claw-bubble wrap-break-word w-fit min-w-0 max-w-full rounded-[calc(23px*var(--ui-space-scale,1))] px-4 py-3 leading-normal";
export const CLAW_BUBBLE_MAX = "max-w-[min(100%,max(85%,20rem))]!";
export const CLAW_GAP = "h-4 shrink-0";
export const CLAW_FIRST_GAP = "h-6 shrink-0";
/** The thread scrolls under the header, so its content must start below the mascot hanging from it. */
export const CLAW_THREAD_TOP =
  "[--thread-top-inset:calc(var(--thread-header-offset)+var(--claw-identity-overhang))] pt-[var(--thread-top-inset)]";
export const CLAW_USER_FILL = "bg-(--claw-user) text-[#0f1114] dark:text-foreground";
export const CLAW_AGENT_FILL = "bg-[var(--claw-bubble,var(--muted))]";

export function ClawBubbleActions({ side, children }: { side: "start" | "end"; children: ReactNode }): ReactElement {
  return (
    <div
      className={cn(
        "pointer-events-none absolute inset-y-0 z-10 flex w-max flex-col justify-center",
        side === "start" ? "left-full pl-1.5" : "right-full pr-1.5",
        "@max-md/bubbles:justify-end @max-md/bubbles:-bottom-3.5 @max-md/bubbles:px-0",
        side === "start" ? "@max-md/bubbles:right-2 @max-md/bubbles:left-auto" : "@max-md/bubbles:right-auto @max-md/bubbles:left-2",
      )}
    >
      <div className="claw-bubble-actions pointer-events-auto sticky top-18 bottom-44 rounded-full @max-md/bubbles:static @max-md/bubbles:bg-popover @max-md/bubbles:shadow-border">
        {children}
      </div>
    </div>
  );
}

export function ClawBubble({ children, actions }: { children: ReactNode; actions?: ReactNode }): ReactElement {
  return (
    <div className={cn("claw-row relative w-fit", CLAW_BUBBLE_MAX)}>
      <div className={cn(CLAW_BUBBLE, CLAW_AGENT_FILL)} data-claw-bubble="agent">
        {children}
      </div>
      {actions}
    </div>
  );
}

export const ClawMessageGap: FC = () => {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const joined = useAuiState(({ thread, message }) => {
    const custom = message.metadata?.custom as { claw?: { delivery?: unknown } } | undefined;
    return !custom?.claw?.delivery && shownBefore(thread.messages, message.index)?.role === message.role;
  });
  const at = useAuiState(({ thread, message }) => {
    const own = messageTimestamp(message);
    const before = shownBefore(thread.messages, message.index);
    return startsNewTime(own, before && messageTimestamp(before), Date.now()) ? own : undefined;
  });
  const first = useAuiState(({ thread, message }) => shownBefore(thread.messages, message.index) === undefined);
  if (at === undefined) return <div aria-hidden={true} className={joined ? "h-1" : first ? CLAW_FIRST_GAP : CLAW_GAP} />;
  return (
    <time
      dateTime={new Date(at).toISOString()}
      className="block w-full pt-6 pb-4 text-center text-ui-12 text-muted-foreground tabular-nums select-none"
      data-claw-time=""
    >
      {formatMessageDate(at, Date.now(), locale, {
        today: (time) => time,
        yesterday: (time) => t("common.yesterdayAt", { time }),
      })}
    </time>
  );
};

export const ClawJobNotice: FC = () => {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const { setPane } = useClawView();
  const said = useAuiState(({ thread, message }) => {
    const notice = jobNotice(thread.messages, message.index);
    return notice ? JSON.stringify(notice) : null;
  });
  const at = useAuiState(({ message }) => messageTimestamp(message));
  const first = useAuiState(
    ({ thread, message }) =>
      thread.messages.findIndex((entry, index) => !isJobNotice(entry) || jobNotice(thread.messages, index) !== null) === message.index,
  );
  if (!said) return null;
  const { state, job, heartbeat } = JSON.parse(said) as JobNotice;
  const name = heartbeat ? t("claw.jobs.heartbeat") : jobTitle(job);
  return (
    <div className={cn("mx-auto flex w-full max-w-(--thread-content-max-width) justify-center py-3", first && "pt-6")} data-claw-job-notice={state}>
      <button
        type="button"
        onClick={() => setPane("jobs")}
        className="flex max-w-full cursor-pointer items-center gap-1.5 rounded-full px-3 py-1 text-ui-12 text-muted-foreground transition-colors hover:bg-muted/60 hover:text-foreground"
      >
        <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="size-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
        <span className="min-w-0 truncate">{t(`claw.replies.job.${state}`, { name })}</span>
        {at === undefined ? null : (
          <span className="shrink-0 tabular-nums">
            {" · "}
            {formatMessageDate(at, Date.now(), locale, {
              today: (time) => time,
              yesterday: (time) => t("common.yesterdayAt", { time }),
            })}
          </span>
        )}
      </button>
    </div>
  );
};

export function useIsClawJobNotice(): boolean {
  const bubbles = useClawBubbles();
  return useAuiState(({ message }) => bubbles && isJobNotice(message));
}

const Dots = (): ReactElement => (
  <span className="claw-dots" aria-hidden={true}>
    <span />
    <span />
    <span />
  </span>
);

export function ClawTyping({ icon, note }: { icon?: ReactNode; note?: ReactNode }): ReactElement {
  const t = useT();
  const name = useClawThread()?.name ?? "";
  return (
    <span
      role="status"
      aria-label={t("claw.replies.typing", { name })}
      className={cn(CLAW_BUBBLE, CLAW_AGENT_FILL, "flex min-h-[calc(46px*var(--ui-space-scale,1))] items-center gap-2")}
      data-claw-typing=""
    >
      {icon}
      <Dots />
      {note}
    </span>
  );
}

type Parts = ComponentProps<typeof MessagePrimitive.Parts>["components"];

export function ClawReplyWork({ parts, plain, note }: { parts: Parts; plain: Parts; note?: ReactNode }): ReactElement | null {
  const t = useT();
  const id = useId();
  const expanded = useTraceExpanded();
  // A click wins until the setting changes.
  const [choice, setChoice] = useState({ expanded, open: expanded });
  if (choice.expanded !== expanded) setChoice({ expanded, open: expanded });
  const { open } = choice;
  const due = useClawReplyDue();
  const running = useAuiState(
    ({ message, thread }) =>
      message.status?.type === "running" ||
      (due &&
        thread.messages.at(-1)?.id === message.id &&
        message.content.every((part) => part.type === "text" && part.text === "")),
  );
  const work = useMessageMemo((message) => replyWork(message.parts, running), [running], sameWork);
  const seconds = useMessageMemo((message) => {
    let total = 0;
    message.parts.forEach((part, index) => {
      if (part.type !== "reasoning" || message.parts[index - 1]?.type === "reasoning") return;
      total += resolveReasoningGroupDuration(message.parts, index, message.metadata?.custom) ?? 0;
    });
    return total;
  }, []);
  const confirmations = useChatRuntimeStore((state) => state.toolConfirmations);
  const asking = useMessageMemo(
    (message) => running && message.parts.some((part) => part.type === "tool-call" && part.result === undefined && awaitsConfirmation(part, confirmations)),
    [running, confirmations],
  );
  const { steps, details, direct, busy, now } = work;
  if (asking || (!busy && (!details || (running && !open)))) return null;
  const label = steps.length
    ? steps.slice(0, 2).map((step) => stepLabel(step, t)).join(", ") + (steps.length > 2 ? ` +${steps.length - 2}` : "")
    : seconds > 0
      ? t("claw.replies.worked", { time: formatWorkedFor(seconds) })
      : t("settings.chat.thinking.visibility");
  const all = steps.map((step) => stepLabel(step, t)).join(", ");
  const toggle = {
    type: "button" as const,
    "aria-expanded": open,
    "aria-controls": id,
    onClick: () => setChoice({ expanded, open: !open }),
  };
  const typing = <ClawTyping icon={now ? <StepIcon step={now} className="size-4.5" /> : null} note={note} />;
  return (
    <div
      className={cn("claw-row flex w-full flex-col items-start", open && details && "last:pb-3")}
      data-claw-work={busy ? "busy" : "done"}
    >
      {busy ? (
        details ? (
          <button {...toggle} className="cursor-pointer rounded-full" title={now ? stepLabel(now, t) : undefined}>
            {typing}
          </button>
        ) : (
          typing
        )
      ) : (
        <button
          {...toggle}
          title={steps.length > 2 ? all : undefined}
          className="mt-0.5 ml-2 flex h-7 max-w-full cursor-pointer items-center gap-1.5 rounded-full px-2 text-ui-13 text-muted-foreground transition-colors hover:bg-nav-surface-hover hover:text-foreground"
        >
          {steps.length ? (
            <span className="flex items-center gap-1">
              {steps.slice(0, 3).map((step) => (
                <StepIcon key={`${step.id}:${step.server ?? ""}`} step={step} className="size-3.5" />
              ))}
            </span>
          ) : null}
          <span className="min-w-0 truncate">{label}</span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={2}
            className={cn("size-3 shrink-0 transition-transform", !open && "-rotate-90")}
          />
        </button>
      )}
      {open && details ? (
        <div
          id={id}
          className="mt-1.5 flex w-full min-w-0 flex-col gap-3 rounded-[calc(23px*var(--ui-space-scale,1))] border border-border px-4 pt-3.5 pb-4.5 [&>:last-child_[data-slot=reasoning-end-rule]]:hidden"
          data-claw-work-details=""
        >
          <ToolCardsOpenContext.Provider value={direct}>
            <MessagePrimitive.Parts components={direct ? plain : parts} unstable_showEmptyOnNonTextEnd={false} />
          </ToolCardsOpenContext.Provider>
        </div>
      ) : null}
    </div>
  );
}

function askedFor(args: unknown): string {
  const values = Object.values((args ?? {}) as Record<string, unknown>);
  return values.length === 1 && typeof values[0] === "string" ? values[0] : JSON.stringify(args ?? {}, null, 2);
}

export const ClawAskBubble: ToolCallMessagePartComponent = ({ toolCallId, toolName, args, result, status }) => {
  const t = useT();
  const approval = useClawStore((state) =>
    state.status?.approvals.find((entry) => entry.tool_call_id === toolCallId && entry.outcome === null),
  );
  const action = approvalAction({ kind: "tool", tool: toolName });
  const [open, setOpen] = useState(false);
  const whole = approval?.detail ?? askedFor(args);
  const long = whole.includes("\n") || whole.length > 160;
  return (
    <div className={cn("claw-row w-full", CLAW_BUBBLE_MAX)}>
      <div className={cn(CLAW_BUBBLE, CLAW_AGENT_FILL, "flex w-full flex-col gap-2 py-3")} data-claw-ask={toolName}>
        <span className="flex items-center gap-2 text-ui-14 font-medium">
          <ApprovalIcon id={action.id} />
          {t(`claw.approvals.action.${action.id}`, action.values)}
        </span>
        <code
          className={cn(
            "block font-mono text-ui-12p5 leading-relaxed break-all whitespace-pre-wrap text-muted-foreground",
            open ? "max-h-72 overflow-y-auto" : "line-clamp-3",
          )}
        >
          {whole}
        </code>
        {long ? (
          <button
            type="button"
            aria-expanded={open}
            onClick={() => setOpen((shown) => !shown)}
            className="w-fit cursor-pointer text-ui-12 font-medium underline-offset-2 hover:underline"
          >
            {open ? t("shell.navigation.showLess") : t("shell.navigation.showMore")}
          </button>
        ) : null}
        {approval?.detail_cut ? (
          <span className="text-ui-12 text-destructive">{t("claw.approvals.detailCut")}</span>
        ) : null}
        {approval?.host_access ? (
          <span className="text-ui-12 text-destructive">{t("claw.approvals.hostAccess")}</span>
        ) : null}
        <div className="[&_button]:rounded-full! [&_button]:px-3!">
          <ToolConfirmationControls toolCallId={toolCallId} toolName={toolName} result={result} status={status} />
        </div>
      </div>
    </div>
  );
};

export const ClawMadeMedia: ToolCallMessagePartComponent = ({ toolName, args, result }) => {
  const sent = useMessageMemo(
    (message) => {
      const files = (message.metadata?.custom?.claw as { files?: { name?: string }[] } | undefined)?.files;
      return (files ?? []).map((file) => file.name ?? "").join("\n");
    },
    [],
  );
  const made = madeMedia(toolName, result, sent.split("\n"));
  if (!made) return null;
  const prompt = (args as { prompt?: unknown } | undefined)?.prompt;
  return (
    <div className="claw-row flex max-w-80 flex-col gap-1" data-claw-media={made.kind}>
      {made.files.map((name) => (
        <SandboxMediaFigure
          key={name}
          kind={made.kind}
          url={sandboxFilePath(made.session, name)}
          filename={name.split("/").pop() ?? name}
          title={typeof prompt === "string" ? prompt : name}
          caption=""
        />
      ))}
    </div>
  );
};
