// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ActionBarPrimitive, useAui, useAuiState } from "@assistant-ui/react";
import { Cancel01Icon, Edit03Icon, Refresh01Icon } from "@hugeicons/core-free-icons";
import { toast } from "@/lib/toast";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { ReactElement } from "react";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { useT } from "@/i18n";
import { answerClawAgain } from "../api";
import { useClawThread } from "../claw-thread-context";
import { useClawStore } from "../store";

const QUOTE_MAX = 600;

const ReplyIcon: IconSvgElement = [
  ["path", { d: "M9 5L4 10L9 15", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", strokeLinejoin: "round", key: "0" }],
  ["path", { d: "M4 10H14C17.3137 10 20 12.6863 20 16V19", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", key: "1" }],
];

export function withReplyQuote(quote: string | null, text: string): string {
  if (!quote) return text;
  const body = quote.length > QUOTE_MAX ? `${quote.slice(0, QUOTE_MAX).trimEnd()}…` : quote;
  const block = body
    .split("\n")
    .map((line) => `> ${line}`.trimEnd())
    .join("\n");
  return `${block}\n\n${text}`;
}

function focusComposer(): void {
  requestAnimationFrame(() => document.querySelector<HTMLTextAreaElement>(".aui-composer-input")?.focus());
}

export function ClawReplyButton(): ReactElement | null {
  const t = useT();
  const aui = useAui();
  const thread = useClawThread();
  if (!thread?.current || thread.readOnly) return null;
  const reply = () => {
    const text = aui
      .message()
      .getState()
      .content.map((part) => (part.type === "text" ? part.text : ""))
      .join("\n")
      .trim();
    if (!text) return;
    useClawStore.setState({ replyQuote: text });
    focusComposer();
  };
  return (
    <TooltipIconButton tooltip={t("claw.composer.reply")} aria-label={t("claw.composer.reply")} onClick={reply} data-claw-reply="">
      <HugeiconsIcon icon={ReplyIcon} strokeWidth={1.75} className="size-icon" />
    </TooltipIconButton>
  );
}

function useCanAskAgain(): boolean {
  const thread = useClawThread();
  const idle = useClawStore((state) => {
    const status = state.status;
    return Boolean(status?.running && !status.turn.active && status.queue.length === 0);
  });
  return Boolean(thread?.current && !thread.readOnly) && idle;
}

/** On the newest reply only: the agent answers the last message once more. */
export function ClawAgainButton(): ReactElement | null {
  const t = useT();
  const can = useCanAskAgain();
  const last = useAuiState(({ message, thread }) => {
    if (thread.messages.at(-1)?.id !== message.id) return false;
    const custom = message.metadata?.custom as { claw?: { delivery?: unknown; unfinished?: boolean } } | undefined;
    // A cut-off reply has its own Retry, which goes on from where it stopped.
    return !(custom?.claw?.delivery || custom?.claw?.unfinished);
  });
  if (!can || !last) return null;
  const label = t("messageActions.refresh");
  return (
    <TooltipIconButton
      tooltip={label}
      aria-label={label}
      onClick={() => void answerClawAgain().catch((error: unknown) => toast.error(String((error as Error).message)))}
      data-claw-again=""
    >
      <HugeiconsIcon icon={Refresh01Icon} strokeWidth={1.75} className="size-icon" />
    </TooltipIconButton>
  );
}

export function ClawEditButton(): ReactElement | null {
  const t = useT();
  const can = useCanAskAgain();
  if (!can) return null;
  const label = t("messageActions.edit");
  return (
    <ActionBarPrimitive.Edit asChild={true}>
      <TooltipIconButton tooltip={label} aria-label={label} data-claw-edit="">
        <HugeiconsIcon icon={Edit03Icon} strokeWidth={1.75} className="size-icon" />
      </TooltipIconButton>
    </ActionBarPrimitive.Edit>
  );
}

export function useHasClawReply(): boolean {
  const current = Boolean(useClawThread()?.current);
  const quoted = useClawStore((state) => Boolean(state.replyQuote));
  return current && quoted;
}

export function ClawReplyChip(): ReactElement | null {
  const t = useT();
  const thread = useClawThread();
  const quote = useClawStore((state) => state.replyQuote);
  if (!quote || !thread?.current) return null;
  const clear = () => useClawStore.setState({ replyQuote: null });
  const clearLabel = t("claw.composer.replyClear");
  return (
    <div
      className="mx-0.75 mt-0.75 mb-1 flex items-center gap-2.25 rounded-[18px] bg-[rgb(0_0_0_/_0.08)] py-[calc(7.5px*var(--ui-space-scale,1))] pr-[calc(7.5px*var(--ui-space-scale,1))] pl-3 text-ui-15 leading-[1.28] text-foreground/70 dark:bg-[rgb(255_255_255_/_0.06)]"
      data-claw-reply-chip=""
    >
      <HugeiconsIcon
        icon={ReplyIcon}
        strokeWidth={1.75}
        className="size-4 shrink-0 text-muted-foreground"
      />
      <p className="line-clamp-2 min-w-0 flex-1 pr-1.5 whitespace-pre-wrap break-words">{quote}</p>
      <button
        type="button"
        onClick={clear}
        aria-label={clearLabel}
        title={clearLabel}
        className="flex size-5.5 shrink-0 cursor-pointer items-center justify-center rounded-full bg-background text-foreground/80 transition-colors hover:text-foreground dark:bg-[rgb(255_255_255_/_0.1)] dark:hover:bg-[rgb(255_255_255_/_0.16)]"
      >
        <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3.75" />
      </button>
    </div>
  );
}
