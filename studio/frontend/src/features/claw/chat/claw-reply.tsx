// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAui } from "@assistant-ui/react";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { ReactElement } from "react";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { useT } from "@/i18n";
import { useClawThread } from "../claw-thread-context";
import { useClawStore } from "../store";

const QUOTE_MAX = 600;

// Arrow back, then the tail curving down: the reply mark Gemini and mail apps use.
const ReplyIcon: IconSvgElement = [
  ["path", { d: "M9 5L4 10L9 15", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", strokeLinejoin: "round", key: "0" }],
  ["path", { d: "M4 10H14C17.3137 10 20 12.6863 20 16V19", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", key: "1" }],
];

/** The reply as sent: the quoted text as a Markdown block quote above what was typed. */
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

export function ClawReplyChip(): ReactElement | null {
  const t = useT();
  const thread = useClawThread();
  const quote = useClawStore((state) => state.replyQuote);
  if (!quote || !thread?.current) return null;
  return (
    <div
      className="mx-3.5 mt-3.5 flex items-center gap-3 rounded-[20px] bg-[rgb(0_0_0_/_0.05)] py-3 pr-2.5 pl-4.5 text-ui-15 leading-normal text-foreground/70 dark:bg-[rgb(255_255_255_/_0.06)]"
      data-claw-reply-chip=""
    >
      <HugeiconsIcon icon={ReplyIcon} strokeWidth={1.75} className="size-4 shrink-0 text-muted-foreground" />
      <p className="line-clamp-2 min-w-0 flex-1 whitespace-pre-wrap break-words">{quote}</p>
      <button
        type="button"
        onClick={() => useClawStore.setState({ replyQuote: null })}
        aria-label={t("claw.composer.replyClear")}
        title={t("claw.composer.replyClear")}
        className="flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full bg-background text-foreground/80 transition-colors hover:text-foreground dark:bg-[rgb(255_255_255_/_0.1)] dark:hover:bg-[rgb(255_255_255_/_0.16)]"
      >
        <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3.5" />
      </button>
    </div>
  );
}
