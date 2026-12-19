// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ToolFallback } from "@/components/assistant-ui/tool-fallback";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import {
  askUserChosen,
  askUserOptions,
  askUserShown,
  markAskUserLiteralReply,
  takeAskUserLiteralReply,
} from "@/features/chat";
import { COMPOSER_INPUT_SELECTOR } from "@/features/settings";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  type ToolCallMessagePartComponent,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import {
  CheckmarkCircle02Icon,
  MessageQuestionIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { memo, useEffect, useRef, useState } from "react";
import { toolArgText } from "./tool-arg-text";

function visibleComposerForm(): HTMLFormElement | undefined {
  return [
    ...document.querySelectorAll<HTMLFormElement>("form.aui-composer-root"),
  ].find(
    (element) =>
      element.offsetParent !== null &&
      !element.closest('[aria-hidden="true"], [inert]'),
  );
}

const AskUserToolUIImpl: ToolCallMessagePartComponent = (props) => {
  const { args, result, status } = props;
  const t = useT();
  const aui = useAui();
  const [sent, setSent] = useState<string | null>(null);
  const injected = useRef<string | null>(null);
  const keptDraft = useRef<string | null>(null);
  const question = toolArgText((args as { question?: unknown })?.question);
  const options = askUserOptions((args as { options?: unknown })?.options);
  const isRunning = status?.type === "running";
  const threadRunning = useAuiState(({ thread }) => thread.isRunning);
  const dictating = useAuiState(
    ({ thread }) => thread.composer.dictation != null,
  );
  // The user's reply to this question: the next message on this branch, when it is theirs.
  const answer = useAuiState(({ thread, message }) => {
    const index = thread.messages.findIndex((m) => m.id === message.id);
    const next = index >= 0 ? thread.messages[index + 1] : undefined;
    if (!next || next.role !== "user") return null;
    return next.content
      .map((part) => (part.type === "text" ? part.text : ""))
      .join("")
      .trim();
  });
  const isLast = useAuiState(({ message }) => message.isLast);

  // The reply has gone out: give back what the user was typing, unless they started something new.
  useEffect(() => {
    if (answer === null) return;
    const draft = keptDraft.current;
    keptDraft.current = null;
    injected.current = null;
    if (!draft?.trim()) return;
    const composer = aui.thread().composer();
    if (!composer.getState().text.trim()) composer.setText(draft);
  }, [answer, aui]);

  // A send the composer refused or parked leaves the question open again.
  useEffect(() => {
    if (sent === null) return;
    const timer = window.setTimeout(() => setSent(null), 2000);
    return () => window.clearTimeout(timer);
  }, [sent]);

  if (!isRunning && result != null && !askUserShown(result)) {
    return <ToolFallback {...props} />;
  }

  const answerable =
    !isRunning &&
    askUserShown(result) &&
    isLast &&
    !threadRunning &&
    !dictating &&
    answer === null &&
    sent === null;
  const chosen = askUserChosen(options, answer ?? sent);

  const choose = (option: string) => {
    const form = visibleComposerForm();
    if (!answerable || !form) return;
    // The thread's composer: inside a message, aui.composer() is that message's edit composer.
    const composer = aui.thread().composer();
    const text = composer.getState().text;
    // Only the choice is sent; an unfinished draft waits in keptDraft. A parked or refused earlier
    // choice still in the composer is replaced, and the draft kept then stays kept.
    if (injected.current === null || text.trim() !== injected.current) {
      keptDraft.current = text;
    }
    injected.current = option;
    composer.setText(option);
    setSent(option);
    // Two frames, so the composer has rendered the text it now sends.
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        markAskUserLiteralReply();
        form.requestSubmit();
        // A submit that never ran must not turn the next typed command into a reply.
        takeAskUserLiteralReply();
      }),
    );
  };

  return (
    <div
      className="my-2 w-full max-w-xl rounded-xl border bg-card p-3 text-card-foreground shadow-xs"
      data-slot="ask-user"
    >
      <div className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">
        <HugeiconsIcon icon={MessageQuestionIcon} className="size-3.5" />
        <span>{t("askUser.label")}</span>
        {isRunning ? <Spinner className="ml-1 size-3" /> : null}
      </div>
      {question ? (
        <p className="mb-2.5 text-sm font-medium leading-snug">{question}</p>
      ) : null}
      <div className="flex flex-col gap-1.5">
        {options.map((option, index) => {
          const picked = index === chosen;
          return (
            <Button
              key={option}
              type="button"
              variant="outline"
              size="sm"
              disabled={!answerable}
              onClick={() => choose(option)}
              className={cn(
                "h-auto min-h-8 justify-start whitespace-normal py-1.5 text-left font-normal disabled:opacity-100",
                picked && "border-primary bg-primary/5",
                !answerable && !picked && "text-muted-foreground",
              )}
              data-chosen={picked || undefined}
            >
              <span className="w-4 shrink-0 text-xs tabular-nums text-muted-foreground">
                {index + 1}
              </span>
              <span className="min-w-0 flex-1 break-words">{option}</span>
              {picked ? (
                <HugeiconsIcon
                  icon={CheckmarkCircle02Icon}
                  className="size-4 shrink-0 text-primary"
                />
              ) : null}
            </Button>
          );
        })}
      </div>
      {answerable ? (
        <div className="mt-2 flex items-center justify-between gap-3 text-xs text-muted-foreground">
          <button
            type="button"
            className="hover:text-foreground"
            onClick={() =>
              document
                .querySelector<HTMLTextAreaElement>(COMPOSER_INPUT_SELECTOR)
                ?.focus()
            }
          >
            {t("askUser.typeOwn")}
          </button>
          <button
            type="button"
            className="hover:text-foreground"
            data-slot="ask-user-skip"
            onClick={() => choose(t("askUser.skipMessage"))}
          >
            {t("askUser.skip")}
          </button>
        </div>
      ) : null}
    </div>
  );
};

export const AskUserToolUI = memo(
  AskUserToolUIImpl,
) as unknown as ToolCallMessagePartComponent;
AskUserToolUI.displayName = "AskUserToolUI";
