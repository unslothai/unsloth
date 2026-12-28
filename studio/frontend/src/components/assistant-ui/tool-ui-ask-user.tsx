// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ToolFallback } from "@/components/assistant-ui/tool-fallback";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import {
  askUserChosen,
  askUserDrafts,
  askUserOptions,
  askUserShown,
  askUserSkipped,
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
import { flushResourcesSync } from "@assistant-ui/tap";
import { HugeiconsIcon } from "@hugeicons/react";
import { memo, useEffect, useState } from "react";
import { toolArgText } from "./tool-arg-text";

function visibleComposerForm(source: HTMLElement): HTMLFormElement | undefined {
  const root = source.closest(".aui-thread-root") ?? document;
  return [
    ...root.querySelectorAll<HTMLFormElement>("form.aui-composer-root"),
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
  const question = toolArgText((args as { question?: unknown })?.question)
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .join("\n");
  const options = askUserOptions((args as { options?: unknown })?.options);
  const isRunning = status?.type === "running";
  const threadRunning = useAuiState(({ thread }) => thread.isRunning);
  const dictating = useAuiState(
    ({ thread }) => thread.composer.dictation != null,
  );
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
  const skipMessage = t("askUser.skipMessage");
  const cannotAsk = useAuiState(({ thread, message }) => {
    if (message.metadata?.custom?.queued) return true;
    let index = thread.messages.findIndex((m) => m.id === message.id);
    while (index >= 0 && thread.messages[index].role !== "user") index--;
    const asked = index >= 0 ? thread.messages[index].content : [];
    return askUserSkipped(asked.map((part) => (part.type === "text" ? part.text : "")).join(""), skipMessage);
  });

  useEffect(() => {
    if (sent === null) return;
    const timer = window.setTimeout(() => setSent(null), 2000);
    return () => window.clearTimeout(timer);
  }, [sent]);

  if (!askUserShown(result) && (cannotAsk || (!isRunning && result != null))) {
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

  const choose = (source: HTMLElement, option: string) => {
    const form = visibleComposerForm(source);
    if (!answerable || !form) return;
    // aui.composer() inside a message is that message's edit composer, not the thread's.
    const composer = aui.thread().composer();
    const text = composer.getState().text;
    const threadId = aui.threadListItem().getState().id;
    const prior = askUserDrafts.get(form);
    const draft = prior?.threadId === threadId && prior.option === text ? prior.draft : text;
    const reply = { threadId, option, draft };
    askUserDrafts.set(form, reply);
    flushResourcesSync(() => {
      composer.setText(option);
    });
    setSent(option);
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        if (askUserDrafts.get(form) !== reply || composer.getState().text !== option) return;
        markAskUserLiteralReply(() => {
          if (askUserDrafts.get(form) !== reply) return;
          askUserDrafts.delete(form);
          if (composer.getState().text === option) composer.setText(draft);
          setSent(null);
        });
        try {
          form.requestSubmit();
        } finally {
          takeAskUserLiteralReply();
        }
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
        <p className="mb-2.5 whitespace-pre-line text-sm font-medium leading-snug">{question}</p>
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
              onClick={(event) => choose(event.currentTarget, option)}
              className={cn(
                "h-auto min-h-8 justify-start rounded-xl whitespace-normal py-1.5 text-left font-normal disabled:opacity-100",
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
            onClick={(event) =>
              visibleComposerForm(event.currentTarget)
                ?.querySelector<HTMLTextAreaElement>(COMPOSER_INPUT_SELECTOR)
                ?.focus()
            }
          >
            {t("askUser.typeOwn")}
          </button>
          <button
            type="button"
            className="hover:text-foreground"
            data-slot="ask-user-skip"
            onClick={(event) => choose(event.currentTarget, t("askUser.skipMessage"))}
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
