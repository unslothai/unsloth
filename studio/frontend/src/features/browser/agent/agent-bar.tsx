// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { useCallback, useEffect, useRef, useState } from "react";
import { useBrowserStore } from "../store";
import { type AgentStep, IDLE_AGENT, answerQuestion, stopBrowserAgent, useBrowserAgentStore } from "./agent-store";

const NAMED_STEPS = new Set<AgentStep["kind"]>(["open", "find", "click", "type", "select", "press"]);

/** Above the agent's tab while it works in the chat on screen: what it is doing, its questions, and Stop. */
export function AgentBar({ activeTabId }: { activeTabId: string | null }) {
  const t = useT();
  const chat = useBrowserStore((state) => state.chat);
  const { tabId, working, step, runKey, stoppedRun, question } = useBrowserAgentStore((state) => state.chats[chat] ?? IDLE_AGENT);
  // The whole run, not just each action: Stop between calls stops the next one before it starts.
  const running = working || (!!runKey && stoppedRun !== runKey);
  const [readId, setReadId] = useState<number | null>(null);
  const script = question?.ask === "script";
  const unread = Boolean(question && (script || question.text) && readId !== question.id);
  const doing =
    working && step && (step.detail || !NAMED_STEPS.has(step.kind))
      ? t(`browser.agent.step.${step.kind}`, { detail: step.detail })
      : t("browser.agent.working");
  if (!question && !(running && tabId === activeTabId)) return null;
  return (
    <div
      role={question ? "alertdialog" : "status"}
      aria-live="polite"
      className="flex shrink-0 flex-wrap items-center gap-2 border-t border-border/70 bg-wash-5 px-3 py-1.5 text-ui-12"
    >
      {question ? null : <Spinner className="size-3.5 text-muted-foreground" />}
      <div className={question?.text ? "w-full min-w-0" : "min-w-0 flex-[1_1_12rem]"}>
        <p className="truncate font-medium leading-tight text-foreground">
          {question ? t(`browser.agent.ask.${question.ask}`, { host: question.host, name: question.name }) : doing}
        </p>
        {question && script ? (
          <Preview key={question.id} text={question.detail} code={true} onRead={() => setReadId(question.id)} />
        ) : question?.detail ? (
          <p className="truncate text-ui-11 leading-tight text-muted-foreground" title={question.detail}>
            {question.detail}
          </p>
        ) : null}
        {question?.text ? <Preview key={question.id} text={question.text} onRead={() => setReadId(question.id)} /> : null}
      </div>
      <div className="ml-auto flex flex-wrap items-center justify-end gap-2">
        {/* Stop ends the run, so it stands apart from the answers, which run least to most permissive. */}
        <Button type="button" size="xs" variant="outline" onClick={() => stopBrowserAgent(chat)}>
          {t("browser.agent.stop")}
        </Button>
        {question ? (
          <>
            <span aria-hidden={true} className="h-4 w-px bg-border" />
            <Button type="button" size="xs" variant="ghost" onClick={() => answerQuestion(question.id, false)}>
              {t("browser.agent.deny")}
            </Button>
            <Button
              type="button"
              size="xs"
              disabled={unread}
              onClick={() => answerQuestion(question.id, true)}
            >
              {t("browser.agent.allow")}
            </Button>
            {question.always ? (
              <Button
                type="button"
                size="xs"
                variant="outline"
                disabled={unread}
                onClick={() => answerQuestion(question.id, true, true)}
              >
                {t("browser.agentSettings.alwaysAllow")}
              </Button>
            ) : null}
          </>
        ) : null}
      </div>
    </div>
  );
}

/** `onRead` once the end has been on screen: a script or message past the fold can't be approved unseen. */
function Preview({ text, code = false, onRead }: { text: string; code?: boolean; onRead: () => void }) {
  const box = useRef<HTMLPreElement>(null);
  const check = useCallback(() => {
    const el = box.current;
    // Hidden, it has no height and nothing of it was read.
    if (el && el.clientHeight > 0 && el.scrollTop + el.clientHeight >= el.scrollHeight - 2) onRead();
  }, [onRead]);
  // Also when the panel opens or widens: text that fits then has nothing left to scroll.
  useEffect(() => {
    if (!box.current) return;
    const observer = new ResizeObserver(check);
    observer.observe(box.current);
    return () => observer.disconnect();
  }, [check]);
  return (
    <pre
      ref={box}
      dir={code ? undefined : "auto"}
      tabIndex={0}
      onScroll={check}
      // Ends mid-line, so a text that goes on looks cut off.
      className={`mt-1 max-h-[10.75lh] overflow-auto whitespace-pre-wrap rounded-lg bg-muted px-2 py-1 text-ui-11 text-foreground ${code ? "break-all font-mono" : "break-words font-sans"}`}
    >
      {text}
    </pre>
  );
}
