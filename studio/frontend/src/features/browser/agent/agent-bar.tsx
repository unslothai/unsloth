// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ApprovalActions,
  ApprovalCard,
  ApprovalCode,
  ApprovalDetails,
  ApprovalSentence,
  ApprovalWarning,
} from "@/components/approval-card";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { InternetGlyph } from "@/lib/internet-icon";
import { isLookalikeHost, reviewText } from "@/lib/review-text";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import { useBrowserStore } from "../store";
import { normalizeSitePattern, scriptSiteRule } from "./permissions";
import { type AgentStep, IDLE_AGENT, answerQuestion, stopBrowserAgent, useBrowserAgentStore } from "./agent-store";

const NAMED_STEPS = new Set<AgentStep["kind"]>(["open", "find", "click", "type", "select", "press"]);

/** "Always allow" remembers the button or field name for these, not where the form goes. */
const BY_NAME = new Set(["signIn", "submit", "click"]);

export function AgentBar({ activeTabId }: { activeTabId: string | null }) {
  const t = useT();
  const scopeId = useId();
  const chat = useBrowserStore((state) => state.chat);
  const { tabId, working, step, runKey, stoppedRun, question } = useBrowserAgentStore((state) => state.chats[chat] ?? IDLE_AGENT);
  // Stop between calls must stop the next one before it starts.
  const running = working || (!!runKey && stoppedRun !== runKey);
  const [readId, setReadId] = useState<number | null>(null);
  const script = question?.ask === "script";
  const site = (script && normalizeSitePattern(question.host)) || question?.host || "";
  const permissions = useBrowserAgentStore((state) => state.permissions);
  const siteRule = script ? scriptSiteRule(`https://${site}`, permissions)?.rule : undefined;
  // A rule from Settings also covers subdomains; one saved here does not.
  const scope = siteRule && !siteRule.hostOnly ? `${site}, *.${site}` : site;
  const unread = Boolean(question && (script || question.text) && readId !== question.id);
  const doing =
    working && step && (step.detail || !NAMED_STEPS.has(step.kind))
      ? t(`browser.agent.step.${step.kind}`, { detail: step.detail })
      : t("browser.agent.working");
  if (!question && !(running && tabId === activeTabId)) return null;
  const stop = (
    <Button type="button" size="xs" className={question ? "-my-1" : undefined} variant={question ? "ghost" : "outline"} onClick={() => stopBrowserAgent(chat)}>
      {t("browser.agent.stop")}
    </Button>
  );
  if (question) {
    return (
      <div className="min-h-0 overflow-y-auto border-t border-border/70 p-2">
        <ApprovalCard
          key={question.id}
          compact={true}
          icon={<InternetGlyph />}
          context={question.host ? reviewText(question.host) : t("approvalCard.where.history")}
          aside={stop}
          title={
            <ApprovalSentence
              id={`browser.agent.ask.${question.ask}`}
              values={{ host: question.host, name: question.name }}
            />
          }
        >
          {script ? (
            <Preview text={question.detail} code={true} onRead={() => setReadId(question.id)} />
          ) : question.detail ? (
            <ApprovalDetails text={question.detail} />
          ) : null}
          {question.text ? <Preview text={question.text} onRead={() => setReadId(question.id)} /> : null}
          {isLookalikeHost(question.host) ? (
            <ApprovalWarning>{t("approvalCard.lookalike")}</ApprovalWarning>
          ) : null}
          <ApprovalActions>
            {question.always ? (
              <Button
                type="button"
                size="sm"
                variant="outline"
                className="me-auto"
                aria-describedby={scopeId}
                disabled={unread}
                onClick={() => answerQuestion(question.id, true, true)}
              >
                {t("browser.agentSettings.alwaysAllow")}
              </Button>
            ) : null}
            <div className="ms-auto flex flex-wrap items-center justify-end gap-2">
              <Button type="button" size="sm" variant="outline" onClick={() => answerQuestion(question.id, false)}>
                {t("browser.agent.deny")}
              </Button>
              <Button
                type="button"
                size="sm"
                variant="dark"
                disabled={unread}
                onClick={() => answerQuestion(question.id, true)}
              >
                {t("browser.agent.allow")}
              </Button>
            </div>
          </ApprovalActions>
          {question.always ? (
            <p id={scopeId} className="text-ui-12 text-muted-foreground">
              <ApprovalSentence
                id={
                  script
                    ? siteRule && siteRule.browsing !== "allow"
                      ? "approvalCard.always.scriptOnly"
                      : "approvalCard.always.script"
                    : question.ask === "history"
                      ? "approvalCard.always.history"
                      : BY_NAME.has(question.ask)
                        ? "approvalCard.always.browserNamed"
                        : "approvalCard.always.browser"
                }
                values={{ host: scope }}
              />
            </p>
          ) : null}
        </ApprovalCard>
      </div>
    );
  }
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex shrink-0 flex-wrap items-center gap-2 border-t border-border/70 bg-wash-5 px-3 py-1.5 text-ui-12"
    >
      <Spinner className="size-3.5 text-muted-foreground" />
      <p className="min-w-0 flex-[1_1_12rem] truncate font-medium leading-tight text-foreground">{doing}</p>
      {stop}
    </div>
  );
}

/** Text past the fold can't be approved unseen. */
function Preview({ text, code = false, onRead }: { text: string; code?: boolean; onRead: () => void }) {
  const box = useRef<HTMLPreElement>(null);
  const check = useCallback(() => {
    const el = box.current;
    // A hidden box has no height: unread.
    if (el && el.clientHeight > 0 && el.scrollTop + el.clientHeight >= el.scrollHeight - 2) onRead();
  }, [onRead]);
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
      // The max height ends mid-line, so text that goes on looks cut off.
      className={`max-h-[10.75lh] overflow-auto whitespace-pre-wrap rounded-lg bg-muted px-2 py-1 text-ui-11 text-foreground ${code ? "break-all font-mono" : "break-words font-sans"}`}
    >
      <ApprovalCode text={reviewText(text)} language={code ? "javascript" : null} />
    </pre>
  );
}
