// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef, useState } from "react";
import { useAui, useAuiState } from "@assistant-ui/react";
import { CircleHelp, PencilLine, ArrowRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import { authFetch } from "@/features/auth";
import { useChatActive } from "../runtime-provider";
import { RESUME_CHAT_EVENT } from "./resume-conversation";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";

type Question = {
  id: string;
  batch_id: string;
  question: string;
  options: string[];
  blocking: number;
  answer: string | null;
  skipped: number;
  received: number;
};

/** Saved on the backend; only unsubmitted drafts belong to this mounted UI. */
export function UserQuestions() {
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const active = useChatActive();
  return active && threadId ? (
    <QuestionsForThread key={threadId} threadId={threadId} />
  ) : null;
}

function QuestionsForThread({ threadId }: { threadId: string }) {
  const aui = useAui();
  const [questions, setQuestions] = useState<Question[]>([]);
  const [index, setIndex] = useState(0);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [selections, setSelections] = useState<
    Record<string, number | undefined>
  >({});
  const [skips, setSkips] = useState<Record<string, boolean>>({});
  const [collapsed, setCollapsed] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const alive = useRef(true);
  const knownQuestionIds = useRef(new Set<string>());
  const resumeAfterAnswer = useRef(new Set<string>());
  const localRunning = useAuiState(({ thread }) => thread.isRunning);
  const serverRunning = useChatRuntimeStore((s) =>
    Boolean(s.runningByThreadId[threadId]),
  );
  const running = localRunning || serverRunning;
  const refreshRef = useRef<() => Promise<Question[]>>(async () => []);
  useEffect(() => {
    alive.current = true;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const refresh = async () => {
      const response = await authFetch(
        `/api/inference/questions?${new URLSearchParams({ thread_id: threadId })}`,
        { signal: controller.signal },
      );
      if (!response.ok) throw new Error("Could not load questions");
      const data = (await response.json()) as { questions: Question[] };
      if (!controller.signal.aborted) {
        const fresh = data.questions.findIndex(
          (q) => q.answer === null && !knownQuestionIds.current.has(q.id),
        );
        knownQuestionIds.current = new Set(data.questions.map((q) => q.id));
        setQuestions(data.questions);
        if (fresh >= 0) setIndex(0);
      }
      return data.questions;
    };
    refreshRef.current = refresh;
    const poll = async () => {
      try {
        await refresh();
      } catch {
        /* A transient poll failure must not discard a draft. */
      }
      if (!controller.signal.aborted)
        timer = setTimeout(() => void poll(), 1500);
    };
    void poll();
    return () => {
      alive.current = false;
      controller.abort();
      clearTimeout(timer);
    };
  }, [threadId]);
  useEffect(() => {
    if (running || !resumeAfterAnswer.current.size) return;
    let cancelled = false;
    void refreshRef
      .current()
      .then((rows) => {
        if (cancelled) return;
        const needsTurn = rows.some(
          (q) => resumeAfterAnswer.current.has(q.id) && !q.received,
        );
        resumeAfterAnswer.current.clear();
        if (needsTurn)
          window.dispatchEvent(
            new CustomEvent(RESUME_CHAT_EVENT, { detail: threadId }),
          );
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [running, threadId]);
  const batchId = questions.find((q) => q.answer === null)?.batch_id;
  const visible = questions.filter((q) => q.batch_id === batchId);
  const current = visible[Math.min(index, visible.length - 1)];
  if (!current) return null;
  const selected = selections[current.id];
  const customAnswer = drafts[current.id] ?? "";
  const answer =
    selected === undefined ? customAnswer : current.options[selected];
  const submit = async (skipped: boolean, commit = true) => {
    if (sending || (current.answer !== null && !current.skipped)) return;
    const staged = visible.map((q) => ({
      id: q.id,
      answer:
        q.id === current.id
          ? answer
          : selections[q.id] === undefined
            ? (drafts[q.id] ?? q.answer ?? "")
            : q.options[selections[q.id]!],
      skipped:
        q.id === current.id ? skipped : (skips[q.id] ?? Boolean(q.skipped)),
    }));
    setSkips({ ...skips, [current.id]: skipped });
    if (skipped) {
      setSelections({ ...selections, [current.id]: undefined });
      setDrafts({ ...drafts, [current.id]: "" });
    }
    const next = staged.findIndex((q) => !q.skipped && !q.answer.trim());
    if (!commit) {
      setIndex(next >= 0 ? next : Math.min(index + 1, visible.length - 1));
      return;
    }
    if (next >= 0) {
      setIndex(next);
      return;
    }
    setSending(true);
    setError("");
    try {
      const response = await authFetch(
        `/api/inference/questions/batches/${encodeURIComponent(current.batch_id)}/answers`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ thread_id: threadId, answers: staged }),
        },
      );
      if (!response.ok)
        throw new Error(
          response.status === 409
            ? "This question was already answered in another tab."
            : "Could not send your answer. Try again.",
        );
      if (!alive.current) return;
      await refreshRef.current();
      // Active loops read answers before their next model call. An idle chat needs a new turn.
      if (
        !aui.thread().getState().isRunning &&
        !useChatRuntimeStore.getState().runningByThreadId[threadId]
      ) {
        window.dispatchEvent(
          new CustomEvent(RESUME_CHAT_EVENT, { detail: threadId }),
        );
      } else {
        for (const q of staged) resumeAfterAnswer.current.add(q.id);
      }
      setIndex(0);
    } catch (failure) {
      if (alive.current)
        setError(
          failure instanceof Error ? failure.message : "Could not send answer",
        );
    } finally {
      if (alive.current) setSending(false);
    }
  };
  return (
    <section
      aria-label="Agent questions"
      className="mb-3 max-h-[min(60dvh,32rem)] overflow-y-auto rounded-[24px] border border-border bg-card px-3 py-4 text-card-foreground"
    >
      <div className="mb-5 flex items-center justify-between gap-2 px-2 text-sm text-muted-foreground">
        <button
          type="button"
          onClick={() => setCollapsed(!collapsed)}
          aria-expanded={!collapsed}
          className="font-medium focus-visible:outline-ring"
        >
          <span className="inline-flex items-center gap-2">
            <CircleHelp aria-hidden="true" className="size-4" />
            Question
          </span>
        </button>
        <div className="flex items-center gap-2">
          {!collapsed && (
            <>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                aria-label="Previous question"
                disabled={index <= 0}
                onClick={() => setIndex(Math.max(0, index - 1))}
              >
                ‹
              </Button>
              <span aria-live="polite">
                {Math.min(index + 1, visible.length)} of {visible.length}
              </span>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                aria-label="Next question"
                disabled={index >= visible.length - 1}
                onClick={() => setIndex(index + 1)}
              >
                ›
              </Button>
            </>
          )}
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label={collapsed ? "Expand questions" : "Minimize questions"}
            onClick={() => setCollapsed(!collapsed)}
          >
            {collapsed ? "+" : "×"}
          </Button>
        </div>
      </div>
      {!collapsed && (
        <div key={current.id}>
          <p
            id={`question-${current.id}`}
            className="mb-4 whitespace-pre-wrap px-2 text-sm font-semibold"
          >
            {current.question}
          </p>
          {current.answer !== null && !current.skipped ? (
            <p className="whitespace-pre-wrap text-sm text-muted-foreground">
              {current.skipped ? "Skipped" : current.answer} ·{" "}
              {current.received ? "Received by agent" : "Submitted"}
            </p>
          ) : (
            <>
              {(Boolean(current.skipped) || skips[current.id]) && (
                <p className="mb-2 px-2 text-xs text-muted-foreground">
                  Skipped · You can still answer this question.
                </p>
              )}
              <div
                role="group"
                aria-labelledby={`question-${current.id}`}
                className="space-y-1"
              >
                {current.options.map((option, i) => (
                  <button
                    key={`${i}-${option}`}
                    type="button"
                    aria-pressed={selected === i}
                    disabled={sending}
                    onClick={() => {
                      setSelections({ ...selections, [current.id]: i });
                      setSkips({ ...skips, [current.id]: false });
                    }}
                    className={`flex w-full items-start gap-3 rounded-xl px-3 py-2 text-left text-sm hover:bg-muted focus-visible:outline-2 focus-visible:outline-ring ${selected === i ? "bg-muted text-foreground" : ""}`}
                  >
                    <span className="rounded border border-border px-2 text-muted-foreground">
                      {i + 1}
                    </span>
                    <span className="flex-1">{option}</span>
                    {selected === i && (
                      <ArrowRight aria-hidden="true" className="size-4" />
                    )}
                  </button>
                ))}
              </div>
              <div className="mt-3 flex items-center gap-2 rounded-2xl border border-transparent px-2 py-1 focus-within:border-ring">
                <PencilLine
                  aria-hidden="true"
                  className="size-4 shrink-0 text-muted-foreground"
                />
                <textarea
                  aria-label="Write your own response"
                  placeholder="Or write your own response"
                  rows={1}
                  maxLength={8000}
                  disabled={sending}
                  value={customAnswer}
                  onChange={(e) => {
                    setDrafts({ ...drafts, [current.id]: e.target.value });
                    setSkips({ ...skips, [current.id]: false });
                    setSelections({ ...selections, [current.id]: undefined });
                  }}
                  onKeyDown={(e) => {
                    e.stopPropagation();
                    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                      e.preventDefault();
                      void submit(Boolean(skips[current.id]) && !answer.trim());
                    }
                  }}
                  className="h-8 min-h-0 min-w-0 flex-1 resize-none bg-transparent px-2 py-1 text-sm text-foreground outline-none placeholder:text-muted-foreground"
                />
                <div className="flex shrink-0 items-center gap-2">
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    disabled={sending}
                    onClick={() => void submit(true, false)}
                  >
                    Skip
                  </Button>
                  <Button
                    type="button"
                    size="sm"
                    disabled={sending || (!answer.trim() && !skips[current.id])}
                    onClick={() =>
                      void submit(Boolean(skips[current.id]) && !answer.trim())
                    }
                  >
                    {sending
                      ? "Sending…"
                      : visible.some(
                            (q) =>
                              q.id !== current.id &&
                              !(skips[q.id] ?? q.skipped) &&
                              !(
                                selections[q.id] === undefined
                                  ? (drafts[q.id] ?? q.answer)
                                  : q.options[selections[q.id]!]
                              )?.trim(),
                          )
                        ? "Next"
                        : visible.length > 1
                          ? "Send all"
                          : "Send"}
                  </Button>
                </div>
              </div>
            </>
          )}
          {error && (
            <p role="alert" className="mt-2 text-sm text-destructive">
              {error}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
