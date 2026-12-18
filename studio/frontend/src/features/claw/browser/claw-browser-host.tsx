// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { chatKeyOfThread } from "@/features/browser";
import {
  askBrowserQuestion,
  registerBrowserHost,
  settleBrowserQuestion,
  unregisterBrowserHost,
} from "../api";
import { onClawEffect } from "../store";

const HEARTBEAT_MS = 10_000;

type Question = { id: number; ask: string; host: string; name: string; detail: string };

/** The gate's question as one line for Telegram and the tray (backend texts are English). */
function questionText(question: Question): string {
  const host = question.host || "this site";
  switch (question.ask) {
    case "open":
      return `Open ${host}?`;
    case "signIn":
      return `Sign in to ${host}?`;
    case "submit":
      return `Submit a form on ${host}?`;
    case "click":
      return question.name ? `Click "${question.name}" on ${host}?` : `Click on ${host}?`;
    case "history":
      return "Read your browsing history?";
    case "script":
      return `Run a script on ${host}?`;
    case "pointer":
      return `Use the pointer on ${host}?`;
    default:
      return `${question.ask} ${host}?`;
  }
}

/** While the Claw window is open, the claw's browser tools run in its browser panel: this tab
 * registers as the claw's browser host, runs the actions the claw sends, and lets the panel's
 * questions be answered from the tray or Telegram too. */
export function ClawBrowserHost(): null {
  useEffect(() => {
    const hostId = crypto.randomUUID();
    let live = true;
    // Actions in flight, by the thread of the turn that sent them (stopped when it finishes),
    // and each thread's run keys, whose agent bar ends with the turn.
    const running = new Map<string, Set<AbortController>>();
    const runKeys = new Map<string, Set<string>>();
    // Panel questions the broker knows: question id -> its approval key, and back.
    const keyOf = new Map<number, string>();
    const questionOf = new Map<string, number>();
    const watched = new Set<string>();
    let unsubscribe: (() => void) | null = null;

    const register = () => {
      if (live) void registerBrowserHost(hostId).catch(() => undefined);
    };
    register();
    const timer = window.setInterval(register, HEARTBEAT_MS);
    const onPageHide = () => void unregisterBrowserHost(hostId, true);
    window.addEventListener("pagehide", onPageHide);

    const agent = import("@/features/browser/agent/agent-store");
    const executor = import("@/features/browser/agent/executor");

    // A question in a claw chat goes to the broker; one that clears here settles there.
    void agent.then(({ useBrowserAgentStore, liveChat }) => {
      if (!live) return;
      const seen = new Map<string, number | null>();
      unsubscribe = useBrowserAgentStore.subscribe((state) => {
        for (const chat of watched) {
          const question = state.chats[liveChat(chat)]?.question ?? null;
          const before = seen.get(chat) ?? null;
          if ((question?.id ?? null) === before) continue;
          seen.set(chat, question?.id ?? null);
          if (before !== null && keyOf.has(before)) {
            const key = keyOf.get(before) as string;
            keyOf.delete(before);
            questionOf.delete(key);
            void settleBrowserQuestion(key, "dismissed").catch(() => undefined);
          }
          if (question) {
            const id = question.id;
            void askBrowserQuestion({
              host_id: hostId,
              question_id: id,
              ask: question.ask,
              host: question.host,
              name: question.name,
              prompt: questionText(question),
              detail: question.detail,
              thread_id: chat.startsWith("single:") ? chat.slice("single:".length) : null,
            }).then(
              ({ key, decision }) => {
                // A job or heartbeat set to refuse what needs approval: denied, nobody asked.
                if (key === null || decision === "deny") {
                  void agent.then(({ answerQuestion }) => answerQuestion(id, false));
                  return;
                }
                keyOf.set(id, key);
                questionOf.set(key, id);
              },
              () => undefined,
            );
          }
        }
      });
    });

    const off = onClawEffect((effect) => {
      if (effect.kind === "browserAction") {
        const event = effect.event as {
          host_id?: string;
          action?: unknown;
          turn?: { run_key?: string; thread_id?: string; user_text?: string; full_access?: boolean };
        };
        if (event.host_id !== hostId || !event.turn?.thread_id) return;
        const turn = event.turn;
        const threadId = turn.thread_id as string;
        const chat = chatKeyOfThread(threadId);
        watched.add(chat);
        const runKey = turn.run_key ?? threadId;
        runKeys.set(threadId, (runKeys.get(threadId) ?? new Set()).add(runKey));
        const controller = new AbortController();
        const set = running.get(threadId) ?? new Set();
        set.add(controller);
        running.set(threadId, set);
        void executor.then(({ parseBrowserAction, runBrowserAction }) => {
          const action = parseBrowserAction(event.action);
          if (!action) return;
          void runBrowserAction(action, {
            runKey,
            chat,
            scope: threadId,
            userText: turn.user_text ?? "",
            // As Chat's Full Access: with "Ask before: Nothing" the panel's gate asks nothing.
            fullAccess: turn.full_access === true,
            temporary: false,
            signal: controller.signal,
          }).finally(() => set.delete(controller));
        });
      } else if ((effect.kind === "turnFinished" || effect.kind === "runEnded") && effect.threadId) {
        for (const controller of running.get(effect.threadId) ?? []) controller.abort();
        running.delete(effect.threadId);
        const ended = runKeys.get(effect.threadId);
        runKeys.delete(effect.threadId);
        if (ended) {
          void agent.then(({ endBrowserAgentRun }) => {
            for (const runKey of ended) endBrowserAgentRun(runKey);
          });
        }
      } else if (effect.kind === "approvalSettled") {
        const id = questionOf.get(effect.key);
        if (id === undefined) return;
        questionOf.delete(effect.key);
        keyOf.delete(id);
        const allow = effect.decision ? effect.decision === "allow" : effect.outcome === "allowed";
        void agent.then(({ answerQuestion }) => answerQuestion(id, allow));
      }
    });

    return () => {
      live = false;
      window.clearInterval(timer);
      window.removeEventListener("pagehide", onPageHide);
      off();
      unsubscribe?.();
      for (const set of running.values()) for (const controller of set) controller.abort();
      void unregisterBrowserHost(hostId).catch(() => undefined);
    };
  }, []);
  return null;
}
