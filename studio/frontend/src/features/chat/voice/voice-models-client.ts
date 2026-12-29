// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { isThreadIncognito } from "@/features/chat/utils/chat-history-storage";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import type { FillerDecision } from "./thinking-filler";
import { voiceSessionHeaders } from "./voice-decide-model";
import {
  publishFillerDecision,
  publishInterjectDecision,
  publishTurnDecision,
} from "./voice-decisions";
import { voiceTrace } from "./voice-trace";

const TIMEOUT_MS = 400;
// Asked while the chat model generates on the same GPU, where a cold call took 500 ms.
const INTERJECT_TIMEOUT_MS = 1500;

// A 503 means the model is not installed; rest that path. A loading model sends Retry-After instead.
const UNAVAILABLE_REST_MS = 60_000;
const unavailableUntil = new Map<string, number>();

export function clearVoiceModelRest(): void {
  unavailableUntil.clear();
}

function restAfter503(res: Response): number {
  const seconds = Number(res.headers.get("Retry-After"));
  return seconds > 0 ? Math.min(seconds * 1000, UNAVAILABLE_REST_MS) : UNAVAILABLE_REST_MS;
}

async function post<T>(path: string, body: unknown, timeoutMs = TIMEOUT_MS): Promise<T | null> {
  if ((unavailableUntil.get(path) ?? 0) > Date.now()) return null;
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  const call = (async () => {
    try {
      const res = await authFetch(`/api/inference/voice/${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...voiceSessionHeaders() },
        body: JSON.stringify(body),
        signal: ctl.signal,
      });
      if (res.status === 503) unavailableUntil.set(path, Date.now() + restAfter503(res));
      if (!res.ok) return null;
      return (await res.json()) as T;
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  })();
  // A fetch the abort never reaches would strand the turn behind it (the reply stays
  // held, nothing is sent), so the caller gets its answer on the clock either way.
  let settle: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<null>((r) => {
    settle = setTimeout(() => r(null), timeoutMs * 2);
  });
  return Promise.race([call, late]).finally(() => clearTimeout(settle));
}

function logFields(): { log: boolean; thread_id: string | null } {
  const threadId = useChatRuntimeStore.getState().activeThreadId ?? null;
  const voice = useVoiceSettingsStore.getState();
  // A temporary chat is never saved, so its transcripts stay out of the voice log too.
  const temporary =
    useChatRuntimeStore.getState().incognito ||
    (threadId !== null && isThreadIncognito(threadId));
  const log =
    // No thread yet (a New Chat's first turn): a row without one would outlive the chat's deletion.
    threadId !== null &&
    voice.voiceLogEnabled &&
    !temporary &&
    !voice.voiceLogOptOutThreadIds.includes(threadId);
  return { log, thread_id: threadId };
}

export function reportLayaOutcome(
  id: string | null | undefined,
  outcome: string,
  detail?: Record<string, unknown>,
): void {
  if (!id) return;
  voiceTrace("laya.outcome", { id, outcome, ...detail });
  void authFetch("/api/inference/voice/outcome", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id, outcome, detail: detail ?? null }),
  }).catch(() => {});
}

const TURN_WARM_MAX_MS = 120_000;

// Settles once the turn model answers, or cannot (none configured, an error): never rejects. A 503 with
// Retry-After is the model still loading, so it asks again; nothing is logged or published.
export async function warmTurnModel(
  stillWanted: () => boolean = () => true,
  maxMs = TURN_WARM_MAX_MS,
): Promise<void> {
  const deadline = Date.now() + maxMs;
  while (stillWanted() && Date.now() < deadline) {
    let res: Response;
    // A stalled request would hold the mic gate shut: it gets what is left of the deadline.
    const abort = new AbortController();
    const timer = setTimeout(() => abort.abort(), Math.max(0, deadline - Date.now()));
    try {
      res = await authFetch("/api/inference/voice/judge", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...voiceSessionHeaders() },
        body: JSON.stringify({ text: "hello" }),
        signal: abort.signal,
      });
    } catch {
      return;
    } finally {
      clearTimeout(timer);
    }
    const retry = Number(res.headers.get("retry-after"));
    if (res.status !== 503 || !(retry > 0)) return;
    await new Promise((r) => setTimeout(r, Math.min(retry, 5) * 1000));
  }
}

export interface JudgeAnswer {
  p: number;
  finished: boolean;
  id: string | null;
}

export async function judgeTurnComplete(
  text: string,
  threshold?: number,
): Promise<JudgeAnswer | null> {
  const fields = logFields();
  const r = await post<{ p_complete: number; finished: boolean; id?: string | null }>("judge", {
    text,
    threshold,
    ...fields,
  });
  if (typeof r?.p_complete !== "number" || typeof r.finished !== "boolean") return null;
  publishTurnDecision(r.p_complete, r.finished);
  if (fields.log) voiceTrace("laya.judge", { id: r.id ?? null, p: r.p_complete });
  return { p: r.p_complete, finished: r.finished, id: r.id ?? null };
}

export async function fillerFromModel(
  text: string,
  prevAssistantAskedQuestion: boolean,
): Promise<FillerDecision | null> {
  const fields = logFields();
  const r = await post<{
    say: boolean;
    class: string;
    confidence?: number;
    phrase: string;
    id?: string | null;
  }>("filler", { text, prev_q: prevAssistantAskedQuestion, ...fields });
  if (!r) return null;
  publishFillerDecision(r.say ? r.phrase : "", r.confidence ?? (r.say ? 1 : 0));
  if (fields.log)
    voiceTrace("laya.filler", { id: r.id ?? null, say: r.say, cls: r.class });
  const logId = r.id ?? null;
  return r.say
    ? {
        say: true,
        cls: r.class as FillerDecision["cls"],
        phrase: r.phrase,
        logId,
      }
    : { say: false, cls: "none", phrase: "", logId };
}

export type InterjectAction = "restart" | "ignore" | "queue";

export type InterjectKind = "amend" | "replace";

export interface InterjectAnswer {
  action: InterjectAction;
  kind: InterjectKind | null;
  id: string | null;
}

export async function interjectAction(
  prompt: string,
  utterance: string,
  elapsedS: number,
): Promise<InterjectAnswer | null> {
  const fields = logFields();
  const r = await post<{
    action: InterjectAction;
    kind?: InterjectKind | null;
    confidence: number;
    id?: string | null;
  }>(
    "interject",
    { prompt, utterance, elapsed_s: elapsedS, ...fields },
    INTERJECT_TIMEOUT_MS,
  );
  if (!r?.action) return null;
  const kind = r.kind === "amend" || r.kind === "replace" ? r.kind : null;
  publishInterjectDecision(r.action, r.confidence ?? 0, kind ?? undefined);
  if (fields.log)
    voiceTrace("laya.interject", { id: r.id ?? null, action: r.action, kind });
  return { action: r.action, kind, id: r.id ?? null };
}
