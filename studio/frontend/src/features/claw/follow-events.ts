// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, getAuthSessionEpoch } from "@/features/auth";
import { openStreamResponse } from "@/lib/open-stream-response";
import { readSseJsonEvents } from "@/lib/sse-json-events";
import { expectThreadOpen } from "@/lib/thread-open-prefetch";
import { applyClawEvent } from "./events";
import { createEventCursor, createEventShare } from "./event-share";
import { CLAW_API } from "./status-api";
import { dispatch, refreshClawStatus, useClawStore, usesClawEvents } from "./store";
import type { ClawEvent, ClawStatus } from "./types";

function expectWindowThread(status: ClawStatus): void {
  if (typeof window === "undefined" || window.location.pathname !== "/agent") return;
  const conversation = new URLSearchParams(window.location.search).get("conversation");
  const threadId = conversation || status.thread_id;
  if (threadId) expectThreadOpen(threadId);
}

const SETTLED_APPROVAL_MS = 5000;

function dropSettledApprovalLater(key: string): void {
  window.setTimeout(() => {
    useClawStore.setState((store) =>
      store.status
        ? {
            status: {
              ...store.status,
              approvals: store.status.approvals.filter(
                (approval) => approval.key !== key || approval.outcome === null,
              ),
            },
          }
        : {},
    );
  }, SETTLED_APPROVAL_MS);
}

function apply(event: ClawEvent): void {
  const { state, effects } = applyClawEvent(useClawStore.getState(), event);
  useClawStore.setState({
    status: state.status,
    pendingSends: state.pendingSends,
    commandCards: state.commandCards,
    unseen: state.unseen,
    lastSeq: state.lastSeq,
    savedIds: state.savedIds,
  });
  dispatch(effects, event);
  for (const effect of effects) {
    if (effect.kind === "approvalSettled") dropSettledApprovalLater(effect.key);
  }
}

const SILENCE_MS = 45_000;
const BACKOFF_MS = [1000, 2000, 4000, 8000, 15000];

function whenSetUp(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const check = () => {
      if (!signal.aborted && !usesClawEvents(useClawStore.getState().status)) return;
      stop();
      signal.removeEventListener("abort", check);
      resolve();
    };
    const stop = useClawStore.subscribe(check);
    signal.addEventListener("abort", check);
    check();
  });
}

function reread(): void {
  void refreshClawStatus();
  dispatch([{ kind: "historyUpdated" }, { kind: "jobsChanged" }, { kind: "settingsChanged" }]);
}

const FRESH_MS = 1000;

export async function followClawEvents(signal: AbortSignal): Promise<void> {
  const store = useClawStore;
  const epoch = getAuthSessionEpoch();
  const live = () => !signal.aborted && getAuthSessionEpoch() === epoch;
  const cursor = createEventCursor();
  const take = (event: ClawEvent) => {
    const place = cursor.take(event);
    if (place === "seen") return;
    try {
      apply(event);
    } catch (error) {
      console.error("claw event", error);
    }
    if (place === "missed") reread();
  };
  const share = createEventShare((message) => {
    if (!live()) return;
    if (message.kind === "event") return take(message.event);
    if (message.kind === "lost") return store.setState({ connection: "lost" });
    store.setState({ connection: "open" });
    if (message.kind !== "opened") return;
    const behind = cursor.align(message.seq);
    if (behind || message.again || !usesClawEvents(store.getState().status)) reread();
  });
  signal.addEventListener("abort", share.close, { once: true });

  store.setState({ connection: "connecting" });
  let status = await refreshClawStatus();
  for (let attempt = 0; live() && status === null; attempt += 1) {
    store.setState({ connection: attempt === 0 ? "connecting" : "lost" });
    await backoff(attempt, signal);
    if (live()) status = await refreshClawStatus();
  }
  if (!live() || status === null) return;
  expectWindowThread(status);
  if (cursor.align(status.events_seq)) reread();
  const readAt = performance.now();

  const stream = async (stop: AbortSignal) => {
    let attempt = 0;
    let again = false;
    let fresh = performance.now() - readAt < FRESH_MS;
    while (!stop.aborted && live()) {
      store.setState({ connection: attempt === 0 ? "connecting" : "lost" });
      const now = fresh ? status : await refreshClawStatus();
      if (stop.aborted) return;
      if (now === null) {
        await backoff(attempt, stop);
        attempt += 1;
        continue;
      }
      // Events may have come in since a status read earlier: its number says nothing about a restart.
      if (!fresh) again = cursor.align(now.events_seq) || again;
      fresh = false;
      try {
        const response = await openStreamResponse(authFetch, `${CLAW_API}/events?after=${cursor.seq}`, {
          headers: { Accept: "text/event-stream" },
          signal: stop,
        });
        if (!response.ok || !response.body) throw new Error(`events ${response.status}`);
        store.setState({ connection: "open" });
        share.post({ kind: "opened", seq: Math.max(now.events_seq, cursor.seq), again });
        if (again) dispatch([{ kind: "jobsChanged" }, { kind: "settingsChanged" }]);
        again = true;
        attempt = 0;
        for await (const event of readSseJsonEvents<ClawEvent>(response.body, SILENCE_MS)) {
          if (stop.aborted || !live()) return;
          share.post({ kind: "event", event });
          take(event);
        }
      } catch {
      }
      if (stop.aborted) return;
      store.setState({ connection: "lost" });
      share.post({ kind: "lost" });
      await backoff(attempt, stop);
      attempt += 1;
    }
  };

  while (live()) {
    if (!usesClawEvents(store.getState().status)) store.setState({ connection: "idle" });
    await whenSetUp(signal);
    if (!live()) return;
    const holding = new AbortController();
    const stop = () => holding.abort();
    signal.addEventListener("abort", stop, { once: true });
    const off = store.subscribe((state) => {
      if (!usesClawEvents(state.status)) stop();
    });
    await share.hold(holding.signal, () => stream(holding.signal));
    off();
    signal.removeEventListener("abort", stop);
  }
}

function backoff(attempt: number, signal: AbortSignal): Promise<void> {
  return wait(BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)], signal);
}

function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const timer = window.setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        window.clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
  });
}
