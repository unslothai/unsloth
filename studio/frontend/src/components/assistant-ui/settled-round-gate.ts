// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Every thinking or tool round of a reply reads the whole reply, so a streamed token re-ran the selectors of
// all finished rounds. While only the last part's text grows, the rounds before it hear it once per
// SETTLED_WAKE_MS; any other change (a part, a result, an approval, a status) reaches every round at once.

import type { AssistantClient } from "@assistant-ui/react";
import {
  rowFingerprint,
  sameValues,
  withSubscribe,
} from "./row-notification-gate.ts";
import { isBlankTextPart } from "./thinking-fold.ts";
import { shallow } from "zustand/shallow";

type Listener = () => void;
type Part = { type: string; text?: unknown; status?: { type: string } };
type Message = Record<string, unknown> & {
  parts: readonly Part[];
  status?: { type: string };
};
type Entry = { listener: Listener; startIndex: number };

export const SETTLED_WAKE_MS = 250;

/** New for every token of a running reply. */
const PER_TOKEN = new Set(["parts", "content", "metadata"]);

const sameValue = (a: unknown, b: unknown): boolean =>
  Object.is(a, b) || shallow(a, b);

/** Whether `now` is `was` with more text in its last part and nothing else a round could show. */
export function onlyTailGrew(was: Message, now: Message): boolean {
  const last = now.parts.length - 1;
  if (now.status?.type !== "running" || last < 0 || was.parts.length !== now.parts.length) return false;
  for (const key of Object.keys(now)) {
    if (!PER_TOKEN.has(key) && !sameValue(was[key], now[key])) return false;
  }
  for (let at = 0; at < last; at += 1) if (was.parts[at] !== now.parts[at]) return false;
  const [a, b] = [was.parts[last], now.parts[last]];
  return (
    (b.type === "text" || b.type === "reasoning") &&
    a.type === b.type &&
    a.status?.type === b.status?.type &&
    isBlankTextPart(a) === isBlankTextPart(b)
  );
}

/** First part of the run of same-typed parts that ends the reply: the round still being written. */
export function tailRoundStart(parts: readonly Part[]): number {
  let start = parts.length - 1;
  while (start > 0 && parts[start].type === "reasoning" && parts[start - 1].type === "reasoning") start -= 1;
  return start;
}

/** One replaced message, and it is this one. */
function onlyThisReplaced(was: readonly unknown[] | null, now: readonly unknown[] | null, id: unknown): boolean {
  if (was === null || now === null || was.length !== now.length) return false;
  let replaced = 0;
  for (let at = 0; at < now.length; at += 1) {
    if (was[at] === now[at]) continue;
    replaced += 1;
    if ((now[at] as { id?: unknown }).id !== id) return false;
  }
  return replaced === 1;
}

export interface SettledRoundGate {
  /** `parent` for the round whose first part is at `startIndex`. */
  round(startIndex: number): AssistantClient;
}

export function createSettledRoundGate(parent: AssistantClient): SettledRoundGate {
  const entries = new Set<Entry>();
  const behind = new Set<Entry>();
  const rounds = new Map<number, AssistantClient>();
  let release: (() => void) | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let last: ReturnType<typeof snapshot> = null;

  const snapshot = () => {
    try {
      const { rest, messages } = rowFingerprint(parent, "message");
      return { rest, messages, message: parent.message().getState() as unknown as Message };
    } catch {
      return null;
    }
  };

  const wake = (due: Iterable<Entry>) => {
    for (const entry of due) {
      try {
        entry.listener();
      } catch (error) {
        console.error("settled round gate: subscriber callback error", error);
      }
    }
  };

  const flush = () => {
    clearTimeout(timer);
    timer = undefined;
    const due = [...behind];
    behind.clear();
    wake(due);
  };

  const onParentNotify = () => {
    const was = last;
    const now = (last = snapshot());
    const grew =
      was !== null &&
      now !== null &&
      sameValues(was.rest, now.rest) &&
      onlyThisReplaced(was.messages, now.messages, now.message.id) &&
      onlyTailGrew(was.message, now.message);
    if (!grew) {
      clearTimeout(timer);
      timer = undefined;
      behind.clear();
      wake(entries);
      return;
    }
    const tail = tailRoundStart(now.message.parts);
    const live: Entry[] = [];
    for (const entry of entries) {
      if (entry.startIndex < tail) behind.add(entry);
      else live.push(entry);
    }
    if (behind.size > 0) timer ??= setTimeout(flush, SETTLED_WAKE_MS);
    wake(live);
  };

  const subscribe = (startIndex: number, listener: Listener) => {
    const entry = { listener, startIndex };
    entries.add(entry);
    if (release === null) {
      last = snapshot();
      release = parent.subscribe(onParentNotify);
    }
    return () => {
      entries.delete(entry);
      behind.delete(entry);
      if (entries.size > 0 || release === null) return;
      release();
      release = null;
      last = null;
      clearTimeout(timer);
      timer = undefined;
    };
  };

  return {
    round(startIndex) {
      let client = rounds.get(startIndex);
      if (!client) {
        client = withSubscribe(parent, (listener) => subscribe(startIndex, listener));
        rounds.set(startIndex, client);
      }
      return client;
    },
  };
}
