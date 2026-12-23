// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ClawEvent } from "./types";

const NAME = "unsloth-claw-events";

export type SharedMessage =
  | { kind: "event"; event: ClawEvent }
  | { kind: "opened"; seq: number; again: boolean }
  | { kind: "lost" }
  | { kind: "hello" }
  | { kind: "here" };

export interface EventCursor {
  readonly seq: number;
  /** True when the server's number is behind: Studio restarted, or the status was read too early. */
  align: (serverSeq: number) => boolean;
  take: (event: ClawEvent) => "new" | "seen" | "missed";
}

export function createEventCursor(): EventCursor {
  let seq = 0;
  return {
    get seq() {
      return seq;
    },
    align: (serverSeq) => {
      const behind = serverSeq < seq;
      if (seq === 0 || behind) seq = serverSeq;
      return behind;
    },
    take: (event) => {
      if (event.type === "ping" || typeof event.seq !== "number") return "new";
      if (event.seq <= seq) return "seen";
      const missed = seq > 0 && event.seq > seq + 1;
      seq = event.seq;
      return missed ? "missed" : "new";
    },
  };
}

type Channel = Pick<BroadcastChannel, "postMessage" | "close" | "onmessage">;
type Locks = Pick<LockManager, "request">;

export interface EventShare {
  /** Runs `run` once this tab is the one that holds the stream. */
  hold: (signal: AbortSignal, run: () => Promise<void>) => Promise<void>;
  post: (message: SharedMessage) => void;
  close: () => void;
}

export function browserShare(): { channel: Channel | null; locks: Locks | null } {
  // Web Locks needs a secure context, so a plain http:// LAN address has none.
  const locks = typeof navigator !== "undefined" && "locks" in navigator ? (navigator.locks ?? null) : null;
  if (!locks || typeof BroadcastChannel === "undefined") return { channel: null, locks: null };
  return { channel: new BroadcastChannel(NAME), locks };
}

// Over HTTP/1.1 a browser opens six connections per host: one stream per tab froze the seventh.
export function createEventShare(
  receive: (message: SharedMessage) => void,
  { channel, locks } = browserShare(),
): EventShare {
  let open = channel;
  let last: SharedMessage | null = null;
  const send = (message: SharedMessage) => open?.postMessage(message);
  if (channel) {
    channel.onmessage = ({ data }: MessageEvent<SharedMessage>) => {
      if (data.kind !== "hello") receive(data);
      else if (last) send(last);
    };
  }
  return {
    hold: async (signal, run) => {
      if (!channel || !locks) return run();
      send({ kind: "hello" });
      let held = false;
      const holding = async () => {
        held = true;
        await run().finally(() => {
          last = null;
        });
      };
      try {
        await locks.request(NAME, { signal }, holding);
      } catch (error) {
        if (signal.aborted) return;
        if (held) throw error;
        await run();
      }
    },
    post: (message) => {
      if (message.kind === "opened") last = { kind: "here" };
      else if (message.kind === "lost") last = message;
      send(message);
    },
    close: () => {
      open?.close();
      open = null;
    },
  };
}
