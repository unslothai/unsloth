// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const NAME = "unsloth-claw-notices";
const HOLD_MS = 2000;
const STEP_MS = 150;

type Channel = Pick<BroadcastChannel, "postMessage" | "onmessage">;
type Locks = Pick<LockManager, "request">;

interface Tabs {
  channel: Channel | null;
  locks: Locks | null;
}

function browserTabs(): Tabs {
  return {
    channel: typeof BroadcastChannel === "undefined" ? null : new BroadcastChannel(NAME),
    locks: typeof navigator !== "undefined" && "locks" in navigator ? (navigator.locks ?? null) : null,
  };
}

function tabRank(): number {
  if (document.visibilityState !== "visible") return 2;
  return document.hasFocus() ? 0 : 1;
}

/** Every tab hears every event; the one the owner is looking at, or else any one, tells them. */
export function createTellOnce(
  { channel, locks }: Tabs = browserTabs(),
  rank: () => number = tabRank,
): { tell: (key: string, show: () => void) => void; settle: (key: string) => void } {
  const told = new Set<string>();
  if (channel) channel.onmessage = ({ data }: MessageEvent<string>) => void told.add(data);
  const claim = (key: string, show: () => void) => {
    if (told.has(key)) return;
    told.add(key);
    const say = () => {
      channel?.postMessage(key);
      show();
    };
    if (!channel || !locks) return say();
    // Held for a moment: a tab of the same rank asks before it hears that this one told.
    void locks.request(`${NAME}:${key}`, { ifAvailable: true }, (lock) => {
      if (!lock) return;
      say();
      return new Promise((resolve) => setTimeout(resolve, HOLD_MS));
    });
  };
  return {
    tell: (key, show) => {
      const wait = channel ? rank() * STEP_MS : 0;
      if (wait === 0) claim(key, show);
      else setTimeout(() => claim(key, show), wait);
    },
    settle: (key) => void told.add(key),
  };
}
