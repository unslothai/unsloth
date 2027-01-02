// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

interface MessageLike {
  readonly role: string;
  readonly content?: readonly { readonly type: string; readonly text?: unknown }[];
  readonly metadata?: unknown;
}

interface Delivery {
  kind?: string;
  job?: string;
  jobKind?: string;
}

export interface JobNotice {
  state: "failed" | "paused";
  job: string;
  heartbeat: boolean;
}

export function deliveryOf(message: MessageLike | undefined): Delivery | null {
  const custom = (message?.metadata as { custom?: { claw?: { delivery?: Delivery } } } | undefined)?.custom;
  return custom?.claw?.delivery ?? null;
}

const fromJob = (delivery: Delivery | null): delivery is Delivery & { job: string } =>
  Boolean(delivery?.job) && (delivery?.jobKind === "job" || delivery?.jobKind === "heartbeat");

export function isJobNotice(message: MessageLike | undefined): boolean {
  const delivery = deliveryOf(message);
  return fromJob(delivery) && delivery.kind === "alert";
}

export function jobNotice(messages: readonly MessageLike[], index: number): JobNotice | null {
  const delivery = deliveryOf(messages[index]);
  if (!fromJob(delivery) || delivery.kind !== "alert") return null;
  const text = (messages[index].content ?? []).map((part) => (typeof part.text === "string" ? part.text : "")).join("");
  // The backend's own wording (runner.py), which is never translated.
  if (text.endsWith("is working again.")) return null;
  for (let later = index + 1; later < messages.length; later += 1) {
    const next = deliveryOf(messages[later]);
    // A note, such as an item taken off the heartbeat list, says nothing about the run.
    if (next?.job === delivery.job && next.kind !== "note") return null;
  }
  return {
    state: text.includes(" was paused") ? "paused" : "failed",
    job: delivery.job,
    heartbeat: delivery.jobKind === "heartbeat",
  };
}

export function shownBefore<T extends MessageLike>(messages: readonly T[], index: number): T | undefined {
  let before = index - 1;
  while (before >= 0 && isJobNotice(messages[before])) before -= 1;
  return messages[before];
}
