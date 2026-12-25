// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ConnectedVideoModel, VideoGenerateRequest, VideoGenerateResponse } from "./api.ts";
import { type ConnectedVideoSettings, connectedVideoSettings } from "./connected-video.ts";

/** Generate gives its place to Cancel and Add to queue, so a double-click's second press lands on one of them. */
const DOUBLE_CLICK_MS = 500;

export function isSecondClick(startedAt: number | null, now: number): boolean {
  return startedAt !== null && now - startedAt < DOUBLE_CLICK_MS;
}

export function newRequestId(): string {
  // randomUUID needs a secure context, which a plain LAN address is not.
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

/** The request was sent and no answer came back: the clip may have been taken. */
export function isUnanswered(err: unknown): boolean {
  return (err as { unslothTransportFailure?: boolean } | null)?.unslothTransportFailure === true;
}

const RESEND_AFTER_MS = [1_000, 3_000, 6_000];

/** A lost answer is asked for again under the same id, which returns the clip instead of making a second one. */
export async function sendClip(
  request: VideoGenerateRequest,
  send: (request: VideoGenerateRequest) => Promise<VideoGenerateResponse>,
  wait: (ms: number) => Promise<void> = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
): Promise<VideoGenerateResponse> {
  for (const delay of RESEND_AFTER_MS) {
    try {
      return await send(request);
    } catch (err) {
      if (!isUnanswered(err)) throw err;
      await wait(delay);
    }
  }
  return send(request);
}

/** Pressing Generate again after a request that never got its answer sends that one, not a new clip. */
export function requestToSend(next: VideoGenerateRequest, unanswered: VideoGenerateRequest | null): VideoGenerateRequest {
  if (!unanswered) return next;
  const asked = ({ request_id: _id, seed: _seed, ...rest }: VideoGenerateRequest) => JSON.stringify(rest);
  return asked(next) === asked(unanswered) ? unanswered : next;
}

/** More paid clips than this in one press are confirmed first. */
export const CONFIRM_ABOVE_CLIPS = 4;

function dollars(amount: number): string {
  return amount < 0.01 ? "less than $0.01" : `about $${amount.toFixed(2)}`;
}

export interface OrderSummary {
  /** "4 clips, 32 s in total" */
  what: string;
  /** "about $12.80", or null where the provider publishes no price. */
  price: string | null;
}

export function orderSummary(model: ConnectedVideoModel, kept: ConnectedVideoSettings, clips: number): OrderSummary {
  const { duration, choices } = connectedVideoSettings(model, kept);
  const perSecond = model.second_prices?.[`${choices.resolution ?? ""}|${choices.audio ?? "on"}`];
  return {
    what: clips === 1 ? `${duration} s clip` : `${clips} clips, ${clips * duration} s in total`,
    price: perSecond === undefined ? null : dollars(perSecond * duration * clips),
  };
}

export function orderNotice(model: ConnectedVideoModel, kept: ConnectedVideoSettings, clips: number): string {
  const { what, price } = orderSummary(model, kept, clips);
  return `${what}, ${price ? `${price}, ` : ""}billed by ${model.provider_name}`;
}

export interface StoppableClip {
  provider: string | null;
  canCancel: boolean;
  waiting: boolean;
}

/** The provider that would finish, and charge for, one of these after a stop; null when stopping is free of that. */
export function chargesAfterStop(clips: readonly StoppableClip[]): string | null {
  return clips.find((clip) => clip.provider !== null && !clip.canCancel && !clip.waiting)?.provider ?? null;
}
