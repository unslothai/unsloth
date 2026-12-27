// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { translate } from "@/i18n";
import { GenerateResponseLostError, getGenerateProgress } from "./api";

const RUN_KEY = "unsloth_images_connection_run";
const ARRIVING_POLL_MS = 2000;

/** This tab's order on a connection. It outlives a reload, so Stop still names it and spares other tabs. */
export function storedConnectionRun(): string | undefined {
  try {
    return sessionStorage.getItem(RUN_KEY) ?? undefined;
  } catch {
    return undefined;
  }
}

export function storeConnectionRun(id: string): void {
  try {
    sessionStorage.setItem(RUN_KEY, id);
  } catch {
    // Storage blocked: after a reload the page follows any run of the account.
  }
}

export function forgetConnectionRun(id: string): void {
  try {
    if (sessionStorage.getItem(RUN_KEY) === id) sessionStorage.removeItem(RUN_KEY);
  } catch {
    // Storage blocked: nothing was kept.
  }
}

export interface Order<T> {
  /** Rejects as cancelled once left. */
  result: Promise<T>;
  /** The provider has the order and Studio saves its images: stop waiting, and report only a failure. */
  leave: () => void;
}

export function followOrder<T>(sent: Promise<T>, onFailed: (reason: string) => void): Order<T> {
  let leave = () => {};
  const left = new Promise<never>((_, reject) => {
    leave = () => {
      reject(new Error("Image generation was cancelled"));
      sent.catch((error: unknown) => {
        // A lost answer says nothing about the images: Studio still saves them.
        if (error instanceof GenerateResponseLostError) return;
        onFailed(error instanceof Error ? error.message : String(error));
      });
    };
  });
  return { result: Promise.race([sent, left]), leave };
}

export function stillOrderedNotice(count: number): string {
  return count === 1 ? translate("imageStop.oneOrdered") : translate("imageStop.manyOrdered", { count });
}

export const ORDERED_NOTICE = { id: "images-still-ordered", duration: 10_000 } as const;

/** What a chat says after Stop while a connected model was drawing. The server hears of the Stop a moment later. */
export async function chatStillOrderedNotice(
  temporary: boolean,
  pause = () => new Promise<void>((done) => setTimeout(done, 700)),
): Promise<string | null> {
  for (let attempt = 0; attempt < 6; attempt += 1) {
    await pause();
    const count = (await getGenerateProgress().catch(() => null))?.arriving ?? 0;
    if (count > 0) return temporary ? translate("imageStop.temporaryOrdered") : stillOrderedNotice(count);
  }
  return null;
}

/** Calls `onArrived` whenever images of a stopped run came in; ends when none is left or `active` says so. */
export async function watchArrivingImages(
  onArrived: () => void,
  active: () => boolean,
  pause = () => new Promise<void>((done) => setTimeout(done, ARRIVING_POLL_MS)),
): Promise<void> {
  let left = Number.POSITIVE_INFINITY;
  while (active() && left > 0) {
    await pause();
    const now = await getGenerateProgress().catch(() => null);
    if (!now || !active()) continue;
    const arriving = now.arriving ?? 0;
    if (arriving < left) onArrived();
    left = arriving;
  }
}
