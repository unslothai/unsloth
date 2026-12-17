// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Where each owner message shows between Send and the claw's answer: waiting behind a reply
 * (Chat's prompt queue) or already in the conversation. Pure, for the window and its tests. */

import type { PendingSend } from "./events";
import type { ClawChannel, ClawStatus } from "./types";

/** A message waiting for a running reply to end, from either channel. */
export interface ClawWaiting {
  id: string;
  /** Null while this window's send has not reached the claw yet: it cannot be withdrawn. */
  inboundId: string | null;
  channel: ClawChannel;
  text: string;
  files: number;
}

export interface ClawMessagePlaces {
  /** Waiting behind the running reply, in the order the claw takes them. */
  waiting: ClawWaiting[];
  /** This window's sends the conversation is about to show: the turn takes them now. */
  answering: PendingSend[];
}

/** Only a running reply makes a message wait: with none, the claw takes a message as it arrives,
 * so it goes straight to the conversation and is never shown as queued. */
export function clawMessagePlaces(
  status: ClawStatus | null,
  pendingSends: readonly PendingSend[],
  withdrawing: readonly string[] = [],
): ClawMessagePlaces {
  const busy = status?.turn.active === true;
  const hidden = new Set(withdrawing);
  // A send of this window's keeps one id (a row's key) from Send to its turn.
  const clientIds = new Map(
    pendingSends.flatMap((send) =>
      send.inboundId ? [[send.inboundId, send.clientId] as const] : [],
    ),
  );
  const ownSends = new Set(pendingSends.map((send) => send.clientId));
  const waiting: ClawWaiting[] = busy
    ? (status?.queue ?? [])
        .filter((item) => !hidden.has(item.inbound_id))
        .map((item) => ({
          // The claw's queue can list a send before the send itself returns its id.
          id:
            clientIds.get(item.inbound_id) ??
            (item.client_id && ownSends.has(item.client_id) ? item.client_id : item.inbound_id),
          inboundId: item.inbound_id,
          channel: item.channel,
          text: item.text,
          files: item.files,
        }))
    : [];
  const listed = new Set(waiting.map((item) => item.inboundId));
  const listedSends = new Set(waiting.map((item) => item.id));
  const answering: PendingSend[] = [];
  for (const send of pendingSends) {
    if (send.inboundId && listed.has(send.inboundId)) continue;
    if (listedSends.has(send.clientId)) continue;
    // Sent behind a running reply and not taken yet: it waits, before the claw has it too.
    if (busy && send.queued && !send.saved) {
      waiting.push({
        id: send.clientId,
        inboundId: send.inboundId,
        channel: "studio",
        text: send.text,
        files: send.files,
      });
    } else {
      // No reply runs, or the claw took it: the conversation shows it now. One that a reply
      // begun meanwhile holds back moves to the queue once the claw's queue lists it.
      answering.push(send);
    }
  }
  return { waiting, answering };
}
