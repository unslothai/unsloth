// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PendingSend } from "./events";
import type { ClawChannel, ClawStatus } from "./types";

export interface ClawWaiting {
  id: string;
  inboundId: string | null;
  channel: ClawChannel;
  text: string;
  files: number;
}

export interface ClawMessagePlaces {
  waiting: ClawWaiting[];
  answering: PendingSend[];
}

/** Only a running reply makes a message wait. */
export function clawMessagePlaces(
  status: ClawStatus | null,
  pendingSends: readonly PendingSend[],
  withdrawing: readonly string[] = [],
): ClawMessagePlaces {
  const busy = status?.turn.active === true;
  const hidden = new Set(withdrawing);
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
    if (busy && send.queued && !send.saved) {
      waiting.push({
        id: send.clientId,
        inboundId: send.inboundId,
        channel: "studio",
        text: send.text,
        files: send.files,
      });
    } else {
      answering.push(send);
    }
  }
  return { waiting, answering };
}
