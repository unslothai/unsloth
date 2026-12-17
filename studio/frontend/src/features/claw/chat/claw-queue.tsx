// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { TelegramIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useCallback, useMemo } from "react";
import { toast } from "sonner";
import type { PromptQueueUIEntry, PromptQueueUIItem } from "@/features/chat";
import { translate, useT } from "@/i18n";
import { ClawApiError, unqueueClawMessage } from "../api";
import { useClawThread } from "../claw-thread-context";
import type { PendingSend } from "../events";
import { clawMessagePlaces } from "../queue";
import { refreshClawStatus, useClawStore } from "../store";

/** The claw's queue in the shape of Chat's prompt queue, for Chat's own list above the composer. */
export interface ClawPromptQueue {
  entry: PromptQueueUIEntry;
  items: PromptQueueUIItem[];
  remove: (id: string) => boolean;
  itemIcon: (item: PromptQueueUIItem) => ReactNode;
}

function filesLabel(count: number, t: ReturnType<typeof useT>): string {
  return count === 1 ? t("claw.queue.filesOne") : t("claw.queue.files", { count });
}

function usePlaces() {
  const status = useClawStore((state) => state.status);
  const pending = useClawStore((state) => state.pendingSends);
  const withdrawing = useClawStore((state) => state.withdrawing);
  return useMemo(
    () => clawMessagePlaces(status, pending, withdrawing),
    [status, pending, withdrawing],
  );
}

/** A waiting message is withdrawn before its turn, from either channel; one a turn already took
 * is answered now, and Stop ends that reply. */
function withdraw(inboundId: string): void {
  const store = useClawStore.getState();
  store.setWithdrawing(inboundId, true);
  void unqueueClawMessage(inboundId)
    .then(
      () => undefined,
      (error: unknown) => {
        toast.error(
          error instanceof ClawApiError && error.status === 409
            ? translate("claw.queue.alreadyStarted")
            : translate("claw.queue.removeFailed"),
        );
      },
    )
    .then(() => refreshClawStatus())
    .finally(() => useClawStore.getState().setWithdrawing(inboundId, false));
}

/** Messages waiting behind the running reply in the claw's current conversation; null elsewhere
 * (Chat's own queue shows there). Empty while no reply runs: a message is answered at once then. */
export function useClawPromptQueue(): ClawPromptQueue | null {
  const thread = useClawThread();
  const { waiting } = usePlaces();
  const t = useT();
  const current = Boolean(thread?.current && !thread.readOnly);
  const items = useMemo<PromptQueueUIItem[]>(
    () =>
      waiting.map((item, index) => ({
        id: item.id,
        runId: "claw",
        prompt: item.text,
        attachmentNames: item.files > 0 ? [filesLabel(item.files, t)] : undefined,
        position: index + 1,
        total: waiting.length,
        status: index === 0 ? "next" : "queued",
        threadIds: thread ? [thread.threadId] : [],
        canEdit: false,
        // Until this window's send reaches the claw, there is nothing to withdraw yet.
        canRemove: item.inboundId !== null,
      })),
    [waiting, thread, t],
  );
  const telegramIds = useMemo(
    () => new Set(waiting.filter((item) => item.channel === "telegram").map((item) => item.id)),
    [waiting],
  );
  const inboundIds = useMemo(
    () => new Map(waiting.map((item) => [item.id, item.inboundId] as const)),
    [waiting],
  );
  const remove = useCallback(
    (id: string) => {
      const inboundId = inboundIds.get(id);
      if (!inboundId) return false;
      withdraw(inboundId);
      return true;
    },
    [inboundIds],
  );
  const itemIcon = useCallback(
    (item: PromptQueueUIItem): ReactNode =>
      telegramIds.has(item.id) ? (
        <span className="flex shrink-0" title={t("claw.queue.fromTelegram")}>
          <HugeiconsIcon
            icon={TelegramIcon}
            strokeWidth={1.75}
            className="size-4 text-[#229ED9]"
            aria-label={t("claw.queue.fromTelegram")}
          />
        </span>
      ) : null,
    [telegramIds, t],
  );
  if (!thread || !current) return null;
  return {
    entry: {
      runId: "claw",
      current: 1,
      total: items.length,
      local: false,
      temporary: false,
      dispatched: true,
      paused: false,
    },
    items,
    remove,
    itemIcon,
  };
}

/** In the claw's current conversation (null elsewhere): this window's sends the claw is taking
 * now, which the conversation shows before it reloads, and whether a turn is answering there. */
export function useClawAnswering(): { sends: PendingSend[]; turnHere: boolean } | null {
  const thread = useClawThread();
  const { answering } = usePlaces();
  const turnHere = useClawStore(
    (state) =>
      state.status?.turn.active === true && state.status.turn.thread_id === thread?.threadId,
  );
  return useMemo(
    () => (thread?.current && !thread.readOnly ? { sends: answering, turnHere } : null),
    [thread, answering, turnHere],
  );
}

/** In the claw's current conversation, a reply is on its way: a turn answers here, or one of
 * this window's sends is being answered. */
export function useClawReplyDue(): boolean {
  const answering = useClawAnswering();
  return Boolean(answering && (answering.turnHere || answering.sends.length > 0));
}
