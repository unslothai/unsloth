// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { wasAttachmentAddCancelled } from "@/features/chat/draft-attachment-adapter";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { isThreadIncognito } from "@/features/chat/utils/chat-history-storage";
import { ImageInputUnavailableError } from "@/features/chat/utils/image-input-support";
import {
  type NativeIntent,
  nativeAttachmentIntentToFile,
  useNativeIntentStore,
} from "@/features/native-intents";
import { translate } from "@/i18n";
import "@/i18n/en/surfaces";
import { toast } from "@/lib/toast";
import { useAui } from "@assistant-ui/react";
import { type RefObject, useEffect, useRef } from "react";

const DROPS = {
  Image: {
    gate: "Image",
    ownedBy: "image",
    failedToast: "chatComposer.toast.droppedImagesFailed",
  },
  OpenDocument: {
    gate: "Image",
    ownedBy: "image",
    failedToast: "chatComposer.toast.droppedDocumentFailed",
  },
  Audio: {
    gate: "Audio",
    ownedBy: "audio",
    failedToast: "chatComposer.toast.droppedAudioFailed",
  },
  Video: {
    gate: "Video",
    ownedBy: "video",
    failedToast: "chatComposer.toast.droppedVideoFailed",
  },
} as const;

interface NativeDropComposer {
  targetKey: string | null;
  owner: string;
  draftEpoch: number | undefined;
  disabled: boolean | undefined;
  cancelQueuedSendRef: RefObject<(() => void) | null>;
}

const sentOwners = new Map<string, string>();

/** Unsent chats share one thread id, so the draft's epoch tells them apart. Once sent, a chat keeps its owner. */
export function nativeAttachmentOwner(threadId: string, draftEpoch: number, sent: boolean): string {
  const saved = sentOwners.get(threadId);
  if (saved !== undefined) return saved;
  const owner = `${threadId}:${draftEpoch}`;
  if (sent) sentOwners.set(threadId, owner);
  return owner;
}

export function useNativeAttachmentDrain(
  kind: keyof typeof DROPS,
  { targetKey, owner, draftEpoch, disabled, cancelQueuedSendRef }: NativeDropComposer,
  prepare?: (file: File) => Promise<File>,
): boolean {
  const aui = useAui();
  const { gate, ownedBy, failedToast } = DROPS[kind];
  const latest = useRef({ targetKey, owner });
  latest.current = { targetKey, owner };
  const registering = useNativeIntentStore(
    (s) => s[`registering${gate}Drops`] > 0,
  );
  const pending = useNativeIntentStore((s) =>
    Boolean(targetKey && s[`pending${kind}Attachments`][targetKey]?.length),
  );
  const readingKey = `${kind}:${owner}`;
  const materializing = useNativeIntentStore((s) => (s.readingDrops[readingKey] ?? 0) > 0);
  const failureCount = useNativeIntentStore(
    (s) => (targetKey ? s[`${ownedBy}DropFailures`][targetKey] : 0) ?? 0,
  );
  const seenFailureCountRef = useRef(failureCount);
  // Cancel before `end*DropRegistration` reopens the send gate.
  useEffect(() => {
    if (seenFailureCountRef.current === failureCount) return;
    seenFailureCountRef.current = failureCount;
    cancelQueuedSendRef.current?.();
  }, [failureCount, cancelQueuedSendRef]);

  useEffect(() => {
    // The switch effect can advance the epoch before this render's effects run.
    const stale = () => draftEpoch !== undefined && draftEpoch !== useChatRuntimeStore.getState().draftEpoch;
    if (!targetKey || disabled || stale()) return;
    const store = useNativeIntentStore.getState();
    store[`claim${gate}Attachments`](owner, targetKey);
    let disposed = false;
    let draining = false;
    const cancelledOnce = new Set<string>();

    const stillThisComposer = () => latest.current.owner === owner;
    const cancelQueuedSend = () => {
      if (stillThisComposer()) cancelQueuedSendRef.current?.();
    };
    const requeue = (intents: NativeIntent[]) => {
      store[`add${kind}Attachments`](targetKey, intents);
      store[`note${gate}DropOwner`](targetKey, owner);
    };

    const drain = async () => {
      const queued = useNativeIntentStore.getState()[`pending${kind}Attachments`][targetKey]?.length;
      if (disposed || draining || !queued || stale()) return;
      draining = true;
      store.countReading(readingKey, 1);
      try {
        while (!disposed) {
          const intents = store[`take${kind}Attachments`](targetKey);
          if (intents.length === 0) break;
          const temporary = useChatRuntimeStore.getState().incognito;
          const threadId = temporary ? aui.threadListItem().getState().remoteId : null;
          const temporaryEnded = () => {
            if (!temporary || useChatRuntimeStore.getState().incognito) return false;
            return !threadId || isThreadIncognito(threadId);
          };
          for (const [index, intent] of intents.entries()) {
            if (temporaryEnded()) break;
            if (disposed) {
              requeue(intents.slice(index));
              return;
            }
            let file: File;
            try {
              file = await nativeAttachmentIntentToFile(intent);
              if (prepare) file = await prepare(file);
            } catch (error) {
              toast.error(translate(failedToast), {
                id: failedToast,
                description:
                  error instanceof Error ? error.message : String(error),
              });
              cancelQueuedSend();
              continue;
            }
            if (temporaryEnded()) {
              cancelQueuedSend();
              break;
            }
            if (disposed || stale() || latest.current.targetKey !== targetKey) {
              requeue(intents.slice(index));
              return;
            }
            try {
              await aui.composer().addAttachment(file);
            } catch (error) {
              cancelQueuedSend();
              if (kind === "Image" && error instanceof ImageInputUnavailableError) {
                return;
              }
              continue;
            }
            if (!wasAttachmentAddCancelled(file)) continue;
            if (temporaryEnded()) {
              cancelQueuedSend();
              break;
            }
            // Same owner and key means destination refused; retry once.
            const sameDestination =
              stillThisComposer() && latest.current.targetKey === targetKey;
            if (!sameDestination || !cancelledOnce.has(intent.id)) {
              if (sameDestination) cancelledOnce.add(intent.id);
              requeue(intents.slice(index));
              return;
            }
            cancelledOnce.delete(intent.id);
            cancelQueuedSend();
          }
        }
      } finally {
        draining = false;
        if (stillThisComposer()) void drain();
        // Last, so Send stays held while the file is handed over.
        store.countReading(readingKey, -1);
      }
    };

    const unsubscribe = useNativeIntentStore.subscribe((state) => {
      if (stale()) return;
      const orphaned = Object.entries(state[`${ownedBy}DropOwners`]).some(
        ([key, noted]) => noted === owner && key !== targetKey,
      );
      if (orphaned) {
        store[`claim${gate}Attachments`](owner, targetKey);
        return;
      }
      void drain();
    });
    void drain();

    return () => {
      disposed = true;
      unsubscribe();
    };
  }, [
    kind,
    gate,
    ownedBy,
    failedToast,
    targetKey,
    owner,
    draftEpoch,
    readingKey,
    disabled,
    prepare,
    aui,
    cancelQueuedSendRef,
  ]);

  return registering || pending || materializing;
}
