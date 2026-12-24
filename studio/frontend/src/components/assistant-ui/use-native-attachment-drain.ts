// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { wasAttachmentAddCancelled } from "@/features/chat/draft-attachment-adapter";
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
import { type RefObject, useEffect, useRef, useState } from "react";

const DROPS = {
  Image: {
    gate: "Image",
    ownedBy: "image",
    failedToast: "chatComposer.toast.droppedImagesFailed",
  },
  // Shares the image gate and owner map: one image claim moves both queues.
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
  disabled: boolean | undefined;
  cancelQueuedSendRef: RefObject<(() => void) | null>;
}

/** Attaches the files dropped for this chat. True while the send gate must wait for them. */
export function useNativeAttachmentDrain(
  kind: keyof typeof DROPS,
  { targetKey, owner, disabled, cancelQueuedSendRef }: NativeDropComposer,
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
  const [materializing, setMaterializing] = useState(false);
  const failureCount = useNativeIntentStore(
    (s) => (targetKey ? s[`${ownedBy}DropFailures`][targetKey] : 0) ?? 0,
  );
  const seenFailureCountRef = useRef(failureCount);
  // Registration failed, so no intent will come: cancel before `end*DropRegistration` reopens the gate.
  useEffect(() => {
    if (seenFailureCountRef.current === failureCount) return;
    seenFailureCountRef.current = failureCount;
    cancelQueuedSendRef.current?.();
  }, [failureCount, cancelQueuedSendRef]);

  useEffect(() => {
    // aui.composer() is still the previous chat until the runtime reaches this route's thread.
    if (!targetKey || disabled) return;
    const store = useNativeIntentStore.getState();
    store[`claim${gate}Attachments`](owner, targetKey);
    let disposed = false;
    let draining = false;
    const cancelledOnce = new Set<string>();

    // A fresh chat re-keys from "single:new" to its thread id under the same composer.
    const stillThisComposer = () => latest.current.owner === owner;
    const cancelQueuedSend = () => {
      if (stillThisComposer()) cancelQueuedSendRef.current?.();
    };
    // Persisting remounts this composer, so tag the batch; the next instance claims it.
    const requeue = (intents: NativeIntent[]) => {
      const key = stillThisComposer()
        ? (latest.current.targetKey ?? targetKey)
        : targetKey;
      store[`add${kind}Attachments`](key, intents);
      store[`note${gate}DropOwner`](key, owner);
    };

    const drain = async () => {
      if (disposed || draining) return;
      draining = true;
      setMaterializing(true);
      try {
        while (!disposed) {
          const intents = store[`take${kind}Attachments`](targetKey);
          if (intents.length === 0) break;
          for (const [index, intent] of intents.entries()) {
            if (disposed) {
              requeue(intents.slice(index));
              return;
            }
            let file: File;
            try {
              file = await nativeAttachmentIntentToFile(intent);
              if (prepare) file = await prepare(file);
            } catch (error) {
              // Shared id: a whole batch can go unreadable at once (volume ejected, tokens expired).
              toast.error(translate(failedToast), {
                id: failedToast,
                description:
                  error instanceof Error ? error.message : String(error),
              });
              cancelQueuedSend();
              continue;
            }
            // The read is async; a chat switch in that window must not steal the file.
            if (disposed || latest.current.targetKey !== targetKey) {
              requeue(intents.slice(index));
              return;
            }
            try {
              await aui.composer().addAttachment(file);
            } catch (error) {
              // The adapter toasted. Keep going: the next file may still be accepted.
              cancelQueuedSend();
              // Reading images the chat cannot take would only hold the send gate.
              // The OpenDocument queue can still hold documents, so it goes on.
              if (kind === "Image" && error instanceof ImageInputUnavailableError) {
                return;
              }
              continue;
            }
            if (!wasAttachmentAddCancelled(file)) continue;
            // Same owner and key means the destination refused it: retry once, never spin.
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
        // A drain for an abandoned target must not touch the flag; the live target may own it.
        if (!disposed) {
          // Early returns requeue mid-batch, and drops can land while `draining` gated the subscription.
          const queued =
            useNativeIntentStore.getState()[`pending${kind}Attachments`][
              targetKey
            ]?.length ?? 0;
          // Only the owning instance re-drains; otherwise the batch stays parked instead of looping.
          if (queued > 0 && stillThisComposer()) {
            void drain();
          } else {
            setMaterializing(false);
          }
        }
      }
    };

    const unsubscribe = useNativeIntentStore.subscribe((state) => {
      // A predecessor's requeue can land after setup, so keep watching.
      const orphaned = Object.entries(state[`${ownedBy}DropOwners`]).some(
        ([key, noted]) => noted === owner && key !== targetKey,
      );
      if (orphaned) {
        store[`claim${gate}Attachments`](owner, targetKey);
        return;
      }
      if ((state[`pending${kind}Attachments`][targetKey]?.length ?? 0) > 0) {
        void drain();
      }
    });
    void drain();

    return () => {
      disposed = true;
      setMaterializing(false);
      unsubscribe();
    };
  }, [
    kind,
    gate,
    ownedBy,
    failedToast,
    targetKey,
    owner,
    disabled,
    prepare,
    aui,
    cancelQueuedSendRef,
  ]);

  return registering || pending || materializing;
}
