// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  fallbackTitleFromUserText,
  generateTitleWithModel,
  titleCheckpoint,
  updateChatThread,
  useChatRuntimeStore,
} from "@/features/chat";
import { getClawConversationOpening } from "./api";
import { useClawStore } from "./store";

const naming = new Set<string>();

/** Titles a conversation after a turn as Chat titles a chat after its first reply: the model's
 * short title when Chat's auto-title setting is on (the first message cut to a title when the model
 * gives none), else that first message. A conversation with a title keeps it. */
export async function titleClawConversation(threadId: string): Promise<void> {
  if (naming.has(threadId)) return;
  naming.add(threadId);
  try {
    // Every open tab hears the turn end: the one holding the lock titles it, the others skip.
    const locks = "locks" in navigator ? navigator.locks : undefined;
    if (locks) {
      await locks.request(`claw-conversation-title:${threadId}`, { ifAvailable: true }, (lock) =>
        lock ? titleNow(threadId) : undefined,
      );
    } else {
      await titleNow(threadId);
    }
  } catch {
    // The title is cosmetic: the menu shows the first message until one is written.
  } finally {
    naming.delete(threadId);
  }
}

async function titleNow(threadId: string): Promise<void> {
  const opening = await getClawConversationOpening(threadId);
  if (opening.titled || !opening.user) return;
  const chat = useChatRuntimeStore.getState();
  await chat.hydratePersistedSettings();
  let title = fallbackTitleFromUserText(opening.user);
  if (useChatRuntimeStore.getState().autoTitle) {
    // No model ready, or the next reply already under way (Chat holds a compare pane's title back
    // the same way): the next turn's end tries again.
    if (!opening.model || useClawStore.getState().status?.turn.active) return;
    title =
      (await generateTitleWithModel({
        checkpoint: titleCheckpoint(opening.model, opening.model),
        userText: opening.user,
        assistantText: opening.assistant ?? "",
      })) || title;
  }
  // Only over the title read above: a rename, or another tab's title, is kept.
  await updateChatThread(threadId, { title }, { expectedTitle: opening.title, notify: false });
}
