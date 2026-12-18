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

export async function titleClawConversation(threadId: string): Promise<void> {
  if (naming.has(threadId)) return;
  naming.add(threadId);
  try {
    const locks = "locks" in navigator ? navigator.locks : undefined;
    if (locks) {
      await locks.request(`claw-conversation-title:${threadId}`, { ifAvailable: true }, (lock) =>
        lock ? titleNow(threadId) : undefined,
      );
    } else {
      await titleNow(threadId);
    }
  } catch {
    // Cosmetic: the menu shows the first message until a title is written.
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
    if (!opening.model || useClawStore.getState().status?.turn.active) return;
    title =
      (await generateTitleWithModel({
        checkpoint: titleCheckpoint(opening.model, opening.model),
        userText: opening.user,
        assistantText: opening.assistant ?? "",
      })) || title;
  }
  await updateChatThread(threadId, { title }, { expectedTitle: opening.title, notify: false });
}
