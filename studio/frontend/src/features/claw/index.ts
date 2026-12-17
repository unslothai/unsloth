// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// What the chat UI renders on its claw surface, as @/features/characters does for characters.
export { ClawStage } from "./chat/claw-stage";
export { ClawHeader } from "./chat/claw-header";
export { ClawComposerSlot, ClawComposerTop } from "./chat/claw-composer";
export {
  type ClawPromptQueue,
  useClawAnswering,
  useClawPromptQueue,
  useClawReplyDue,
} from "./chat/claw-queue";
export {
  ChatSurfaceContext,
  type ChatSurface,
  useChatSurface,
  useClawThread,
  useInClawThread,
} from "./claw-thread-context";
export { type ClawSearch, type ClawTab, validateClawSearch } from "./claw-search";
export { ChatThreadMemory } from "./chat-thread-memory";
export { ClawEventsMount } from "./claw-events-mount";
export { ClawNotifier } from "./claw-notifier";
export { useClawStore } from "./store";
export { ClawAwareAttachmentAdapter, isShownClawThread } from "./claw-attachments";
export {
  useClawComposerPlaceholder,
  useClawComposerSubmit,
  useClawTurnActive,
} from "./composer-submit";
export {
  ClawChannelBadge,
  ClawDeliveryHeader,
  ClawMessageFiles,
  ClawSentFiles,
  ClawUserBubble,
} from "./chat/message-parts";
export { stopClawTurn } from "./api";
export {
  useClawAttention,
  useRunningOutsideClaw,
  useWaitingOutsideClaw,
} from "./attention";
