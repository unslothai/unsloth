// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export { ClawStage } from "./chat/claw-stage";
export { ClawHeader } from "./chat/claw-header";
export { showAgentRunSettings } from "./chat/panel-room";
export { ClawComposerSlot, ClawComposerTop } from "./chat/claw-composer";
export { ClawComposerModel } from "./chat/claw-composer-model";
export { ClawReplyButton, ClawReplyChip, useHasClawReply } from "./chat/claw-reply";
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
  useClawBubbles,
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
export {
  CLAW_BUBBLE,
  CLAW_BUBBLE_MAX,
  CLAW_FIRST_GAP,
  CLAW_GAP,
  CLAW_THREAD_TOP,
  CLAW_USER_FILL,
  ClawAskBubble,
  ClawBubble,
  ClawBubbleActions,
  ClawJobNotice,
  ClawMadeMedia,
  ClawMessageGap,
  ClawReplyWork,
  ClawTyping,
  useIsClawJobNotice,
} from "./chat/claw-bubbles";
export { lastTextPart } from "./chat/reply-steps";
export { stopClawTurn } from "./api";
export {
  useClawAttention,
  useRunningOutsideClaw,
  useWaitingOutsideClaw,
} from "./attention";
export {
  CLAW_COMMAND_ICONS,
  CLAW_COMMANDS,
  CLAW_MENU_COMMANDS,
  type ClawCommand,
  type ClawMention,
  useClawMentions,
} from "./chat/claw-menu-items";
export { useAgentMenuPrefsStore } from "./menu-prefs-store";
export async function loadAgentSettings() {
  const { AgentSettingsTab } = await import("./settings/agent-settings-tab");
  return { default: AgentSettingsTab };
}
export { ClawMenuGroups, ClawMenuSettingsButton } from "./chat/claw-menu-tools";
export { useClawImagePick } from "./chat/use-claw-image-pick";
