// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The page itself is in window.ts, loaded on use: exporting it here would put it in Chat's chunk.
export {
  ClawAskBubble,
  ClawBubble,
  ClawBubbleActions,
  ClawChannelBadge,
  ClawComposerModel,
  ClawComposerSlot,
  ClawComposerTop,
  ClawDeliveryHeader,
  ClawHeader,
  ClawHostAccess,
  ClawJobNotice,
  ClawMadeMedia,
  ClawMenuGroups,
  ClawMenuSettingsButton,
  ClawMessageFiles,
  ClawMessageGap,
  ClawReplyWork,
  ClawSentFiles,
  ClawStage,
  ClawTyping,
  ClawUserBubble,
  preloadClawWindow,
} from "./chat/window-parts";
export { showAgentRunSettings } from "./chat/panel-room";
export { ClawAgainButton, ClawEditButton, ClawReplyButton, ClawReplyChip, useHasClawReply } from "./chat/claw-reply";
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
export { useClawStore, usesClawEvents } from "./store";
export { ClawAwareAttachmentAdapter, isShownClawThread } from "./claw-attachments";
export {
  useClawComposerPlaceholder,
  useClawComposerSubmit,
  useClawEditSubmit,
  useClawTurnActive,
} from "./composer-submit";
export {
  CLAW_BUBBLE,
  CLAW_BUBBLE_MAX,
  CLAW_FIRST_GAP,
  CLAW_GAP,
  CLAW_JOINED_GAP,
  CLAW_THREAD_TOP,
  CLAW_USER_FILL,
} from "./chat/bubble-classes";
export { useIsClawJobNotice } from "./chat/use-job-notice";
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
export { useClawImagePick } from "./chat/use-claw-image-pick";
