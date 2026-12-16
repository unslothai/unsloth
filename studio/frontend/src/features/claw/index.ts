// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// What the chat UI renders on its claw surface, as @/features/characters does for characters.
export { ClawStage } from "./chat/claw-stage";
export { ClawHeader } from "./chat/claw-header";
export {
  ChatSurfaceContext,
  type ChatSurface,
  useChatSurface,
  useClawThread,
  useInClawThread,
} from "./claw-thread-context";
export { type ClawSearch, type ClawTab, validateClawSearch } from "./claw-search";
export { ClawEventsMount } from "./claw-events-mount";
export { useClawStore } from "./store";
