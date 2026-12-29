// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const CLAW_BUBBLE =
  "claw-bubble wrap-break-word w-fit min-w-0 max-w-full rounded-[calc(23px*var(--ui-space-scale,1))] px-4 py-3 leading-normal";
// 50% + 50cqw is the room up to the far edge of the chat; 30 is the row of four buttons minus the chat's own padding.
export const CLAW_BUBBLE_MAX =
  "max-w-[min(100%,max(85%,20rem))]! @md/bubbles:max-w-[min(85%,50%+50cqw-var(--spacing)*30)]!";
export const CLAW_GAP = "h-4 max-md:h-7 @max-md/bubbles:h-7 shrink-0";
export const CLAW_JOINED_GAP = "h-1 @max-md/bubbles:h-7 shrink-0";
export const CLAW_FIRST_GAP = "h-6 shrink-0";
export const CLAW_THREAD_TOP =
  "[--thread-top-inset:calc(var(--thread-header-offset)+var(--claw-identity-overhang))] pt-[var(--thread-top-inset)]";
export const CLAW_USER_FILL = "bg-(--claw-user) text-[#0f1114] dark:text-foreground";
