// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// What the app shell needs from the claw at startup: the event stream, notifications, the
// sidebar row's state and /claw's search. The window itself loads with the chat page, from the
// feature's index, so the shell never pulls the browser panel or the Markdown renderer.
export {
  useClawAttention,
  useRunningOutsideClaw,
  useWaitingOutsideClaw,
} from "./attention";
export { ClawEventsMount } from "./claw-events-mount";
export { ClawNotifier } from "./claw-notifier";
export { type ClawSearch, validateClawSearch } from "./claw-search";
