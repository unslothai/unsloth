// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSyncExternalStore } from "react";

import { getApiTarget, subscribeApiTarget } from "@/lib/api-base";
import type { ApiTarget } from "@/lib/api-target";

/** One predicate for every remote-plain-chat surface: payloads, pills, and the banner. */
export function remotePlainChatActive(
  target: ApiTarget | null | undefined = getApiTarget(),
): boolean {
  return target?.kind === "remote";
}

/**
 * Reactive remote plain-chat state. A live target mutation repaints the
 * composer; most profile switches also reload into the new target.
 */
export function useRemotePlainChat(): boolean {
  return useSyncExternalStore(
    subscribeApiTarget,
    () => remotePlainChatActive(),
    () => false,
  );
}
