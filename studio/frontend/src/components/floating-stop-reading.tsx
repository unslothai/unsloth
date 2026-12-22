// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  speechNeedsStopButton,
  subscribeActiveSpeech,
} from "@/features/chat/voice/active-speech";
import { Suspense, lazy, useSyncExternalStore } from "react";

const StopReadingButton = lazy(() => import("./stop-reading-button"));

/** Reading goes on after the user leaves the chat, whose message holds the only other Stop. */
export function FloatingStopReading() {
  const needed = useSyncExternalStore(
    subscribeActiveSpeech,
    speechNeedsStopButton,
  );
  if (!needed) return null;
  return (
    <Suspense fallback={null}>
      <StopReadingButton />
    </Suspense>
  );
}
