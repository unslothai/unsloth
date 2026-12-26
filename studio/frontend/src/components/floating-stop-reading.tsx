// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { LazyImportBoundary } from "@/components/lazy-import-boundary";
import {
  speechNeedsStopButton,
  subscribeActiveSpeech,
} from "@/features/chat/voice/active-speech";
import { Suspense, lazy, useSyncExternalStore } from "react";

const StopReadingButton = lazy(() => import("./stop-reading-button"));

export function FloatingStopReading() {
  const needed = useSyncExternalStore(
    subscribeActiveSpeech,
    speechNeedsStopButton,
  );
  if (!needed) return null;
  return (
    <LazyImportBoundary fallback={null}>
      <Suspense fallback={null}>
        <StopReadingButton />
      </Suspense>
    </LazyImportBoundary>
  );
}
