// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Suspense, lazy } from "react";

import { useMiniPlayerStore } from "@/features/settings/stores/mini-player-store";
import { usePlayback } from "./audio-playback";

const NowPlaying = lazy(() => import("@/features/audio/records/now-playing"));

export function NowPlayingMount() {
  const { track } = usePlayback();
  const shown = useMiniPlayerStore((state) => state.shown);
  return track && shown ? (
    <Suspense fallback={null}>
      <NowPlaying />
    </Suspense>
  ) : null;
}
