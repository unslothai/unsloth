// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useState } from "react";

export const REPLAY_SPEEDS = [0.5, 1, 2, 3, 5, 10] as const;
export type ReplaySpeed = (typeof REPLAY_SPEEDS)[number];

export interface Replay {
  playing: boolean;
  speed: ReplaySpeed;
  loop: boolean;
  stepIndex: number;
  totalSteps: number;
  toggle: () => void;
  seek: (idx: number) => void;
  setSpeed: (speed: ReplaySpeed) => void;
  toggleLoop: () => void;
}

/** One player per view: the inline and the expanded controls both drive it. */
export function useReplay({
  stepIndex,
  totalSteps,
  onStepChange,
  enabled = true,
}: {
  stepIndex: number;
  totalSteps: number;
  onStepChange: (idx: number) => void;
  enabled?: boolean;
}): Replay {
  const [wantsPlay, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<ReplaySpeed>(1);
  const [loop, setLoop] = useState(false);
  // A run that starts mid-replay takes over the view; do not resume when it ends.
  if (wantsPlay && !enabled) setPlaying(false);
  const playing = wantsPlay && enabled;

  useEffect(() => {
    if (!playing) return;
    const id = setTimeout(() => {
      if (stepIndex < totalSteps - 1) onStepChange(stepIndex + 1);
      else if (loop) onStepChange(0);
      else setPlaying(false);
    }, Math.round(1000 / speed));
    return () => clearTimeout(id);
  }, [playing, speed, loop, stepIndex, totalSteps, onStepChange]);

  const toggle = useCallback(() => {
    if (!playing && stepIndex >= totalSteps - 1) onStepChange(0);
    setPlaying(!playing);
  }, [playing, stepIndex, totalSteps, onStepChange]);

  const seek = useCallback(
    (idx: number) => {
      setPlaying(false);
      onStepChange(idx);
    },
    [onStepChange],
  );

  const toggleLoop = useCallback(() => setLoop((l) => !l), []);

  return { playing, speed, loop, stepIndex, totalSteps, toggle, seek, setSpeed, toggleLoop };
}
