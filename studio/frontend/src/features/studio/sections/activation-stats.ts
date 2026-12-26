// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ActivationRecord } from "@/features/training";

const DEAD_THRESHOLD = 0.01;
const CONSTANT_CV_THRESHOLD = 0.05;
// With fewer samples the CV is trivially low.
const MIN_STEPS_FOR_CONSTANT = 5;

// null was NaN or infinite: missing, not a measurement.
function isSample(v: number | null | undefined): v is number {
  return typeof v === "number";
}

export interface OverlaySets {
  dead: Set<string>;      // "layerKey:channelIdx"
  constant: Set<string>;
  onsetDead: Set<string>;
}

export function computeOverlaySets(
  records: ActivationRecord[],
  stepIndex: number,
): OverlaySets {
  const dead = new Set<string>();
  const constant = new Set<string>();
  const onsetDead = new Set<string>();

  if (records.length === 0) return { dead, constant, onsetDead };

  const slice = records.slice(0, stepIndex + 1);
  const firstRecord = records[0];
  const layerKeys = Object.keys(firstRecord.layers);

  for (const key of layerKeys) {
    const numCh = firstRecord.layers[key]?.length ?? 0;

    for (let ci = 0; ci < numCh; ci++) {
      const history = slice.map((r) => r.layers[key]?.[ci]);
      // Older samples say nothing about a value missing now.
      if (!isSample(history.at(-1))) continue;
      const vals = history.filter(isSample);
      const firstVal = firstRecord.layers[key]?.[ci];
      const maxVal = Math.max(...vals);
      const id = `${key}:${ci}`;

      if (maxVal < DEAD_THRESHOLD) {
        dead.add(id);
        continue;
      }
      if (isSample(firstVal) && firstVal >= DEAD_THRESHOLD && vals[vals.length - 1] < DEAD_THRESHOLD) {
        onsetDead.add(id);
      }

      if (vals.length >= MIN_STEPS_FOR_CONSTANT) {
        const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
        const std = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / vals.length);
        const cv = mean > 0 ? std / mean : 0;
        if (cv < CONSTANT_CV_THRESHOLD) constant.add(id);
      }
    }
  }

  return { dead, constant, onsetDead };
}
