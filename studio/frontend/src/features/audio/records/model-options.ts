// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";

import { type AudioModelOptions, readModelOptions } from "./sound-tools-api";

const known = new Map<string, AudioModelOptions>();

export function useModelOptions(model: string): AudioModelOptions | null {
  const [, redraw] = useState(0);
  useEffect(() => {
    if (known.has(model)) return;
    let live = true;
    readModelOptions(model).then(
      (options) => {
        known.set(model, options);
        if (live) redraw((n) => n + 1);
      },
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [model]);
  return known.get(model) ?? null;
}
