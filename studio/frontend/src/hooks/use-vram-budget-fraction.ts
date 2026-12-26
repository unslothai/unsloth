// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";

import {
  loadVramBudgetSettings,
  subscribeVramBudgetSettings,
} from "@/features/settings/api/vram-budget";

let cachedFraction: number | null = null;
let inFlight: Promise<void> | null = null;
let routeAbsent = false;

function ensureLoaded(): Promise<void> {
  if (cachedFraction !== null || routeAbsent) return Promise.resolve();
  if (inFlight) return inFlight;
  inFlight = loadVramBudgetSettings()
    .then((settings) => {
      if (settings) cachedFraction = settings.fraction;
      else routeAbsent = true;
    })
    .catch(() => {
      // A transient failure must not mark the route absent.
    })
    .finally(() => {
      inFlight = null;
    });
  return inFlight;
}

export function useVramBudgetFraction(): number | null {
  const [fraction, setFraction] = useState<number | null>(cachedFraction);

  useEffect(() => {
    let alive = true;
    const unsubscribe = subscribeVramBudgetSettings((settings) => {
      cachedFraction = settings.fraction;
      routeAbsent = false;
      if (alive) setFraction(settings.fraction);
    });
    void ensureLoaded().then(() => {
      if (alive) setFraction(cachedFraction);
    });
    return () => {
      alive = false;
      unsubscribe();
    };
  }, []);

  return fraction;
}
