// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { getNpuCompat } from "./api";
import type { NpuCompat } from "./compat";

let cached: NpuCompat | null = null;
let pending: Promise<NpuCompat | null> | null = null;

function fetchOnce(): Promise<NpuCompat | null> {
  pending ??= getNpuCompat()
    .then((compat) => {
      if (compat.fastflowlm_known && compat.converter_known) cached = compat;
      return compat;
    })
    .catch(() => null)
    .finally(() => {
      pending = null;
    });
  return pending;
}

export function useNpuCompat(active = true): NpuCompat | null {
  const [compat, setCompat] = useState<NpuCompat | null>(cached);
  useEffect(() => {
    // Refetch per mount so FLM upgrades show up.
    if (!active) return;
    let live = true;
    void fetchOnce().then((next) => {
      if (live && next) setCompat(next);
    });
    return () => {
      live = false;
    };
  }, [active]);
  return compat;
}
