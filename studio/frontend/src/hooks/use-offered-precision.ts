// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";

import { deniedReason, deniedSelectionFallback, type PrecisionOptions } from "@/lib/precision-denials";
import { toast } from "@/lib/toast";

/** Puts a choice the server does not offer back to "auto" and says why. */
export function useOfferedPrecision<T extends string>(
  label: string,
  autoName: string,
  value: T,
  select: (value: T | "auto") => void,
  denials: PrecisionOptions,
): void {
  const reason = deniedReason(value, denials);
  useEffect(() => {
    if (!reason) return;
    select(deniedSelectionFallback(value, denials));
    toast.info(`${label} is back to ${autoName}`, { id: `precision-denied-${label}`, description: reason });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the reason stands for the list, which every status poll rebuilds
  }, [label, autoName, reason, value]);
}
