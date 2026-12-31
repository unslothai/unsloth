// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";

import {
  deniedReason,
  deniedSelectionFallback,
  type PrecisionOptions,
  type SetAside,
  setAsideSelection,
} from "@/lib/precision-denials";
import { toast } from "@/lib/toast";

export function useOfferedPrecision<T extends string>(
  label: string,
  autoName: string,
  value: T,
  select: (value: T | "auto") => void,
  denials: PrecisionOptions,
  resident?: string,
): void {
  const reason = deniedReason(value, denials);
  const aside = useRef<SetAside<T>>(null);
  useEffect(() => {
    if (!aside.current || resident === undefined) return;
    const next = setAsideSelection(aside.current, value, denials, resident);
    aside.current = next.aside;
    if (next.restore) select(next.restore);
  });
  useEffect(() => {
    if (!reason) return;
    if (resident !== undefined) aside.current = { value, resident };
    select(deniedSelectionFallback(value, denials));
    toast.info(`${label} is back to ${autoName}`, { id: `precision-denied-${label}`, description: reason });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the reason stands for the list, which every status poll rebuilds
  }, [label, autoName, reason, value]);
}
