// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef } from "react";

import { toast } from "@/lib/toast";
import { asideStep } from "./aside-step";

interface SetAside<T> {
  /** Null while no model is loaded. */
  usable: boolean | null;
  value: T | null;
  free: boolean;
  put: (value: T | null) => void;
  what: string;
}

/** Keeps an input the model cannot use until one that can is loaded. Returns how to forget it. */
export function useSetAside<T>(input: SetAside<T>): () => void {
  const { usable, value } = input;
  const kept = useRef<T | null>(null);
  const latest = useRef(input);
  latest.current = input;
  useEffect(() => {
    const { free, put, what } = latest.current;
    const step = asideStep(usable, value, kept.current, free);
    kept.current = step.kept;
    if (step.put === undefined) return;
    put(step.put);
    if (step.put === null) {
      toast.info(`Set aside ${what}`, {
        description: "Kept until you load a model that can use this.",
      });
    }
  }, [usable, value]);
  return useCallback(() => {
    kept.current = null;
  }, []);
}
