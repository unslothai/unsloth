// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { ReasoningEffort, ReasoningStyle } from "./chat-runtime-store";

export type ComparePaneKey = "model1" | "model2" | "base" | "lora";

export interface ComparePaneReasoningCaps {
  forId: string;
  supportsReasoning: boolean;
  reasoningAlwaysOn: boolean;
  reasoningStyle: ReasoningStyle;
  supportsReasoningOff: boolean;
  reasoningEffortLevels: readonly ReasoningEffort[];
  reasoningEffortDefault?: ReasoningEffort | null;
}

export interface ComparePaneReasoning {
  /** Unset follows the global choice. */
  enabled?: boolean;
  effort?: ReasoningEffort;
  caps?: ComparePaneReasoningCaps;
}

interface CompareReasoningState {
  byPane: Partial<Record<ComparePaneKey, ComparePaneReasoning>>;
  setChoice: (
    pane: ComparePaneKey,
    choice: { enabled?: boolean; effort?: ReasoningEffort },
  ) => void;
  setCaps: (pane: ComparePaneKey, caps: ComparePaneReasoningCaps) => void;
}

export const useCompareReasoningStore = create<CompareReasoningState>()(
  (set) => ({
    byPane: {},
    setChoice: (pane, choice) =>
      set((state) => ({
        byPane: {
          ...state.byPane,
          [pane]: { ...state.byPane[pane], ...choice },
        },
      })),
    setCaps: (pane, caps) =>
      set((state) => ({
        byPane: { ...state.byPane, [pane]: { ...state.byPane[pane], caps } },
      })),
  }),
);

export function isComparePaneKey(value: unknown): value is ComparePaneKey {
  return (
    value === "model1" ||
    value === "model2" ||
    value === "base" ||
    value === "lora"
  );
}

export function withComparePaneReasoning<
  T extends {
    reasoningEnabled: boolean;
    reasoningEffort: ReasoningEffort;
    supportsReasoning?: boolean;
    reasoningAlwaysOn?: boolean;
    supportsReasoningOff?: boolean;
  },
>(runtime: T, pane: unknown): T {
  if (!isComparePaneKey(pane)) {
    return runtime;
  }
  const choice = useCompareReasoningStore.getState().byPane[pane];
  if (
    !choice ||
    (choice.enabled === undefined && choice.effort === undefined)
  ) {
    return runtime;
  }
  // A model that cannot turn thinking off (GPT-OSS) runs it whatever the pane last chose.
  const lockedOn =
    runtime.supportsReasoning === true &&
    (runtime.reasoningAlwaysOn === true ||
      runtime.supportsReasoningOff === false);
  return {
    ...runtime,
    reasoningEnabled: lockedOn || (choice.enabled ?? runtime.reasoningEnabled),
    reasoningEffort: choice.effort ?? runtime.reasoningEffort,
  };
}
