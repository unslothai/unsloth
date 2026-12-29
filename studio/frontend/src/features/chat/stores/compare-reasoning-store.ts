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

/** Unset follows the global choice. */
export interface ComparePaneChoice {
  enabled?: boolean;
  effort?: ReasoningEffort;
}

export type CompareThinking = Partial<Record<ComparePaneKey, ComparePaneChoice>>;

interface CompareReasoningState {
  capsByPane: Partial<Record<ComparePaneKey, ComparePaneReasoningCaps>>;
  /** The model picked in each side's header, loaded or not. */
  modelByPane: Partial<Record<ComparePaneKey, string>>;
  byPair: Record<string, CompareThinking | undefined>;
  setChoice: (pairId: string, pane: ComparePaneKey, choice: ComparePaneChoice) => void;
  setCaps: (pane: ComparePaneKey, caps: ComparePaneReasoningCaps) => void;
  setModel: (pane: ComparePaneKey, id: string) => void;
}

export const useCompareReasoningStore = create<CompareReasoningState>()(
  (set) => ({
    capsByPane: {},
    modelByPane: {},
    byPair: {},
    setChoice: (pairId, pane, choice) =>
      set((state) => {
        const pair = state.byPair[pairId];
        return {
          byPair: { ...state.byPair, [pairId]: { ...pair, [pane]: { ...pair?.[pane], ...choice } } },
        };
      }),
    setCaps: (pane, caps) =>
      set((state) => ({ capsByPane: { ...state.capsByPane, [pane]: caps } })),
    setModel: (pane, id) =>
      set((state) => ({ modelByPane: { ...state.modelByPane, [pane]: id } })),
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
>(runtime: T, pane: unknown, pairId: string | null | undefined): T {
  if (!pairId || !isComparePaneKey(pane)) {
    return runtime;
  }
  const choice = useCompareReasoningStore.getState().byPair[pairId]?.[pane];
  if (
    !choice ||
    (choice.enabled === undefined && choice.effort === undefined)
  ) {
    return runtime;
  }
  // A model that cannot turn thinking off runs it whatever the pane chose.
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
