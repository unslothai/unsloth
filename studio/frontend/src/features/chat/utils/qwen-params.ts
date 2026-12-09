// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { recommendedValuesForPick } from "../presets/preset-policy";
import {
  chatSamplingKeys,
  deferWhileThreadSettingsLoad,
  useChatRuntimeStore,
} from "../stores/chat-runtime-store";
import { isComparePaneKey } from "../stores/compare-reasoning-store";
// The table lives in qwen-sampling-table.ts to avoid a resolver -> store -> migration cycle.
import { resolveQwenThinkingParams } from "./qwen-sampling-table";

let latestRequest = 0;

export function applyQwenThinkingParams(thinkingOn: boolean, applyMode?: () => void): void {
  const request = ++latestRequest;
  const { checkpoint } = useChatRuntimeStore.getState().params;
  const model = checkpoint?.toLowerCase() ?? "";
  const recommendation = resolveQwenThinkingParams(model, thinkingOn);
  if (recommendation === null) {
    applyMode?.();
    return;
  }
  const apply = () => {
    if (request !== latestRequest || useChatRuntimeStore.getState().params.checkpoint !== checkpoint) return;
    applyMode?.();
    const store = useChatRuntimeStore.getState();
    const params = recommendedValuesForPick(recommendation, store.activePresetSource, [
      ...store.presetEditedKeys,
      ...chatSamplingKeys(resolveQwenThinkingParams(model, !thinkingOn) ?? {}),
    ]);
    if (params === null) return;
    store.setParams({ ...store.params, ...params });
  };
  if (!deferWhileThreadSettingsLoad(apply)) apply();
}

/** A compare pane's request runs Qwen's sampling for its own thinking mode, under the same preset holds. */
export function withComparePaneQwenSampling<
  T extends Pick<
    ReturnType<typeof useChatRuntimeStore.getState>,
    | "params"
    | "supportsReasoning"
    | "reasoningEnabled"
    | "reasoningAlwaysOn"
    | "activePresetSource"
    | "presetEditedKeys"
  >,
>(runtime: T, pane: unknown): T {
  // A Qwen3 model with no thinking mode (Qwen3-Coder) keeps its own sampling, as on load.
  if (!(isComparePaneKey(pane) && (runtime.supportsReasoning || runtime.reasoningAlwaysOn))) {
    return runtime;
  }
  const model = runtime.params.checkpoint?.toLowerCase() ?? "";
  const thinkingOn = runtime.reasoningEnabled || runtime.reasoningAlwaysOn;
  const values = recommendedValuesForPick(
    resolveQwenThinkingParams(model, thinkingOn),
    runtime.activePresetSource,
    [
      ...runtime.presetEditedKeys,
      ...chatSamplingKeys(resolveQwenThinkingParams(model, !thinkingOn) ?? {}),
    ],
  );
  return values ? { ...runtime, params: { ...runtime.params, ...values } } : runtime;
}
