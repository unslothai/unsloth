// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type RecommendedSamplingKey,
  recommendedValuesForPick,
} from "../presets/preset-policy";
import {
  chatSamplingKeys,
  deferWhileThreadSettingsLoad,
  useChatRuntimeStore,
} from "../stores/chat-runtime-store";
import { isComparePaneKey } from "../stores/compare-reasoning-store";
// The table lives in qwen-sampling-table.ts to avoid a resolver -> store -> migration cycle.
import { isPresenceBumpQwen, resolveQwenThinkingParams } from "./qwen-sampling-table";

let latestRequest = 0;

/** The open chat's own sampling, as opposed to what the other mode wrote into it. */
function chatHeldKeys(
  model: string,
  thinkingOn: boolean,
  variant: string | null,
): RecommendedSamplingKey[] {
  const written = resolveQwenThinkingParams(model, !thinkingOn, variant) ?? {};
  const held = chatSamplingKeys(written);
  if (thinkingOn || !isPresenceBumpQwen(model)) return held;
  // Chats saved without edit markers can still hold the 0.6 thinking wrote before the 1.0 default.
  const heldBefore = chatSamplingKeys({ ...written, temperature: 0.6 });
  return held.filter((key) => heldBefore.includes(key));
}

export function applyQwenThinkingParams(thinkingOn: boolean, applyMode?: () => void): void {
  const request = ++latestRequest;
  const { params: { checkpoint }, activeGgufVariant } = useChatRuntimeStore.getState();
  const model = checkpoint?.toLowerCase() ?? "";
  const recommendation = resolveQwenThinkingParams(model, thinkingOn, activeGgufVariant);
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
      ...chatHeldKeys(model, thinkingOn, activeGgufVariant),
    ]);
    if (params === null) return;
    store.setParams({ ...store.params, ...params }, { fromThinkingMode: true });
  };
  if (!deferWhileThreadSettingsLoad(apply)) apply();
}

export function withComparePaneQwenSampling<
  T extends Pick<
    ReturnType<typeof useChatRuntimeStore.getState>,
    | "params"
    | "activeGgufVariant"
    | "supportsReasoning"
    | "reasoningEnabled"
    | "reasoningAlwaysOn"
    | "activePresetSource"
    | "presetEditedKeys"
  >,
>(runtime: T, pane: unknown): T {
  // Qwen3-Coder has no thinking mode: it keeps its own sampling, as on load.
  if (!(isComparePaneKey(pane) && (runtime.supportsReasoning || runtime.reasoningAlwaysOn))) {
    return runtime;
  }
  const model = runtime.params.checkpoint?.toLowerCase() ?? "";
  const thinkingOn = runtime.reasoningEnabled || runtime.reasoningAlwaysOn;
  const values = recommendedValuesForPick(
    resolveQwenThinkingParams(model, thinkingOn, runtime.activeGgufVariant),
    runtime.activePresetSource,
    [
      ...runtime.presetEditedKeys,
      ...chatHeldKeys(model, thinkingOn, runtime.activeGgufVariant),
    ],
  );
  return values ? { ...runtime, params: { ...runtime.params, ...values } } : runtime;
}
