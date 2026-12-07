// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { recommendedValuesForPick } from "../presets/preset-policy";
import {
  chatSamplingKeys,
  deferWhileThreadSettingsLoad,
  useChatRuntimeStore,
} from "../stores/chat-runtime-store";
// The table lives in qwen-sampling-table.ts to avoid a resolver -> store -> migration cycle.
import { resolveQwenThinkingParams } from "./qwen-sampling-table";

let latestRequest = 0;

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
      ...chatSamplingKeys(resolveQwenThinkingParams(model, !thinkingOn, activeGgufVariant) ?? {}),
    ]);
    if (params === null) return;
    store.setParams({ ...store.params, ...params });
  };
  if (!deferWhileThreadSettingsLoad(apply)) apply();
}
