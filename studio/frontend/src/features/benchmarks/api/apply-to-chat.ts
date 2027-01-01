// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Hands a winning row back to chat: its Run Settings take the row's values and the
// model reloads with them, so the next message runs at the measured speed.

import {
  applyActiveModelStatusToStore,
  getInferenceStatus,
  isExternalModelId,
  loadModel,
  useChatRuntimeStore,
} from "@/features/chat";
import { benchmarkAccountActive, benchmarkFetch, requireBenchmarkAccount } from "../lib/benchmark-account";
import { type Variant, variantLoad } from "../lib/bench-math";
import { adoptLoadedModel, chatBaseLoad, getChatModelStatus, loadedModelKey } from "./chat-base";

export async function applyVariantToChat(
  variant: Variant,
  modelPath?: string | null,
  ggufVariant?: string | null,
): Promise<void> {
  const status = await getChatModelStatus();
  const target = modelPath ?? status.active_model;
  if (!target) throw new Error("Load a model in chat first.");
  const same =
    target === status.active_model &&
    (ggufVariant === undefined || ggufVariant === status.gguf_variant);
  const base = same
    ? await chatBaseLoad(status)
    : {
        ...(await chatBaseLoad(
          { ...status, active_model: target, gguf_variant: ggufVariant ?? null },
          false,
        )),
        // chatBaseLoad falls back to chat's quant, which belongs to another model here.
        gguf_variant: ggufVariant ?? null,
      };
  requireBenchmarkAccount();
  const payload = variantLoad(base, variant);
  // The sheet's own fields move first, so a poll landing mid-load cannot revert them.
  const prev = useChatRuntimeStore.getState();
  const rollback = {
    speculativeType: prev.speculativeType,
    specDraftNMax: prev.specDraftNMax,
    loadedLlamaExtraArgs: prev.loadedLlamaExtraArgs,
  };
  useChatRuntimeStore.setState({
    speculativeType: payload.speculative_type ?? null,
    specDraftNMax: payload.spec_draft_n_max ?? null,
    loadedLlamaExtraArgs: payload.llama_extra_args ?? [],
  });
  try {
    await loadModel(payload, { runtime: "chat", request: benchmarkFetch });
  } catch (err) {
    // The load failed, so the server still runs the old settings: put the sheet back.
    if (benchmarkAccountActive()) useChatRuntimeStore.setState(rollback);
    throw err;
  }
  // A poll for the previous kept slot cannot repair a missed handoff. Retry
  // just the selected slot read, never the successful load.
  const slot = loadedModelKey(payload.model_path, payload.gguf_variant);
  const read = () => getInferenceStatus(undefined, slot, benchmarkFetch);
  const applied = await read().catch(async () => {
    requireBenchmarkAccount();
    try {
      return await read();
    } catch (err) {
      requireBenchmarkAccount();
      throw new Error("Model loaded, but Chat could not refresh its settings.", { cause: err });
    }
  });
  requireBenchmarkAccount();
  if (isExternalModelId(prev.params.checkpoint)) applyActiveModelStatusToStore(applied);
  else await adoptLoadedModel(applied);
}
