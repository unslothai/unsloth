// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Stubs the chat, images and video barrels and the embedder; /unload 409s like the backend while a chat
// is generating unless forced.

type UnloadPayload = { model_path: string; force_cancel_active?: boolean };

export const state = {
  active: null as string | null,
  loaded: [] as string[],
  servingCheckpoints: [] as string[],
  servingQuants: [] as (string | null)[],
  embeddingLoaded: false,
  media: { loaded: false } as { loaded: boolean; repo_id?: string; resident_load_id?: string | null },
  generating: false,
  confirmAnswer: { proceed: true, forceCancelActive: false },
  confirmCalls: [] as { action: string; effect: string; model?: string }[],
  unloads: [] as UnloadPayload[],
  queueStops: [] as string[][],
  newChatModel: "",
};

export function resetStub({
  active = null as string | null,
  loaded = [] as string[],
  servingCheckpoints = [] as string[],
  servingQuants = [] as (string | null)[],
  embeddingLoaded = false,
  generating = false,
} = {}): void {
  state.active = active;
  state.loaded = [...loaded];
  state.servingCheckpoints = [...servingCheckpoints];
  state.servingQuants = [...servingQuants];
  state.embeddingLoaded = embeddingLoaded;
  state.media = { loaded: false };
  state.generating = generating;
  state.confirmAnswer = { proceed: true, forceCancelActive: false };
  state.confirmCalls = [];
  state.unloads = [];
  state.queueStops = [];
  state.newChatModel = "";
}

export async function getInferenceStatus() {
  return {
    active_model: state.active,
    loaded: [...state.loaded],
    serving_checkpoints: [...state.servingCheckpoints],
    serving_quants: [...state.servingQuants],
  };
}

export function servedInferenceCheckpointId(status: {
  active_model: string | null;
}): string | null {
  return status.active_model ?? null;
}

export function isExternalModelId() {
  return false;
}

export async function unloadModel(payload: UnloadPayload): Promise<void> {
  state.unloads.push(payload);
  if (state.generating && !payload.force_cancel_active) {
    throw new Error(
      "Unloading this model would stop 1 chat that is still generating. Stop them first, or retry with force_cancel_active.",
    );
  }
  state.generating = false;
  state.loaded = state.loaded.filter((name) => name !== payload.model_path);
  // A bare repo id or its :QUANT form reaches the same slot.
  const kept = state.servingCheckpoints
    .map((checkpoint, i) => ({ checkpoint, quant: state.servingQuants[i] }))
    .filter(
      ({ checkpoint, quant }) =>
        checkpoint !== payload.model_path &&
        `${checkpoint}:${quant}` !== payload.model_path,
    );
  state.servingCheckpoints = kept.map(({ checkpoint }) => checkpoint);
  if (state.servingQuants.length > 0) {
    state.servingQuants = kept.map(({ quant }) => quant ?? null);
  }
  if (state.active === payload.model_path) state.active = null;
}

export async function confirmStopRunningChatsIfNeeded(
  action: string,
  effect: string,
  model?: string,
) {
  state.confirmCalls.push({ action, effect, model });
  const answer = state.generating
    ? state.confirmAnswer
    : { proceed: true, forceCancelActive: false };
  const threads = state.generating ? ["running-thread"] : [];
  return { ...answer, promptQueueThreadIds: threads, preStreamRunTokens: [] };
}

export function requestScopedLocalPromptQueueStop(threadIds: string[]) {
  state.queueStops.push(threadIds);
}

export const useChatRuntimeStore = {
  getState: () => ({ params: { checkpoint: null }, clearCheckpoint() {} }),
};
export function trackNewChatModelEject() {
  return (ejected: readonly string[]) => {
    if (ejected.includes(state.newChatModel)) state.newChatModel = "";
  };
}

export async function getDiffusionStatus() {
  return state.media;
}
export async function unloadDiffusionModel() {
  return { loaded: false };
}
export async function getVideoStatus() {
  return state.media;
}
export async function unloadVideoModel() {
  return { loaded: false };
}

export async function unloadEmbeddingModel() {
  state.embeddingLoaded = false;
  return { backendLoaded: false };
}
export const useEmbeddingModelStore = {
  getState: () => ({
    applyResidency: async (request: () => Promise<unknown>) => {
      await request();
    },
  }),
};
