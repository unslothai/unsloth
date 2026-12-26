// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// /unload 409s mid-generation unless forced.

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

export const mediaState = {
  diffusion: null as null | { repo_id: string; load_id: string },
  video: null as null | { repo_id: string; load_id: string },
  diffusionUnloads: [] as (string | null | undefined)[],
  videoUnloads: [] as (string | null | undefined)[],
  swapOnNextStatus: null as null | "diffusion" | "video",
};

function mediaStatus(slot: "diffusion" | "video") {
  // A test that scripts the status through state.media (the #23305 media
  // tests) wins; otherwise the resident named here is the status.
  if (state.media.loaded) return state.media;
  const resident = mediaState[slot];
  if (!resident) return { loaded: false, repo_id: null, load_id: null, resident_load_id: null };
  return { loaded: true, repo_id: resident.repo_id, load_id: resident.load_id, resident_load_id: resident.load_id };
}

function maybeSwap(slot: "diffusion" | "video") {
  if (mediaState.swapOnNextStatus !== slot) return;
  mediaState.swapOnNextStatus = null;
  mediaState[slot] = { repo_id: "replacement/model", load_id: "load-b" };
}

export async function getDiffusionStatus() {
  const status = mediaStatus("diffusion");
  maybeSwap("diffusion");
  return status;
}
export async function unloadDiffusionModel(expectedLoadId?: string | null) {
  mediaState.diffusionUnloads.push(expectedLoadId);
  const resident = mediaState.diffusion;
  if (expectedLoadId && resident?.load_id !== expectedLoadId) {
    return { unloaded: false, outcome: "superseded" as const };
  }
  mediaState.diffusion = null;
  return { loaded: false, repo_id: resident?.repo_id ?? null };
}
export async function getVideoStatus() {
  const status = mediaStatus("video");
  maybeSwap("video");
  return status;
}
export async function unloadVideoModel(expectedLoadId?: string | null) {
  mediaState.videoUnloads.push(expectedLoadId);
  const resident = mediaState.video;
  if (expectedLoadId && resident?.load_id !== expectedLoadId) {
    return { unloaded: false, outcome: "superseded" as const };
  }
  mediaState.video = null;
  return { loaded: false, repo_id: resident?.repo_id ?? null };
}

export function resetMediaStub() {
  mediaState.diffusion = null;
  mediaState.video = null;
  mediaState.diffusionUnloads = [];
  mediaState.videoUnloads = [];
  mediaState.swapOnNextStatus = null;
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
