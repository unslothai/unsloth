// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { authFetch } from "@/features/auth";

export type ModelPickAccount = {
  active: () => boolean;
  request: typeof authFetch;
};

type PickRequests = Pick<
  typeof import("./chat-api"),
  | "getInferenceStatus"
  | "fetchGgufStagedMetadata"
  | "validateModel"
  | "loadModel"
  | "unloadModel"
  | "getGgufDownloadProgress"
  | "getDownloadProgress"
  | "getLoadProgress"
> & {
  prepareHfTokenForUse: typeof import("@/features/hf-auth").prepareHfTokenForUse;
  confirmGgufReview: typeof import("@/features/security").confirmGgufReview;
  confirmStopRunningChatsIfNeeded: typeof import("../utils/confirm-stop-running-chats").confirmStopRunningChatsIfNeeded;
};

// A pick can wait for a token prompt, confirmation, or an earlier load. Check both
// sides of each wait. The supplied transport also guards dispatch and every retry.
export function modelPickRequests(api: PickRequests, account?: ModelPickAccount): PickRequests {
  if (!account) return api;
  const { active, request } = account;
  async function checked<T>(operation: () => Promise<T>): Promise<T> {
    if (!active()) throw new Error("Model selection account changed.");
    const result = await operation();
    if (!active()) throw new Error("Model selection account changed.");
    return result;
  }
  return {
    prepareHfTokenForUse: (token, options) =>
      checked(() => api.prepareHfTokenForUse(token, { ...options, request, active })),
    confirmGgufReview: (review) => checked(() => api.confirmGgufReview(review, request)),
    confirmStopRunningChatsIfNeeded: (action, effect, model) =>
      checked(() => api.confirmStopRunningChatsIfNeeded(action, effect, model, request, active)),
    getInferenceStatus: (signal, model) =>
      checked(() => api.getInferenceStatus(signal, model, request)),
    fetchGgufStagedMetadata: (payload) =>
      checked(() => api.fetchGgufStagedMetadata(payload, request)),
    validateModel: (payload, options) =>
      checked(() => api.validateModel(payload, { ...options, request, active })),
    loadModel: (payload, options) =>
      checked(() => api.loadModel(payload, { ...options, request, active })),
    unloadModel: (payload, headers) =>
      checked(() => api.unloadModel(payload, headers, request)),
    getGgufDownloadProgress: (id, variant, bytes, token, precision) =>
      checked(() => api.getGgufDownloadProgress(id, variant, bytes, token, precision, request)),
    getDownloadProgress: (id, token, mlx) =>
      checked(() => api.getDownloadProgress(id, token, mlx, request)),
    getLoadProgress: () => checked(() => api.getLoadProgress(request)),
  };
}
