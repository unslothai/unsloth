// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export interface DeleteMessageRequest {
  threadKey: string;
  role: "user" | "assistant";
  confirm: () => void;
}

export const useDeleteMessageDialogStore = create<{
  request: DeleteMessageRequest | null;
  ask: (request: DeleteMessageRequest) => void;
  close: () => void;
}>((set) => ({
  request: null,
  ask: (request) => set({ request }),
  close: () => set({ request: null }),
}));
