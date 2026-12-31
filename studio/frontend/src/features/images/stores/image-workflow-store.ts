// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { WorkflowId } from "../workflows";

export interface AdapterDeployRequest {
  baseRepo: string;
  family: string;
  /** Absent means `family`. */
  families?: string[];
  catalogPath: string;
  trigger: string;
}

/** `supported` null = nothing loaded: all selectable. */
interface ImageWorkflowState {
  workflow: WorkflowId;
  autoPicked: boolean;
  pageMode: "create" | "train";
  supported: WorkflowId[] | null;
  setWorkflow: (id: WorkflowId) => void;
  autoPickWorkflow: (id: WorkflowId) => void;
  setPageMode: (mode: "create" | "train") => void;
  setSupported: (ids: WorkflowId[] | null) => void;
  pendingDeploy: AdapterDeployRequest | null;
  requestDeploy: (request: AdapterDeployRequest) => void;
  takeDeploy: () => AdapterDeployRequest | null;
  trainingCompletions: number;
  noteTrainingComplete: () => void;
}

export const useImageWorkflowStore = create<ImageWorkflowState>((set, get) => ({
  workflow: "create",
  autoPicked: false,
  pageMode: "create",
  supported: null,
  setWorkflow: (workflow) => set({ workflow, pageMode: "create", autoPicked: false }),
  autoPickWorkflow: (workflow) => set({ workflow, pageMode: "create", autoPicked: true }),
  setPageMode: (pageMode) => set({ pageMode }),
  setSupported: (supported) => set({ supported }),
  pendingDeploy: null,
  requestDeploy: (pendingDeploy) => set({ pendingDeploy }),
  takeDeploy: () => {
    const request = get().pendingDeploy;
    if (request) set({ pendingDeploy: null });
    return request;
  },
  trainingCompletions: 0,
  noteTrainingComplete: () =>
    set((s) => ({ trainingCompletions: s.trainingCompletions + 1 })),
}));

export function isWorkflowEnabled(
  id: WorkflowId,
  supported: WorkflowId[] | null,
): boolean {
  return supported === null || supported.includes(id);
}
