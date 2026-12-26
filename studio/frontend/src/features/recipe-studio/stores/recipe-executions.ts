// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { RecipeExecutionKind } from "../execution-types";
import type { RecipeExecutionRecord } from "../execution-types";
import { sortExecutions, withExecutionDefaults } from "../executions/execution-helpers";

export type RecipeRunSettings = {
  batchSize: number;
  batchEnabled: boolean;
  mergeBatches: boolean;
  llmParallelRequests: number | null;
  nonInferenceWorkers: number;
  maxConversationRestarts: number;
  maxConversationCorrectionSteps: number;
  disableEarlyShutdown: boolean;
  shutdownErrorRate: number;
  shutdownErrorWindow: number;
};

const DEFAULT_RUN_SETTINGS: RecipeRunSettings = {
  batchSize: 1000,
  batchEnabled: false,
  mergeBatches: false,
  llmParallelRequests: null,
  nonInferenceWorkers: 4,
  maxConversationRestarts: 5,
  maxConversationCorrectionSteps: 0,
  disableEarlyShutdown: true,
  shutdownErrorRate: 0.5,
  shutdownErrorWindow: 10,
};

// Outside the store on purpose: a recipe that is opened again is still busy with its own run.
const busyRecipes: Record<RecipeExecutionKind, Set<string>> = {
  preview: new Set(),
  full: new Set(),
};

type RecipeExecutionsState = {
  /** The recipe on screen; every run field below belongs to it. */
  recipeId: string | null;
  runDialogOpen: boolean;
  runDialogKind: RecipeExecutionKind;
  previewRows: number;
  fullRows: number;
  fullRunName: string;
  runErrors: string[];
  runSettings: RecipeRunSettings;
  previewLoading: boolean;
  fullLoading: boolean;
  executions: RecipeExecutionRecord[];
  selectedExecutionId: string | null;
  setRunDialogOpen: (open: boolean) => void;
  setRunDialogKind: (kind: RecipeExecutionKind) => void;
  setPreviewRows: (rows: number) => void;
  setFullRows: (rows: number) => void;
  setFullRunName: (name: string) => void;
  setRunErrors: (errors: string[]) => void;
  setRunSettings: (patch: Partial<RecipeRunSettings>) => void;
  setRunLoading: (
    recipeId: string,
    kind: RecipeExecutionKind,
    loading: boolean,
  ) => void;
  setExecutions: (records: RecipeExecutionRecord[]) => void;
  upsertExecution: (record: RecipeExecutionRecord) => void;
  selectExecution: (id: string | null) => void;
  resetForRecipe: (recipeId: string) => void;
};

const INITIAL_STATE = {
  recipeId: null,
  runDialogOpen: false,
  runDialogKind: "preview",
  previewRows: 5,
  fullRows: 100,
  fullRunName: "",
  runErrors: [],
  runSettings: DEFAULT_RUN_SETTINGS,
  previewLoading: false,
  fullLoading: false,
  executions: [],
  selectedExecutionId: null,
} satisfies Pick<
  RecipeExecutionsState,
  | "recipeId"
  | "runDialogOpen"
  | "runDialogKind"
  | "previewRows"
  | "fullRows"
  | "fullRunName"
  | "runErrors"
  | "runSettings"
  | "previewLoading"
  | "fullLoading"
  | "executions"
  | "selectedExecutionId"
>;

export const useRecipeExecutionsStore = create<RecipeExecutionsState>((set) => ({
  ...INITIAL_STATE,
  setRunDialogOpen: (open) => set({ runDialogOpen: open }),
  setRunDialogKind: (kind) =>
    set((state) => {
      if (state.runDialogKind === "preview" && kind === "full") {
        return {
          runDialogKind: kind,
          fullRows: 100,
          runSettings: {
            ...state.runSettings,
            batchEnabled: false,
          },
        };
      }
      return { runDialogKind: kind };
    }),
  setPreviewRows: (rows) =>
    set({ previewRows: Number.isFinite(rows) && rows > 0 ? Math.floor(rows) : 1 }),
  setFullRows: (rows) =>
    set({ fullRows: Number.isFinite(rows) && rows > 0 ? Math.floor(rows) : 1 }),
  setFullRunName: (name) => set({ fullRunName: name }),
  setRunErrors: (errors) => set({ runErrors: errors }),
  setRunSettings: (patch) =>
    set((state) => ({
      runSettings: {
        ...state.runSettings,
        ...patch,
      },
    })),
  setRunLoading: (recipeId, kind, loading) => {
    if (loading) {
      busyRecipes[kind].add(recipeId);
    } else {
      busyRecipes[kind].delete(recipeId);
    }
    set((state) => {
      if (state.recipeId !== recipeId) {
        return state;
      }
      return kind === "preview"
        ? { previewLoading: loading }
        : { fullLoading: loading };
    });
  },
  setExecutions: (records) =>
    set((state) => {
      // A live run may have reported while the saved list was loading: its record is newer.
      const live = new Set(state.executions.map((item) => item.id));
      const normalized = sortExecutions([
        ...state.executions,
        ...records
          .filter((item) => !live.has(item.id))
          .map(withExecutionDefaults),
      ]);
      return {
        executions: normalized,
        selectedExecutionId: normalized[0]?.id ?? null,
      };
    }),
  upsertExecution: (record) =>
    set((state) => {
      // A run goes on after its recipe is left, but it must not show up in another one.
      if (state.recipeId !== record.recipeId) {
        return state;
      }
      const normalized = withExecutionDefaults(record);
      const withoutCurrent = state.executions.filter((item) => item.id !== normalized.id);
      return {
        executions: sortExecutions([normalized, ...withoutCurrent]),
        selectedExecutionId:
          withoutCurrent.length === state.executions.length
            ? normalized.id
            : state.selectedExecutionId,
      };
    }),
  selectExecution: (id) => set({ selectedExecutionId: id }),
  resetForRecipe: (recipeId) =>
    set({
      ...INITIAL_STATE,
      recipeId,
      previewLoading: busyRecipes.preview.has(recipeId),
      fullLoading: busyRecipes.full.has(recipeId),
    }),
}));
