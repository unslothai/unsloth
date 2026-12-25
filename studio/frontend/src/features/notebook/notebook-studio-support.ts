// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  isGrpoSupported,
  isTrainingModelTypeSupportedOnDevice,
} from "@/features/training/lib/training-methods";
import { useTrainingConfigStore } from "@/features/training/stores/training-config-store";
import type { ModelType } from "@/types/training";

export type NotebookStudioMethod = "grpo" | "dpo" | "orpo" | "kto";

type NotebookSupportFields = {
  category: string;
  studio_model: string | null;
  studio_method?: NotebookStudioMethod | null;
};

const CATEGORY_MODEL_TYPE: Partial<Record<string, ModelType>> = {
  audio: "audio",
  embedding: "embeddings",
};

/** RL and preference recipes open in Studio only when the catalog names their method and model. */
export function studioSupportsNotebook(notebook: NotebookSupportFields): boolean {
  if (notebook.category !== "grpo") return true;
  return Boolean(notebook.studio_method && notebook.studio_model);
}

/** The model types the Train picker refuses on this device (audio, embeddings on Mac). */
export function deviceSupportsNotebook(
  notebook: NotebookSupportFields,
  deviceType?: string,
): boolean {
  if (notebook.studio_method) return isGrpoSupported("text", deviceType);
  return isTrainingModelTypeSupportedOnDevice(
    CATEGORY_MODEL_TYPE[notebook.category] ?? null,
    deviceType,
  );
}

/** Waits for the model's defaults to land first: they reset the method and learning rate. */
export function applyNotebookStudioMethod(method: NotebookStudioMethod): void {
  const store = useTrainingConfigStore;
  const apply = () => {
    const state = store.getState();
    if (method === "grpo") {
      state.setTrainingMethod("grpo");
      return;
    }
    state.setTrainingMethod("preference");
    // A loss type belongs to one method, so the switch drops it back to TRL's default.
    state.setPreference({ method, lossType: null });
  };
  const start = store.getState();
  if (!start.isLoadingModelDefaults) {
    apply();
    return;
  }
  const model = start.selectedModel;
  const unsubscribe = store.subscribe((state) => {
    if (state.selectedModel !== model) {
      unsubscribe();
      return;
    }
    if (state.isLoadingModelDefaults) return;
    unsubscribe();
    apply();
  });
}
