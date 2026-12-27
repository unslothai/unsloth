// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type EmbeddingModelResolution,
  resolveEmbeddingModel,
  unloadEmbeddingModel,
  updateEmbeddingModelSettings,
} from "../api/embedding-model";
import { useEmbeddingModelStore } from "../stores/embedding-model-store";

export type EmbeddingSwitchResult =
  | { status: "saved"; needsDownload: boolean | null }
  | { status: "superseded" }
  | { status: "failed"; message: string };

export async function switchEmbeddingModel(
  model: string,
  hfToken: string | undefined,
): Promise<EmbeddingSwitchResult> {
  const store = useEmbeddingModelStore.getState();
  const reservation = store.beginSave();
  let plan: EmbeddingModelResolution | null = null;
  try {
    plan = await resolveEmbeddingModel(model, { hfToken });
  } catch {
    // Resolve is advisory; the save still verifies.
  }
  if (!store.isSaveCurrent(reservation)) return { status: "superseded" };
  if (plan?.error) return { status: "failed", message: plan.error };
  try {
    const stood = await store.save(
      () =>
        updateEmbeddingModelSettings(model, {
          hfToken,
          ggufRepo: plan?.backend === "llama" ? (plan.downloadRepo ?? null) : null,
          backend: plan?.backend ?? null,
        }),
      reservation,
    );
    if (!stood) return { status: "superseded" };
    return {
      status: "saved",
      needsDownload: plan ? Boolean(!plan.cached && plan.downloadRepo) : null,
    };
  } catch (error) {
    return { status: "failed", message: error instanceof Error ? error.message : "" };
  }
}

export async function ejectEmbeddingModel(): Promise<void> {
  await useEmbeddingModelStore.getState().applyResidency(unloadEmbeddingModel);
}

export const MULTILINGUAL_EMBEDDING_MODEL = "unsloth/embeddinggemma-2";

export function embeddingModelName(model: string): string {
  const id = model.trim().replace(/[\\/]+$/, "");
  return id.slice(Math.max(id.lastIndexOf("/"), id.lastIndexOf("\\")) + 1) || id;
}

export function embeddingModelOwner(model: string): string {
  const id = model.trim();
  // Mirrors backend is_local_path forms needing no disk check.
  if (!id || /^[/.~]/.test(id) || id.includes("\\") || id.includes(":")) return "";
  const slash = id.indexOf("/");
  return slash === -1 ? "sentence-transformers" : id.slice(0, slash);
}
