// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  getDiffusionStatus,
  unloadDiffusionModel,
} from "@/features/images/api";
import { notifyModelEjected } from "@/lib/model-lifecycle-events";
import { toast } from "@/lib/toast";
import { localMediaReadyFromStatus } from "./stores/chat-runtime-store";
import { useCreateImageStore } from "./stores/create-image-store";

export async function createImageModelReady(): Promise<boolean | null> {
  try {
    // The MCP tool calls /images/generate, which never swaps the chat model out: only a loaded model counts.
    const status = await getDiffusionStatus();
    return localMediaReadyFromStatus({ ...status, chat_swap_available: false }, null).image;
  } catch {
    return null;
  }
}

export async function loadedImageInfo(): Promise<{
  repoId: string;
  filename: string | null;
} | null> {
  try {
    const status = await getDiffusionStatus();
    const repoId = status.loaded
      ? (status.display_repo_id ?? status.repo_id ?? null)
      : null;
    return repoId ? { repoId, filename: status.gguf_filename ?? null } : null;
  } catch {
    return null;
  }
}

export async function loadedImageModel(): Promise<string | null> {
  return (await loadedImageInfo())?.repoId ?? null;
}

export async function ejectCreateImage(): Promise<void> {
  useCreateImageStore.getState().setEnabled(false);
  const status = await getDiffusionStatus().catch(() => null);
  const name = status?.loaded
    ? (status.display_repo_id ?? status.repo_id ?? null)
    : null;
  // A load still in flight is cancelled by the same unload.
  const loading = !status?.loaded && Boolean(status?.load_id);
  if (!name && loading) {
    try {
      await unloadDiffusionModel();
      toast.success("Create image is off", { description: "Stopped loading the image model." });
    } catch (error) {
      toast.error("Create image is off, but the image model is still loading", {
        description: error instanceof Error ? error.message : String(error),
      });
    }
    return;
  }
  if (!name) {
    toast.success("Create image is off", {
      description: "No image model was loaded.",
    });
    return;
  }
  try {
    await unloadDiffusionModel();
    notifyModelEjected("image");
    toast.success("Create image is off", {
      description: `Unloaded ${name} to free memory.`,
    });
  } catch (error) {
    toast.error(`Create image is off, but ${name} is still loaded`, {
      description: error instanceof Error ? error.message : String(error),
    });
  }
}
