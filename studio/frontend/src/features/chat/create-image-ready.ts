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

/** Whether an image model can draw for Create image now (loaded, or swappable in); null when unknown. */
export async function createImageModelReady(): Promise<boolean | null> {
  try {
    return localMediaReadyFromStatus(await getDiffusionStatus(), null).image;
  } catch {
    return null;
  }
}

/** The image model loaded now (repo and GGUF file), or null. */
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

/** The repo id of the image model loaded now, or null. */
export async function loadedImageModel(): Promise<string | null> {
  return (await loadedImageInfo())?.repoId ?? null;
}

/** Eject: turns Create image off and unloads the image model with it, saying which. */
export async function ejectCreateImage(): Promise<void> {
  useCreateImageStore.getState().setEnabled(false);
  const name = await loadedImageModel();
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
