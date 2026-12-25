// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ChatImageModel,
  getDiffusionStatus,
  listChatImageModels,
  unloadDiffusionModel,
} from "@/features/images/api";
import { notifyModelEjected } from "@/lib/model-lifecycle-events";
import { toast } from "@/lib/toast";
import { getFullAccessAllowed } from "@/features/auth/login-client";
import { isAccountOwner } from "@/features/auth/account-session";
import { localMediaReadyFromStatus, useChatRuntimeStore } from "./stores/chat-runtime-store";
import {
  generatorName,
  isConnectedGenerator,
  useCreateImageConfirmStore,
  useCreateImageStore,
} from "./stores/create-image-store";
import { useExternalProvidersStore } from "./stores/external-providers-store";
import { parseExternalModelId } from "./external-providers";

let preparing = 0;
let ejects = 0;

/** Wraps a load POST: Eject before the backend registers the load still cancels it. */
export async function trackCreateImageLoad(start: () => Promise<unknown>): Promise<void> {
  const ejectsAtStart = ejects;
  preparing += 1;
  try {
    await start();
  } finally {
    preparing -= 1;
  }
  if (ejects !== ejectsAtStart && !useCreateImageStore.getState().enabled) {
    await unloadDiffusionModel().catch(() => undefined);
    throw new Error("Create image was turned off.");
  }
}

/** Deep Research runs its own tools, so it goes off. */
export function turnOnCreateImage(): void {
  useCreateImageStore.getState().setEnabled(true);
  const runtime = useChatRuntimeStore.getState();
  if (runtime.deepResearchEnabled) runtime.setDeepResearchEnabled(false);
}

/** The route refuses this computer's model by name to all but the owner, and to everyone once a managed account
 *  exists. A connected one stays the owner's to use. */
export function localCreateImageSwapAllowed(): boolean {
  return isAccountOwner() && getFullAccessAllowed();
}

export function connectedGeneratorForTurn(): string | null {
  const { generator } = useCreateImageStore.getState();
  if (!isConnectedGenerator(generator) || !isAccountOwner()) return null;
  const { providers, connectionsEnabled } = useExternalProvidersStore.getState();
  const providerId = parseExternalModelId(generator)?.providerId;
  return connectionsEnabled && providers.some((p) => p.id === providerId) ? generator : null;
}

export async function createImageGeneratorForTurn(): Promise<string | null> {
  const ejectsAtStart = ejects;
  const kept = useCreateImageStore.getState().generator;
  const stored = isConnectedGenerator(kept) ? null : kept;
  const status = await getDiffusionStatus().catch(() => null);
  // An Eject that landed during the read wins: this turn must not load the model back.
  if (ejects !== ejectsAtStart || !useCreateImageStore.getState().enabled) return null;
  if (!status?.loaded) {
    if (stored) return stored;
    const swap = await getDiffusionStatus(undefined, { explicitImage: true }).catch(() => null);
    if (ejects !== ejectsAtStart || !useCreateImageStore.getState().enabled) return null;
    return swap?.chat_swap_model ?? null;
  }
  if (!localMediaReadyFromStatus(status, null).image) return null;
  const repoId = status.display_repo_id ?? status.repo_id ?? null;
  if (!repoId) return stored;
  // A swap leaves it unloaded after this turn: the next one must ask for it again.
  const resident = generatorName(repoId, status.gguf_filename);
  useCreateImageStore.getState().setGenerator(resident);
  return resident;
}

export async function createImageModelReady(): Promise<boolean | null> {
  try {
    // The MCP tool calls /images/generate, which never swaps the chat model out: only a loaded model counts.
    const status = await getDiffusionStatus();
    return localMediaReadyFromStatus({ ...status, chat_swap_available: false }, null).image;
  } catch {
    return null;
  }
}

export function deviceImageModels(): Promise<ChatImageModel[]> {
  return listChatImageModels().catch(() => []);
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
  if (isConnectedGenerator(useCreateImageStore.getState().generator)) {
    useCreateImageStore.getState().setEnabled(false);
    return;
  }
  useCreateImageConfirmStore.setState({ latest: null, pending: null });
  useCreateImageStore.getState().setEnabled(false);
  ejects += 1;
  const status = await getDiffusionStatus().catch(() => null);
  const name = status?.loaded
    ? (status.display_repo_id ?? status.repo_id ?? null)
    : null;
  // A load still in flight is cancelled by the same unload.
  const loading = !status?.loaded && (Boolean(status?.load_id) || preparing > 0);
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
