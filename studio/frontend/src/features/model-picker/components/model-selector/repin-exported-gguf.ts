// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { listLoras } from "@/features/chat/api/chat-api";
import { pinKey, usePinnedModelsStore } from "./pinned-models";

/** An exported GGUF is pinned by one file. */
export async function repinExportedGgufAfterDelete(
  oldId: string,
  quant: string,
): Promise<void> {
  const state = usePinnedModelsStore.getState();
  const base = pinKey(oldId);
  const mine = state.pinned.filter(
    (key) => key === base || key.startsWith(`${base}::`),
  );
  const gone = pinKey(oldId, quant).toLowerCase();
  const dead = mine.find((key) => key.toLowerCase() === gone);
  if (dead) state.togglePinned(dead);
  const rest = mine.filter((key) => key !== dead);
  if (rest.length === 0) return;
  try {
    const parent = (path: string) =>
      path.slice(0, Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\")));
    const folder = parent(oldId);
    const { loras } = await listLoras();
    const next = loras.find(
      (lora) =>
        lora.source === "exported" &&
        lora.export_type === "gguf" &&
        parent(lora.adapter_path) === folder,
    );
    if (!next) {
      state.unpinRepo(oldId);
      return;
    }
    for (const key of rest) {
      state.replacePinned(
        key,
        pinKey(next.adapter_path) + key.slice(base.length),
      );
    }
  } catch {
    state.unpinRepo(oldId);
  }
}
