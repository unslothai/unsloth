// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { listLoras } from "@/features/chat/api/chat-api";
import { pinKey, usePinnedModelsStore } from "./pinned-models";

/** An exported GGUF is keyed by one of its files: after a quant delete, drop that quant's pin and move the rest to a surviving file. */
export async function repinExportedGgufAfterDelete(
  oldId: string,
  quant?: string,
): Promise<void> {
  const state = usePinnedModelsStore.getState();
  const base = pinKey(oldId);
  const mine = state.pinned.filter(
    (key) => key === base || key.startsWith(`${base}::`),
  );
  const gone = quant ? pinKey(oldId, quant).toLowerCase() : null;
  const dead = mine.find((key) => key.toLowerCase() === gone);
  // Toggling a pinned key removes it.
  if (dead) state.togglePinned(dead);
  const rest = mine.filter((key) => key !== dead);
  if (rest.length === 0) return;
  try {
    const folder = oldId.slice(
      0,
      Math.max(oldId.lastIndexOf("/"), oldId.lastIndexOf("\\")),
    );
    const { loras } = await listLoras();
    const next = loras.find(
      (lora) =>
        lora.source === "exported" &&
        lora.export_type === "gguf" &&
        (lora.adapter_path.startsWith(`${folder}/`) ||
          lora.adapter_path.startsWith(`${folder}\\`)),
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
    if (rest.includes(base)) state.unpinRepo(oldId);
  }
}
