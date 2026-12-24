// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "@/lib/sync-across-windows";
import { attachedLoraAdapters } from "./lora-adapter-args";
import { normalizeModelIdentity } from "./model-identity";

export interface RememberedLora {
  path: string;
  scale: number;
}

export interface ModelLora extends RememberedLora {
  enabled: boolean;
}

interface ModelLorasState {
  byModel: Record<string, RememberedLora[]>;
  remember: (modelId: string, loras: readonly RememberedLora[]) => void;
}

// Only the adapters a model was given. Never write this back onto llamaExtraArgs, which alone says what
// is on and at what scale: saved sets, imports and typed arguments set it too.
export const useModelLorasStore = create<ModelLorasState>()(
  persist(
    (set) => ({
      byModel: {},
      remember: (modelId, loras) =>
        set(({ byModel }) => ({
          byModel: {
            ...byModel,
            [normalizeModelIdentity(modelId)]: loras.map(({ path, scale }) => ({ path, scale })),
          },
        })),
    }),
    { name: "unsloth_model_loras" },
  ),
);

syncAcrossWindows(useModelLorasStore);

/** Remembered adapters, on when ARGS attach them, then any attached adapter not remembered yet. */
export function modelLoras(
  remembered: readonly RememberedLora[],
  args: readonly string[] | null | undefined,
): ModelLora[] {
  const live = new Map(attachedLoraAdapters(args).map((a) => [a.path, a.scale ?? 1]));
  const known = new Set(remembered.map((r) => r.path));
  return [
    ...remembered.map(({ path, scale }) => ({
      path,
      scale: live.get(path) ?? scale,
      enabled: live.has(path),
    })),
    ...[...live]
      .filter(([path]) => !known.has(path))
      .map(([path, scale]) => ({ path, scale, enabled: true })),
  ];
}
