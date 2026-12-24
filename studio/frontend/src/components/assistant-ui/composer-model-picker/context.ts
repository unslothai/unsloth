// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  DeletedModelRef,
  ExternalConnectionRef,
  ExternalModelOption,
  LoraModelOption,
  ModelConfigHandoffRequest,
  ModelOption,
  ModelSelectorChangeMeta,
  PerModelConfig,
} from "@/features/model-picker";
import type { ComparePaneKey } from "@/features/chat/stores/compare-reasoning-store";
import { createContext, useContext } from "react";

export interface ComposerModelPickerSource {
  models: readonly ModelOption[];
  loraModels: readonly LoraModelOption[];
  externalModels: readonly ExternalModelOption[];
  onPick: (id: string, meta: ModelSelectorChangeMeta) => void;
  eject: (modelId?: string) => void;
  ejectAll: () => void;
  /** So a model whose connection is gone keeps its name. */
  externalConnections: readonly ExternalConnectionRef[];
  open: boolean;
  onOpenChange: (open: boolean) => void;
  configRequest: ModelConfigHandoffRequest | null;
  onConfigRequestAdopted: (requestId: string) => void;
  onFoldersChange: () => void;
  onModelsChange: (deleted?: DeletedModelRef) => void;
  deleteDisabled: boolean;
  activeModelConfig: PerModelConfig | null;
  /** The checkpoint `activeModelConfig` belongs to, when `selection.id` may name it by its public id. */
  activeModelCheckpoint?: string | null;
  loadedContextLength: number | null;
  loaded: boolean;
  /** A panel opened to browse (Translate): the full list, never collapsed, opening on the models to download. */
  browseOnly?: boolean;
  /** Only what is here can be picked, so nothing to download is listed. */
  downloadsDisabled?: boolean;
  /** Opens on the roomier side, no taller than it, so the choice it belongs to stays in view. */
  clearsTrigger?: boolean;
  /** The choice above every list, such as following another setting. */
  first?: { label: string; selected: boolean; onPick: () => void };
  /** Where a connected model's settings are when not in Chat's own box: only `id` offers them, null no row. */
  connectedSettings?: { id: string; open: () => void } | null;
  listsAudioChat?: boolean;
  hiddenIds?: ReadonlySet<string>;
  /** False where only local models run (the API page): no Connected or provider tabs. */
  connections?: boolean;
  /** A choice owned outside Chat (Compare, API page): Eject only while `loaded`; reasoning only with `reasoningPane`. */
  selection?: {
    id: string;
    reasoningPane?: ComparePaneKey;
    ggufVariant: string | null;
    loaded?: boolean;
    ejectsAny?: boolean;
    loading?: boolean;
    placeholder?: string;
    /** False hides the dropdown chevron, as Chat does once it has a model. */
    chevron?: boolean;
    /** The settings this selection runs with, seeding its Run settings. */
    config?: PerModelConfig | null;
  };
}

export const ComposerModelPickerContext =
  createContext<ComposerModelPickerSource | null>(null);

export function useComposerModelPickerSource(): ComposerModelPickerSource | null {
  return useContext(ComposerModelPickerContext);
}
