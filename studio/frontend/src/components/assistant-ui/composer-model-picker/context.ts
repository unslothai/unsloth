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
  /** `loraModels` comes from the chat store, whose refresh mark says when to read its folders again. */
  lorasFromChatStore?: boolean;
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
  downloadsDisabled?: boolean;
  clearsTrigger?: boolean;
  first?: { label: string; selected: boolean; onPick: () => void };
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
