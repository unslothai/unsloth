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
import { createContext, useContext, useMemo, useState } from "react";

export interface ComposerModelPickerSource {
  models: readonly ModelOption[];
  loraModels: readonly LoraModelOption[];
  lorasFromChatStore?: boolean;
  externalModels: readonly ExternalModelOption[];
  onPick: (id: string, meta: ModelSelectorChangeMeta) => void;
  eject: (modelId?: string) => void;
  ejectAll: () => void;
  externalConnections: readonly ExternalConnectionRef[];
  open: boolean;
  onOpenChange: (open: boolean) => void;
  configRequest: ModelConfigHandoffRequest | null;
  onConfigRequestAdopted: (requestId: string) => void;
  onFoldersChange: () => void;
  onModelsChange: (deleted?: DeletedModelRef) => void;
  deleteDisabled: boolean;
  activeModelConfig: PerModelConfig | null;
  activeModelCheckpoint?: string | null;
  loadedContextLength: number | null;
  loaded: boolean;
  browseOnly?: boolean;
  downloadsDisabled?: boolean;
  clearsTrigger?: boolean;
  first?: { label: string; selected: boolean; onPick: () => void };
  connectedSettings?: { id: string; open: () => void } | null;
  listsAudioChat?: boolean;
  hiddenIds?: ReadonlySet<string>;
  connections?: boolean;
  selection?: {
    id: string;
    reasoningPane?: ComparePaneKey;
    pairId?: string;
    ggufVariant: string | null;
    loaded?: boolean;
    ejectsAny?: boolean;
    loading?: boolean;
    placeholder?: string;
    chevron?: boolean;
    config?: PerModelConfig | null;
  };
}

const NOT_FOR_ROWS = [
  "open",
  "configRequest",
  "activeModelConfig",
  "loadedContextLength",
] as const;
export type RowSource = Omit<
  ComposerModelPickerSource,
  (typeof NOT_FOR_ROWS)[number]
>;

export function sameSourceForRows(
  a: ComposerModelPickerSource | null,
  b: ComposerModelPickerSource | null,
): boolean {
  if (a === null || b === null) {
    return a === b;
  }
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]) as Set<keyof ComposerModelPickerSource>;
  for (const key of NOT_FOR_ROWS) {
    keys.delete(key);
  }
  return [...keys].every((key) => Object.is(a[key], b[key]));
}

export const ComposerModelPickerContext =
  createContext<ComposerModelPickerSource | null>(null);

export function useComposerModelPickerSource(): ComposerModelPickerSource | null {
  return useContext(ComposerModelPickerContext);
}

/** Side chats share the model controls, not the primary composer's popover or config handoff. */
export function useSideChatModelPickerSource(
  active: boolean,
  onOpen: () => void,
): ComposerModelPickerSource | null {
  const source = useComposerModelPickerSource();
  const [open, setOpen] = useState(false);
  if (!active && open) setOpen(false);
  return useMemo(
    () => source ? {
      ...source,
      open: active && open,
      onOpenChange: (next) => {
        if (active && next && !open) onOpen();
        setOpen(active && next);
      },
      configRequest: null,
    } : null,
    [source, active, open, onOpen],
  );
}
