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
  listsAudioChat?: boolean;
  hiddenIds?: ReadonlySet<string>;
  connections?: boolean;
  selection?: {
    id: string;
    reasoningPane?: ComparePaneKey;
    pairId?: string;
    ggufVariant: string | null;
    loaded?: boolean;
    loading?: boolean;
    placeholder?: string;
    config?: PerModelConfig | null;
  };
}

const NOT_READ_BY_ROWS: ReadonlySet<string> = new Set<keyof ComposerModelPickerSource>([
  "open",
  "configRequest",
  "activeModelConfig",
  "loadedContextLength",
]);

/** Whether the picker's rows would draw and act the same from either source. */
export function sameSourceForRows(
  a: ComposerModelPickerSource | null,
  b: ComposerModelPickerSource | null,
): boolean {
  if (a === null || b === null) return a === b;
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]) as Set<keyof ComposerModelPickerSource>;
  return [...keys].every((key) => NOT_READ_BY_ROWS.has(key) || Object.is(a[key], b[key]));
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
