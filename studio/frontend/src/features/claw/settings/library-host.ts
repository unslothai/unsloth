// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext, useContext } from "react";
import { PlainSectionsContext, SETTINGS_CARD } from "./settings-ui";

export interface LibraryHost {
  openSkills: (skill?: string) => void;
  showTelegram: () => void;
  leave: () => void;
}

export const LibraryHostContext = createContext<LibraryHost | null>(null);

export const useLibraryHost = (): LibraryHost | null => useContext(LibraryHostContext);

export function useCardClass(): string {
  return useContext(PlainSectionsContext) ? "flex flex-col divide-y divide-border/60" : SETTINGS_CARD;
}
