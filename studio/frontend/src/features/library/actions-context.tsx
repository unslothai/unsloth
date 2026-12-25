// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, createContext, useContext, useMemo } from "react";
import { useSteadyActions } from "@/hooks/use-steady-actions";
import type { LibraryFolder, LibraryItem } from "./api";

export type LibraryTarget =
  | { kind: "item"; item: LibraryItem }
  | { kind: "folder"; folder: LibraryFolder };

export interface LibraryActions {
  folders: LibraryFolder[];
  openItem: (item: LibraryItem) => void;
  openFolder: (folderId: string) => void;
  chatAbout: (target: LibraryTarget) => void;
  editImage: (item: LibraryItem) => void;
  toggleFavorite: (item: LibraryItem) => void;
  download: (item: LibraryItem) => void;
  rename: (target: LibraryTarget) => void;
  moveTo: (target: LibraryTarget, folderId: string | null) => void;
  moveToNewFolder: (target: LibraryTarget) => void;
  remove: (target: LibraryTarget) => void;
}

const LibraryActionsContext = createContext<LibraryActions | null>(null);

/** One object until the folders change, so a render of the page does not redraw every card; it runs the newest actions. */
export function LibraryActionsProvider({ value, children }: { value: LibraryActions; children?: ReactNode }) {
  const actions = useSteadyActions(value);
  const { folders } = value;
  const steady = useMemo<LibraryActions>(() => ({ folders, ...actions }), [folders, actions]);
  return <LibraryActionsContext.Provider value={steady}>{children}</LibraryActionsContext.Provider>;
}

export function useLibraryActions(): LibraryActions {
  const actions = useContext(LibraryActionsContext);
  if (!actions) throw new Error("useLibraryActions outside LibraryActionsProvider");
  return actions;
}
