// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ReactNode,
  createContext,
  useContext,
  useLayoutEffect,
  useMemo,
  useRef,
} from "react";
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
  makeVideo: (item: LibraryItem) => void;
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
  const latest = useRef(value);
  useLayoutEffect(() => {
    latest.current = value;
  }, [value]);
  const { folders } = value;
  const steady = useMemo<LibraryActions>(
    () => ({
      folders,
      openItem: (item) => latest.current.openItem(item),
      openFolder: (id) => latest.current.openFolder(id),
      chatAbout: (target) => latest.current.chatAbout(target),
      editImage: (item) => latest.current.editImage(item),
      makeVideo: (item) => latest.current.makeVideo(item),
      toggleFavorite: (item) => latest.current.toggleFavorite(item),
      download: (item) => latest.current.download(item),
      rename: (target) => latest.current.rename(target),
      moveTo: (target, folderId) => latest.current.moveTo(target, folderId),
      moveToNewFolder: (target) => latest.current.moveToNewFolder(target),
      remove: (target) => latest.current.remove(target),
    }),
    [folders],
  );
  return <LibraryActionsContext.Provider value={steady}>{children}</LibraryActionsContext.Provider>;
}

export function useLibraryActions(): LibraryActions {
  const actions = useContext(LibraryActionsContext);
  if (!actions) throw new Error("useLibraryActions outside LibraryActionsProvider");
  return actions;
}
