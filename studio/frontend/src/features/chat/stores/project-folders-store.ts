// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A chat mapped to a missing or foreign-project folder sits at the project root.

import { create } from "zustand";
import { persist } from "zustand/middleware";

import { syncAcrossWindows } from "../../../lib/sync-across-windows.ts";

export const FOLDER_NAME_MAX = 60;

export interface ProjectFolder {
  id: string;
  projectId: string;
  parentId: string | null;
  name: string;
  createdAt?: number;
  modifiedAt?: number;
}

export interface ProjectFoldersState {
  folders: ProjectFolder[];
  folderByChatId: Record<string, string>;
  openProjectIds: string[];
  openFolderIds: string[];
  setProjectOpen: (projectId: string, open: boolean) => void;
  setFolderOpen: (folderId: string, open: boolean) => void;
  createFolder: (
    projectId: string,
    parentId: string | null,
    name: string,
  ) => string | null;
  renameFolder: (folderId: string, name: string) => void;
  deleteFolder: (folderId: string) => void;
  setChatFolder: (chatId: string, folderId: string | null) => void;
}

export function normalizeFolderName(name: string): string {
  return name.replace(/\s+/g, " ").trim().slice(0, FOLDER_NAME_MAX);
}

function newFolderId(): string {
  // randomUUID needs a secure context, which a LAN address over plain http is not.
  return typeof crypto !== "undefined" &&
    typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

/** Prototype-free so chat ids like "constructor" do not read as filed. */
export function chatFolderMap(
  from?: Record<string, string>,
): Record<string, string> {
  const map = Object.create(null) as Record<string, string>;
  if (from) {
    for (const [chatId, folderId] of Object.entries(from)) {
      map[chatId] = folderId;
    }
  }
  return map;
}

export function childFolders(
  folders: readonly ProjectFolder[],
  projectId: string,
  parentId: string | null,
): ProjectFolder[] {
  return folders.filter(
    (folder) => folder.projectId === projectId && folder.parentId === parentId,
  );
}

export function folderTree(
  folders: readonly ProjectFolder[],
  projectId: string,
): { folder: ProjectFolder; depth: number }[] {
  const out: { folder: ProjectFolder; depth: number }[] = [];
  const walk = (parentId: string | null, depth: number): void => {
    for (const folder of childFolders(folders, projectId, parentId)) {
      out.push({ folder, depth });
      walk(folder.id, depth + 1);
    }
  };
  walk(null, 0);
  return out;
}

export function resolveChatFolderId(
  folders: readonly ProjectFolder[],
  folderByChatId: Record<string, string>,
  chatId: string,
  projectId: string,
): string | null {
  const folderId = folderByChatId[chatId];
  if (!folderId) {
    return null;
  }
  const folder = folders.find((f) => f.id === folderId);
  return folder && folder.projectId === projectId ? folderId : null;
}

export function chatsInFolder(
  folders: readonly ProjectFolder[],
  folderByChatId: Record<string, string>,
  chatIds: readonly string[],
  projectId: string,
  folderId: string | null,
): string[] {
  return chatIds.filter(
    (chatId) =>
      resolveChatFolderId(folders, folderByChatId, chatId, projectId) ===
      folderId,
  );
}

function readTime(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

function parsePersistedFolder(
  raw: unknown,
  seen: ReadonlySet<string>,
): ProjectFolder | null {
  if (!raw || typeof raw !== "object") {
    return null;
  }
  const entry = raw as Partial<ProjectFolder>;
  if (typeof entry.id !== "string" || !entry.id || seen.has(entry.id)) {
    return null;
  }
  if (typeof entry.projectId !== "string" || !entry.projectId) {
    return null;
  }
  const name =
    typeof entry.name === "string" ? normalizeFolderName(entry.name) : "";
  if (!name) {
    return null;
  }
  return {
    id: entry.id,
    projectId: entry.projectId,
    parentId: typeof entry.parentId === "string" ? entry.parentId : null,
    name,
    ...(readTime(entry.createdAt) ? { createdAt: entry.createdAt } : {}),
    ...(readTime(entry.modifiedAt) ? { modifiedAt: entry.modifiedAt } : {}),
  };
}

// A folder unreachable from its project root would hide itself and its chats.
function reattachUnreachable(byId: ReadonlyMap<string, ProjectFolder>): void {
  for (const folder of byId.values()) {
    const parent = folder.parentId ? byId.get(folder.parentId) : undefined;
    if (parent?.projectId !== folder.projectId) {
      folder.parentId = null;
    }
  }
  for (const folder of byId.values()) {
    const seen = new Set<string>([folder.id]);
    let current = folder.parentId;
    while (current && !seen.has(current)) {
      seen.add(current);
      current = byId.get(current)?.parentId ?? null;
    }
    if (current) {
      folder.parentId = null;
    }
  }
}

function readOpenIds(saved: unknown): string[] {
  return Array.isArray(saved)
    ? [...new Set(saved.filter((id): id is string => typeof id === "string" && id.length > 0))]
    : [];
}

function setOpen(ids: string[], id: string, open: boolean): string[] {
  if (ids.includes(id) === open) return ids;
  return open ? [...ids, id] : ids.filter((existing) => existing !== id);
}

export function mergePersistedProjectFolders(
  persisted: unknown,
  current: ProjectFoldersState,
): ProjectFoldersState {
  const saved = persisted as Partial<ProjectFoldersState> | undefined;
  const byId = new Map<string, ProjectFolder>();
  if (Array.isArray(saved?.folders)) {
    for (const raw of saved.folders as unknown[]) {
      const folder = parsePersistedFolder(raw, new Set(byId.keys()));
      if (folder) {
        byId.set(folder.id, folder);
      }
    }
  }
  reattachUnreachable(byId);
  const folderByChatId = chatFolderMap();
  if (saved?.folderByChatId && typeof saved.folderByChatId === "object") {
    for (const [chatId, folderId] of Object.entries(saved.folderByChatId)) {
      if (typeof folderId === "string" && byId.has(folderId)) {
        folderByChatId[chatId] = folderId;
      }
    }
  }
  return {
    ...current,
    folders: [...byId.values()],
    folderByChatId,
    openProjectIds: readOpenIds(saved?.openProjectIds),
    openFolderIds: readOpenIds(saved?.openFolderIds).filter((id) => byId.has(id)),
  };
}

export const useProjectFoldersStore = create<ProjectFoldersState>()(
  persist(
    (set) => ({
      folders: [],
      folderByChatId: chatFolderMap(),
      openProjectIds: [],
      openFolderIds: [],
      setProjectOpen: (projectId, open) =>
        set((state) => ({
          openProjectIds: setOpen(state.openProjectIds, projectId, open),
        })),
      setFolderOpen: (folderId, open) =>
        set((state) => {
          if (open && !state.folders.some((folder) => folder.id === folderId)) return state;
          return { openFolderIds: setOpen(state.openFolderIds, folderId, open) };
        }),
      createFolder: (projectId, parentId, name) => {
        const clean = normalizeFolderName(name);
        if (!(clean && projectId)) {
          return null;
        }
        const id = newFolderId();
        let created = false;
        set((state) => {
          if (parentId !== null) {
            const parent = state.folders.find(
              (folder) => folder.id === parentId,
            );
            if (!parent || parent.projectId !== projectId) {
              return state;
            }
          }
          created = true;
          const now = Date.now();
          return {
            folders: [
              ...state.folders,
              {
                id,
                projectId,
                parentId,
                name: clean,
                createdAt: now,
                modifiedAt: now,
              },
            ],
          };
        });
        return created ? id : null;
      },
      renameFolder: (folderId, name) => {
        const clean = normalizeFolderName(name);
        if (!clean) {
          return;
        }
        set((state) => ({
          folders: state.folders.map((folder) =>
            folder.id === folderId && folder.name !== clean
              ? { ...folder, name: clean, modifiedAt: Date.now() }
              : folder,
          ),
        }));
      },
      deleteFolder: (folderId) =>
        set((state) => {
          const target = state.folders.find((folder) => folder.id === folderId);
          if (!target) {
            return state;
          }
          const promoteTo = target.parentId;
          const folders = state.folders
            .filter((folder) => folder.id !== folderId)
            .map((folder) =>
              folder.parentId === folderId
                ? { ...folder, parentId: promoteTo }
                : folder,
            );
          const folderByChatId = chatFolderMap();
          for (const [chatId, mapped] of Object.entries(state.folderByChatId)) {
            if (mapped !== folderId) {
              folderByChatId[chatId] = mapped;
            } else if (promoteTo !== null) {
              folderByChatId[chatId] = promoteTo;
            }
          }
          return {
            folders,
            folderByChatId,
            openFolderIds: setOpen(state.openFolderIds, folderId, false),
          };
        }),
      setChatFolder: (chatId, folderId) =>
        set((state) => {
          if (
            folderId &&
            !state.folders.some((folder) => folder.id === folderId)
          ) {
            return state;
          }
          const next = chatFolderMap(state.folderByChatId);
          if (folderId) {
            next[chatId] = folderId;
          } else {
            delete next[chatId];
          }
          return { folderByChatId: next };
        }),
    }),
    {
      name: "unsloth_project_folders",
      merge: mergePersistedProjectFolders,
    },
  ),
);

syncAcrossWindows(useProjectFoldersStore);
