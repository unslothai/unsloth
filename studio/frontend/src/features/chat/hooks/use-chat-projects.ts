// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { folderSession, sandboxSessionIdFor } from "@/components/assistant-ui/sandbox-files";
import { useEffect, useState, useSyncExternalStore } from "react";
import {
  CHAT_HISTORY_UPDATED_EVENT,
  CHAT_PROJECTS_UPDATED_EVENT,
} from "../api/chat-api";
import type { ProjectRecord } from "../types";
import {
  type CreateChatProjectOptions,
  createStoredChatProject,
  deleteStoredChatProject,
  isExpectedBackgroundChatStorageError,
  listStoredChatProjects,
  listStoredChatThreads,
  moveStoredChatItemToProject,
  updateStoredChatProject,
} from "../utils/chat-history-storage";
import { useBookmarkedTurnsStore } from "../stores/bookmarked-turns-store";
import { reportMovedFiles } from "../utils/moved-files-toast";
import { offerToDeleteKeptSandboxes } from "../utils/offer-kept-sandbox-files";
import type { SidebarItem } from "./use-chat-sidebar-items";
import { readFullListProjectActivity } from "./use-sidebar-row-pages";

let cachedProjects: ProjectRecord[] = [];
let projectsLoaded = false;
let projectsRequest: Promise<ProjectRecord[]> | null = null;
let projectsRefreshPending = false;
let lastProjectsUpdateEvent: Event | null = null;
const projectSubscribers = new Set<() => void>();
const ACTIVITY_REFRESH_DEBOUNCE_MS = 2000;
// Mounts refetch only past this age: a gallery mounts a project menu per tile.
const MOUNT_REVALIDATE_AFTER_MS = 5000;
let projectsLoadedAt = 0;
let activityRefreshTimer: ReturnType<typeof setTimeout> | null = null;

function onChatActivity(): void {
  if (activityRefreshTimer !== null) clearTimeout(activityRefreshTimer);
  activityRefreshTimer = setTimeout(() => {
    activityRefreshTimer = null;
    void loadProjects(true, true).catch(() => undefined);
  }, ACTIVITY_REFRESH_DEBOUNCE_MS);
}

function subscribeToProjects(onStoreChange: () => void): () => void {
  projectSubscribers.add(onStoreChange);
  return () => projectSubscribers.delete(onStoreChange);
}

function getProjectsSnapshot(): ProjectRecord[] {
  return cachedProjects;
}

export function projectFolder(projectId: string): { folder?: number; sessionId: string } {
  const folder = cachedProjects.find(({ id }) => id === projectId)?.folder;
  return { folder, sessionId: folderSession({ sessionId: sandboxSessionIdFor(undefined, projectId) ?? "", folder }) };
}

export function unmarkedFolder(sessionId: string): number | undefined {
  return cachedProjects.find(({ id }) => sandboxSessionIdFor(undefined, id) === sessionId)?.unmarkedFolder;
}

function publishProjects(projects: ProjectRecord[]): void {
  projectsLoadedAt = Date.now();
  if (projectsLoaded && JSON.stringify(projects) === JSON.stringify(cachedProjects)) return;
  cachedProjects = projects;
  projectsLoaded = true;
  for (const onStoreChange of projectSubscribers) onStoreChange();
}

async function withChatActivity(projects: ProjectRecord[]): Promise<ProjectRecord[]> {
  if (projects.every((project) => "lastActivityAt" in project)) return projects;
  const activity = await readFullListProjectActivity().catch(() => null);
  if (!activity) return projects;
  return projects.map((project) =>
    "lastActivityAt" in project
      ? project
      : { ...project, lastActivityAt: activity.get(project.id) ?? null },
  );
}

function loadProjects(
  force = false,
  followUpIfPending = false,
): Promise<ProjectRecord[]> {
  if (projectsRequest) {
    if (followUpIfPending) projectsRefreshPending = true;
    return projectsRequest;
  }
  if (!force && projectsLoaded) {
    return Promise.resolve(cachedProjects);
  }

  async function run(): Promise<ProjectRecord[]> {
    let nextProjects: ProjectRecord[] | null = null;
    do {
      projectsRefreshPending = false;
      try {
        const next = await listStoredChatProjects({ includeArchived: false });
        nextProjects = Array.isArray(next) ? await withChatActivity(next) : [];
      } catch (error) {
        if (!isExpectedBackgroundChatStorageError(error)) throw error;
        if (!projectsLoaded && !projectsRefreshPending) throw error;
        nextProjects = null;
      }
    } while (projectsRefreshPending);
    if (nextProjects !== null) publishProjects(nextProjects);
    return cachedProjects;
  }

  const request = run().finally(() => {
    projectsRequest = null;
  });
  projectsRequest = request;
  return request;
}

export function refreshChatProjects(): void {
  void loadProjects(true, true).catch(() => undefined);
}

function retryProjects(): void {
  window.dispatchEvent(new Event(CHAT_PROJECTS_UPDATED_EVENT));
}

export function useChatProjects(): {
  projects: ProjectRecord[];
  isLoading: boolean;
  hasLoaded: boolean;
  loadFailed: boolean;
  retryProjects: () => void;
} {
  const projects = useSyncExternalStore(
    subscribeToProjects,
    getProjectsSnapshot,
    getProjectsSnapshot,
  );
  const [isLoading, setIsLoading] = useState(!projectsLoaded);
  const [hasLoaded, setHasLoaded] = useState(projectsLoaded);
  const [loadFailed, setLoadFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;

    async function refresh(force = false, followUpIfPending = false) {
      if (!force && projectsLoaded) return;
      if (!cancelled && !projectsLoaded) setIsLoading(true);
      try {
        await loadProjects(force, followUpIfPending);
        if (!cancelled) setLoadFailed(false);
      } catch (error) {
        if (!cancelled) setLoadFailed(true);
        if (!isExpectedBackgroundChatStorageError(error)) console.warn("Could not load projects", error);
      } finally {
        if (!cancelled) {
          setHasLoaded(true);
          setIsLoading(false);
        }
      }
    }

    const onProjectsUpdated = (event: Event) => {
      const followUpIfPending = event !== lastProjectsUpdateEvent;
      lastProjectsUpdateEvent = event;
      void refresh(true, followUpIfPending);
    };
    const onActivity = () => onChatActivity();
    void refresh(
      projectsLoaded && Date.now() - projectsLoadedAt > MOUNT_REVALIDATE_AFTER_MS,
    );
    window.addEventListener(CHAT_PROJECTS_UPDATED_EVENT, onProjectsUpdated);
    window.addEventListener(CHAT_HISTORY_UPDATED_EVENT, onActivity);
    return () => {
      cancelled = true;
      window.removeEventListener(CHAT_PROJECTS_UPDATED_EVENT, onProjectsUpdated);
      window.removeEventListener(CHAT_HISTORY_UPDATED_EVENT, onActivity);
    };
  }, []);

  return { projects, isLoading, hasLoaded, loadFailed: loadFailed && !projectsLoaded, retryProjects };
}

/** Newest chat or own last edit: `updatedAt` alone moves only on a rename or instructions change. */
export function projectActivityAt(project: ProjectRecord): number {
  return Math.max(project.lastActivityAt ?? 0, project.updatedAt);
}

/** Most recently used first, the order the sidebar shows. */
export function sortProjectsByActivity(projects: readonly ProjectRecord[]): ProjectRecord[] {
  return [...projects].sort((a, b) => projectActivityAt(b) - projectActivityAt(a));
}

export async function createChatProject(
  name: string,
  nativePathLease?: string,
  id?: string,
  options?: CreateChatProjectOptions,
): Promise<ProjectRecord> {
  return createStoredChatProject(name, nativePathLease, id, options);
}

export async function deleteChatProject(
  projectId: string,
  args: { deleteFiles?: boolean } = {},
): Promise<void> {
  // A failed lookup only leaves stale bookmarks; it must not block the delete.
  const members = await listStoredChatThreads({ projectId }).catch(() => []);
  const kept = await deleteStoredChatProject(projectId, args);
  useBookmarkedTurnsStore.getState().forgetThreads(members.map((thread) => thread.id));
  // Member chats went with the project, so offer to delete their kept sandboxes.
  offerToDeleteKeptSandboxes(kept);
}

export async function moveChatItemToProject(
  item: Pick<SidebarItem, "type" | "id">,
  projectId: string | null,
): Promise<void> {
  reportMovedFiles(await moveStoredChatItemToProject(item, projectId));
}
