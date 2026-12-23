// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { Folder02Icon } from "@/lib/folder-icons";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  listChatProjects,
  setChatProjectWorkingFolderPath,
} from "../api/chat-api";
import {
  createChatProject,
  deleteChatProject,
} from "../hooks/use-chat-projects";
import { sameFolder } from "../lib/folder-path";
import { useActiveChatMenuStore } from "../stores/active-chat-menu-store";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import type { ProjectRecord } from "../types";
import { isQueryDraftId } from "../utils/composer-draft";
import { carryDraftToProject } from "../utils/draft-project-pick";
import { chatHasMessages, useChatHasMessages } from "./chat-summary";
import {
  type WorkingFolderSelection,
  useCanChooseFolder,
  useFolderChoice,
} from "./working-folder-picker";

export async function projectForFolder(
  selection: WorkingFolderSelection,
): Promise<ProjectRecord> {
  if ("token" in selection) {
    return createChatProject(
      selection.displayName,
      selection.token,
      undefined,
      { reuseExisting: true },
    );
  }
  const existing = (await listChatProjects()).find(
    (project) =>
      project.workingFolder &&
      sameFolder(project.workingFolder, selection.serverPath),
  );
  if (existing) {
    return (existing.workingFolderStatus ?? "ok") === "ok"
      ? existing
      : setChatProjectWorkingFolderPath(existing.id, selection.serverPath);
  }
  const project = await createChatProject(selection.displayName);
  try {
    return await setChatProjectWorkingFolderPath(
      project.id,
      selection.serverPath,
    );
  } catch (error) {
    await deleteChatProject(project.id, { deleteFiles: true }).catch(
      () => undefined,
    );
    throw error;
  }
}

/** Keeps an unsent chat's files when its composer moves it to a project. */
export function keepDraftForProject(id: string): void {
  const here = new URLSearchParams(window.location.search);
  if (chatHasMessages() || here.has("thread")) return;
  if (here.get("project") === id && !here.has("new")) return;
  carryDraftToProject(id);
}

export function useStartInProject(): (id: string | null) => Promise<void> {
  const navigate = useNavigate();
  return (id) => {
    // A link's prompt is filed under its nonce, so its unsent chat stays the same chat.
    const here = new URLSearchParams(window.location.search);
    const keepsNonce = isQueryDraftId(here.get("new")) && !chatHasMessages();
    if (id && !keepsNonce) keepDraftForProject(id);
    const runtime = useChatRuntimeStore.getState();
    runtime.setActiveThreadId(null);
    runtime.setActiveProjectId(id);
    return navigate({
      to: "/chat",
      search: ({ new: draft }: { new?: string }) => ({
        ...(keepsNonce ? { new: draft } : {}),
        ...(id ? { project: id } : {}),
      }),
    });
  };
}

export function useCanAddFolder(): boolean {
  const canChoose = useCanChooseFolder();
  const incognito = useChatRuntimeStore((state) => state.incognito);
  const started = useChatHasMessages();
  const listed = useActiveChatMenuStore((state) => state.menu !== null);
  return canChoose && !incognito && (listed || !started);
}

export function ChooseFolder({
  title,
  onChosen,
}: { title?: string; onChosen: () => void }) {
  const t = useT();
  const canAdd = useCanAddFolder();
  const navigate = useNavigate();
  const { picking, change, browser } = useFolderChoice({
    onChange: async (selection) => {
      if (!selection) return;
      const threadId = useChatRuntimeStore.getState().activeThreadId;
      const { menu } = useActiveChatMenuStore.getState();
      const { id } = await projectForFolder(selection);
      if (useChatRuntimeStore.getState().activeThreadId !== threadId) return;
      if (menu) {
        menu.moveToProject(id);
      } else {
        // Without `new` this opens the project's page.
        const nonce = createNavigationNonce();
        carryDraftToProject(id, nonce);
        await navigate({
          to: "/chat",
          search: ({ new: draft }: { new?: string }) => ({
            new: draft ?? nonce,
            project: id,
          }),
          replace: true,
        });
      }
      onChosen();
    },
  });
  return (
    <div
      data-choose-folder=""
      className="flex size-full flex-col items-center justify-center p-6 text-center"
    >
      <HugeiconsIcon
        icon={Folder02Icon}
        strokeWidth={1.5}
        className="size-7 text-muted-foreground"
      />
      {title ? <p className="mt-4 text-sm text-foreground">{title}</p> : null}
      {canAdd ? (
        <>
          <p className="mt-1.5 max-w-[calc(260px*var(--ui-space-scale,1))] text-balance text-ui-13 text-muted-foreground">
            {t("browser.surfaces.filesChooseHint")}
          </p>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            className="mt-4"
            disabled={picking}
            onClick={() => void change(true)}
          >
            {t("projectDialog.workingFolder.choose")}
          </Button>
        </>
      ) : null}
      {browser}
    </div>
  );
}
