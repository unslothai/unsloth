// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { translate, useT } from "@/i18n";
import { Folder02Icon } from "@/lib/folder-icons";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import { toast } from "@/lib/toast";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  listChatProjects,
  setChatProjectWorkingFolder,
  setChatProjectWorkingFolderPath,
} from "../api/chat-api";
import {
  createChatProject,
  deleteChatProject,
  moveChatItemToProject,
} from "../hooks/use-chat-projects";
import { sameFolder } from "../lib/folder-path";
import { useInDetachedChat } from "../runtime-provider";
import { useActiveChatMenuStore } from "../stores/active-chat-menu-store";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import type { ProjectRecord } from "../types";
import { chatUploadsSettled } from "../utils/chat-uploads";
import { isQueryDraftId } from "../utils/composer-draft";
import { carryDraftToProject } from "../utils/draft-project-pick";
import {
  chatHasMessages,
  savedUnsentChatId,
  shownChatId,
  useChatHasMessages,
} from "./chat-summary";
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

export function MissingProjectFolder({ project }: { project: ProjectRecord }) {
  const t = useT();
  const { available, picking, change, browser } = useFolderChoice({
    onChange: async (selection) => {
      if (selection && "serverPath" in selection)
        await setChatProjectWorkingFolderPath(project.id, selection.serverPath);
      else
        await setChatProjectWorkingFolder(project.id, selection?.token ?? null);
    },
  });
  return (
    <div
      role="alert"
      data-folder-missing=""
      className="flex flex-col items-center px-6 py-10 text-center"
    >
      <HugeiconsIcon
        icon={Folder02Icon}
        strokeWidth={1.5}
        className="size-7 text-amber-600 dark:text-amber-400"
      />
      <p className="mt-4 text-sm text-foreground">
        {t("chatComposer.workspace.folderMissing")}
      </p>
      <p
        dir="ltr"
        className="mt-1 max-w-full truncate font-mono text-ui-12 text-muted-foreground"
        title={project.workingFolder ?? undefined}
      >
        {project.workingFolderDisplay ?? project.workingFolder}
      </p>
      <p className="mt-1.5 max-w-[calc(280px*var(--ui-space-scale,1))] text-balance text-ui-13 text-muted-foreground">
        {t("projectDialog.workingFolder.missingHint")}
      </p>
      <div className="mt-4 flex flex-wrap justify-center gap-2">
        {available ? (
          <Button
            type="button"
            variant="secondary"
            size="sm"
            disabled={picking}
            onClick={() => void change(true)}
          >
            {t("projectDialog.workingFolder.choose")}
          </Button>
        ) : null}
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={picking}
          onClick={() => void change(false)}
        >
          {t("projectDialog.workingFolder.useManaged")}
        </Button>
      </div>
      {browser}
    </div>
  );
}

/** Keeps an unsent chat's files when its composer moves it to a project, and tells whether it did. */
function keepDraftForProject(id: string): boolean {
  const here = new URLSearchParams(window.location.search);
  if (chatHasMessages() || here.has("thread")) return false;
  if (here.get("project") === id && !here.has("new")) return false;
  carryDraftToProject(id);
  return true;
}

/** The chat a project is picked for, so a slow pick cannot land on another chat. */
export function chatOnScreen() {
  const shownId = shownChatId();
  const unsentId = savedUnsentChatId();
  const route = () => window.location.pathname + window.location.search;
  const from = route();
  return {
    onScreen: () => (shownId ? shownChatId() === shownId : route() === from),
    unsentId: () => unsentId ?? savedUnsentChatId(),
  };
}

// Moves of one chat run in turn, and only the latest pick opens its project.
const unsentMoves = new Map<string, Promise<string | null>>();

/** Moves the chat on screen when it was saved unsent, so its documents and question go with it. */
function useMoveUnsentChat(): (
  projectId: string,
  threadId: string | null,
  onMoved?: () => void,
) => Promise<boolean> {
  const navigate = useNavigate();
  const detached = useInDetachedChat();
  return async (projectId, threadId, onMoved) => {
    const runtime = useChatRuntimeStore.getState();
    if (!threadId || detached || runtime.incognito) return false;
    const route = () => {
      const here = new URLSearchParams(window.location.search);
      const draft = here.get("new");
      return { draft, onProjectPage: here.has("project") && !draft && !here.has("thread") };
    };
    const earlier = unsentMoves.get(threadId);
    const latest = () => unsentMoves.get(threadId) === move;
    const move = (async () => {
      await chatUploadsSettled(threadId, route().onProjectPage);
      const movedTo = (await earlier) ?? null;
      if (!latest() || shownChatId() !== threadId) return movedTo;
      try {
        await moveChatItemToProject({ type: "single", id: threadId }, projectId);
        onMoved?.();
        return projectId;
      } catch (error) {
        if (latest()) {
          toast.error(translate("chatPage.project.moveChatFailed"), {
            description: error instanceof Error ? error.message : undefined,
          });
        }
        return movedTo;
      }
    })();
    unsentMoves.set(threadId, move);
    const movedTo = await move;
    if (!latest()) return true;
    unsentMoves.delete(threadId);
    if (!movedTo || shownChatId() !== threadId) return true;
    runtime.setActiveProjectId(movedTo);
    // Sending the first message can have changed the address.
    const { draft, onProjectPage } = route();
    // Elsewhere the page follows the chat's project, and the message box stays mounted.
    if (draft || onProjectPage) {
      await navigate({
        to: "/chat",
        search: { ...(draft ? { new: draft } : { thread: threadId }), project: movedTo },
        replace: true,
      });
    }
    return true;
  };
}

export function useStartInProject(): (
  id: string | null,
  chat?: ReturnType<typeof chatOnScreen>,
  onUnsentMoved?: () => void,
) => Promise<void> {
  const navigate = useNavigate();
  const moveUnsentChat = useMoveUnsentChat();
  return async (id, chat = chatOnScreen(), onUnsentMoved) => {
    if (!chat.onScreen()) return;
    if (id && (await moveUnsentChat(id, chat.unsentId(), onUnsentMoved))) return;
    // A link's prompt is filed under its nonce, so its unsent chat stays the same chat.
    const here = new URLSearchParams(window.location.search);
    const keepsNonce = isQueryDraftId(here.get("new")) && !chatHasMessages();
    if (id && (keepsNonce || keepDraftForProject(id))) onUnsentMoved?.();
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
  const moveUnsentChat = useMoveUnsentChat();
  const { picking, change, browser } = useFolderChoice({
    onChange: async (selection) => {
      if (!selection) return;
      const chat = chatOnScreen();
      const menu = chat.unsentId() ? null : useActiveChatMenuStore.getState().menu;
      const { id } = await projectForFolder(selection);
      if (!chat.onScreen()) return;
      if (menu) {
        menu.moveToProject(id);
      } else if (!(await moveUnsentChat(id, chat.unsentId()))) {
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
