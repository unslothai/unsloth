// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect, useState } from "react";
import { create } from "zustand";
import { getGitState, gitUndoCommit } from "../api/project-git-api";
import { gitErrorText } from "../lib/git-actions";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { rereadProject } from "./chat-files-menu";

/** Unsent commit messages by project: a closed panel must not lose one. */
export const useCommitDrafts = create<Record<string, string>>(() => ({}));

type GitRead = Awaited<ReturnType<typeof getGitState>>;
const NOTHING: GitRead = { state: null, refused: null };

export function useGitState(
  projectId: string | null,
  refresh: string,
): GitRead {
  const [read, setRead] = useState<GitRead & { of: string }>();
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh only asks again
  useEffect(() => {
    if (!projectId) return;
    const controller = new AbortController();
    getGitState(projectId, controller.signal).then(
      (found) => setRead({ of: projectId, ...found }),
      () => undefined,
    );
    return () => controller.abort();
  }, [projectId, refresh]);
  return read && read.of === projectId ? read : NOTHING;
}

/** The chat is answering, so its tools may still be changing the folder. */
export function useReplyRunning(): boolean {
  return useChatRuntimeStore(({ activeThreadId, runningByThreadId }) =>
    Boolean(activeThreadId && runningByThreadId[activeThreadId]),
  );
}

/** Runs one Git action at a time, says why it was refused, and reads the folder again. */
export function useGitAction(): {
  busy: boolean;
  act: (run: () => Promise<unknown>) => Promise<void>;
} {
  const t = useT();
  const [busy, setBusy] = useState(false);
  const act = async (run: () => Promise<unknown>) => {
    if (busy) return;
    setBusy(true);
    try {
      await run();
    } catch (error) {
      const { title, description } = gitErrorText(error, t);
      toast.error(title, { description });
    } finally {
      setBusy(false);
      rereadProject();
    }
  };
  return { busy, act };
}

/** One toast: its Undo goes once the commit is pushed or undone. */
export const COMMITTED = "git-committed";

/** Takes the last commit back and hands its message to the commit box. */
export async function undoLastCommit(
  projectId: string,
  sha: string,
): Promise<void> {
  const { message } = await gitUndoCommit(projectId, sha);
  toast.dismiss(COMMITTED);
  if (!useCommitDrafts.getState()[projectId]?.trim())
    useCommitDrafts.setState({ [projectId]: message });
}

export type GitQuestion = {
  title: string;
  body: string;
  action: string;
  destructive?: boolean;
  run: () => void;
};

export function GitConfirm({
  question,
  onClose,
}: { question: GitQuestion | null; onClose: () => void }) {
  const t = useT();
  const [shown, setShown] = useState(question);
  // The words stay while the dialog fades out.
  if (question && question !== shown) setShown(question);
  return (
    <AlertDialog
      open={question !== null}
      onOpenChange={(open) => !open && onClose()}
    >
      <AlertDialogContent onOverlayClick={onClose}>
        <AlertDialogHeader>
          <AlertDialogTitle className="break-words">
            {shown?.title}
          </AlertDialogTitle>
          <AlertDialogDescription>{shown?.body}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
          <AlertDialogAction
            variant={shown?.destructive ? "destructive" : "dark"}
            onClick={shown?.run}
          >
            {shown?.action}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
