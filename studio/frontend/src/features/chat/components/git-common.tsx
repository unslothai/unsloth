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
import { Button } from "@/components/ui/button";
import { useBrowserStore } from "@/features/browser";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useEffect, useRef, useState } from "react";
import { create } from "zustand";
import { getGitState, gitUndoCommit } from "../api/project-git-api";
import { type Unticked, gitErrorText } from "../lib/git-actions";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { rereadProject } from "../stores/files-project-store";

export const useCommitDrafts = create<Record<string, string>>(() => ({}));

export const useUnticked = create<Record<string, Unticked>>(() => ({}));

export type ChangesScope = "uncommitted" | "branch" | "history";

export const useAskedChanges = create<{
  scope: ChangesScope | null;
}>(() => ({ scope: null }));

export function openChanges(scope: ChangesScope): void {
  useAskedChanges.setState({ scope });
  useBrowserStore.getState().openSurface({ surface: "edits" });
}

const REPLY_POLL_MS = 5000;

type GitRead = Awaited<ReturnType<typeof getGitState>> & { refresh?: string };
const NOTHING: GitRead = { state: null, refused: null };

export function useGitState(
  projectId: string | null,
  refresh: string,
): GitRead {
  const [read, setRead] = useState<GitRead & { of: string }>();
  const [polls, setPolls] = useState(0);
  const asking = useRef<AbortController | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: refresh and polls only ask again
  useEffect(() => {
    if (!projectId) return;
    const controller = new AbortController();
    asking.current = controller;
    getGitState(projectId, controller.signal)
      .then(
        (found) => setRead({ of: projectId, refresh, ...found }),
        () => undefined,
      )
      .finally(() => {
        if (asking.current === controller) asking.current = null;
      });
    return () => controller.abort();
  }, [projectId, refresh, polls]);
  const found = read && read.of === projectId ? read : NOTHING;
  const elsewhere = useReplyElsewhere(found.state?.replying);
  const waiting = elsewhere || Boolean(found.state?.inUse);
  const waited = useRef(false);
  useEffect(() => {
    if (waited.current && !waiting) rereadProject();
    waited.current = waiting;
    if (!waiting) return;
    // Asking again drops the read under way, so a slow repository would never answer.
    const timer = setInterval(() => {
      if (!asking.current) setPolls((count) => count + 1);
    }, REPLY_POLL_MS);
    return () => clearInterval(timer);
  }, [waiting]);
  return found;
}

export function LoadFailed() {
  const t = useT();
  return (
    <div data-load-failed="" className="flex flex-col items-center gap-2">
      {t("auth.loadFailed")}
      <Button
        type="button"
        variant="secondary"
        size="xs"
        onClick={rereadProject}
      >
        {t("browser.reload")}
      </Button>
    </div>
  );
}

export function useReplyElsewhere(replying: string[] | undefined): boolean {
  const active = useChatRuntimeStore((state) => state.activeThreadId);
  return Boolean(replying?.some((id) => id !== active));
}

export function useReplyRunning(): boolean {
  return useChatRuntimeStore(({ activeThreadId, runningByThreadId }) =>
    Boolean(activeThreadId && runningByThreadId[activeThreadId]),
  );
}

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

export const COMMITTED = "git-committed";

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
