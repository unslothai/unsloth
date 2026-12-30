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
import { visibleInterval } from "@/lib/visible-interval";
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

type Question = {
  projectId: string;
  askers: number;
  controller: AbortController;
  answer: ReturnType<typeof getGitState>;
};
let question: Question | null = null;

/** Views that ask in the same moment share one request; it stops once none of them waits. */
function askGitState(projectId: string) {
  if (question?.projectId !== projectId) {
    const controller = new AbortController();
    const answer = getGitState(projectId, controller.signal);
    question = { projectId, askers: 0, controller, answer };
    queueMicrotask(() => {
      question = null;
    });
  }
  const own = question;
  own.askers += 1;
  const leave = () => {
    own.askers -= 1;
    if (own.askers) return;
    own.controller.abort();
    if (question === own) question = null;
  };
  return { answer: own.answer, leave };
}

const polls = new Set<() => void>();
let stopPolls = () => {};

function pollTogether(ask: () => void): () => void {
  polls.add(ask);
  if (polls.size === 1)
    stopPolls = visibleInterval(() => {
      for (const poll of [...polls]) poll();
    }, REPLY_POLL_MS);
  return () => {
    polls.delete(ask);
    if (!polls.size) stopPolls();
  };
}

export function useGitState(
  projectId: string | null,
  refresh: string,
): GitRead {
  const [read, setRead] = useState<GitRead & { of: string }>();
  const askAgain = useRef(() => {});
  useEffect(() => {
    if (!projectId) return;
    let leave: (() => void) | null = null;
    // Asking again drops the read under way, so a slow repository would never answer.
    const ask = () => {
      if (leave) return;
      const asked = askGitState(projectId);
      leave = asked.leave;
      asked.answer
        .then(
          (found) => {
            if (leave !== asked.leave) return;
            const next = { of: projectId, refresh, ...found };
            setRead((last) =>
              JSON.stringify(last) === JSON.stringify(next) ? last : next,
            );
          },
          () => undefined,
        )
        .finally(() => {
          if (leave === asked.leave) leave = null;
        });
    };
    askAgain.current = ask;
    ask();
    return () => {
      const stop = leave;
      leave = null;
      stop?.();
    };
  }, [projectId, refresh]);
  const found = read && read.of === projectId ? read : NOTHING;
  const elsewhere = useReplyElsewhere(found.state?.replying);
  const waiting = elsewhere || Boolean(found.state?.inUse);
  const waited = useRef(false);
  useEffect(() => {
    if (waited.current && !waiting) rereadProject();
    waited.current = waiting;
    if (!waiting) return;
    return pollTogether(() => askAgain.current());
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
