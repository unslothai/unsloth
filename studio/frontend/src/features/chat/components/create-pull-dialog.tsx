// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { type TranslationKey, useT } from "@/i18n";
import { openExternalLink } from "@/lib/open-link";
import { toast } from "@/lib/toast";
import { readWindowDraft, setWindowDraft, useWindowDraft } from "@/stores/window-drafts";
import { useAuiState } from "@assistant-ui/react";
import { type ReactNode, useEffect, useState } from "react";
import { type ProjectChanges, getProjectChanges } from "../api/chat-api";
import {
  type GitState,
  createPullRequest,
  getGitState,
  getPullTarget,
  gitCommit,
  gitPush,
  gitSwitch,
} from "../api/project-git-api";
import { useChatProjects } from "../hooks/use-chat-projects";
import { branchNameFor, commitChoice, githubRepository, newPullUrl, untickedPlace } from "../lib/git-actions";
import { type PullKind, lastGit, usePullStore } from "../stores/pull-request-store";
import { useFilesProjectTurns } from "./chat-files-menu";
import { LoadFailed, useGitAction, useGitState, useUnticked } from "./git-common";
import { IdentityForm } from "./git-dock";

export const PULL_KIND_LABEL: Record<PullKind, TranslationKey> = {
  create: "chatExtras.git.createPr",
  draft: "chatExtras.git.createDraftPr",
  manual: "chatExtras.git.manualPr",
};

type Written = {
  title: string | null;
  branch: string | null;
  body: string;
  sent?: string;
};
const UNWRITTEN: Written = { title: null, branch: null, body: "" };
const stamp = ({ head, changed }: GitState) => `${head} ${changed}`;

type Choice = { count: number; paths: string[] | null };
type Draft = { title: string; body: string; branch: string; choiceIn: (state: GitState) => Choice | null };

async function latest(projectId: string): Promise<GitState> {
  const { state, refused } = await getGitState(projectId);
  if (!state) throw refused ?? new Error();
  lastGit.set(projectId, state);
  return state;
}

async function send(
  projectId: string,
  kind: PullKind,
  draft: Draft,
  onBranch: (name: string) => void,
): Promise<{ url: string; branch: string; sent?: string }> {
  let state = await latest(projectId);
  const { defaultBranch, repository } = await getPullTarget(projectId);
  const choice = draft.choiceIn(state);
  if (state.mainBranch || state.branch === defaultBranch) {
    if (choice?.count === 0) throw Object.assign(new Error(), { code: "changed" });
    await gitSwitch(projectId, { name: draft.branch, create: true });
    lastGit.set(projectId, { ...state, branch: draft.branch, mainBranch: false });
    onBranch(draft.branch);
  }
  if (choice?.count) await gitCommit(projectId, { message: draft.title, paths: choice.paths, head: state.head });
  state = await latest(projectId);
  const { branch, head } = state;
  if (!branch || !head) throw new Error();
  if (!state.published || state.ahead)
    await gitPush(projectId, { branch, head, url: state.remoteUrl ?? "" });
  const sent = stamp(state);
  if (kind === "manual") return { url: newPullUrl(state) ?? "", branch, sent };
  const { title, body } = draft;
  try {
    const { url } = await createPullRequest(projectId, { title, body, draft: kind === "draft", branch, head });
    return { url, branch };
  } catch (error) {
    if ((error as { code?: string }).code !== "gh") throw error;
    const fork = repository && repository.toLowerCase() !== githubRepository(state)?.toLowerCase();
    return { url: newPullUrl(state, fork ? undefined : { title, body }) ?? "", branch, sent };
  }
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    // biome-ignore lint/a11y/noLabelWithoutControl: the field is the child
    <label className="flex flex-col gap-1.5 text-sm font-medium">
      {label}
      {children}
    </label>
  );
}

function PullForm({ projectId, kind, onClose }: { projectId: string; kind: PullKind; onClose: () => void }) {
  const t = useT();
  const turns = String(useFilesProjectTurns());
  const { state } = useGitState(projectId, turns);
  const folder = useChatProjects().projects.find(({ id }) => id === projectId)?.workingFolder;
  const unticked = useUnticked((all) => all[untickedPlace(projectId, folder)])?.paths ?? [];
  const picks = unticked.length > 0;
  const [read, setRead] = useState<{ of: string; list: ProjectChanges | null }>();
  useEffect(() => {
    if (!picks) return;
    const controller = new AbortController();
    getProjectChanges(projectId, controller.signal, "uncommitted").then(
      (list) => setRead({ of: turns, list: list.repo ? list : null }),
      () => controller.signal.aborted || setRead({ of: turns, list: null }),
    );
    return () => controller.abort();
  }, [projectId, turns, picks]);
  const list = read?.of === turns ? read.list : undefined;
  const chat = useAuiState(({ threadListItem }) => threadListItem.title);
  const { busy, act } = useGitAction();
  const at = state ?? lastGit.get(projectId);
  // Set once something is typed: the text stays in the window when the branch changes outside.
  const [on, setOn] = useState<string | null>(null);
  const draftKey = (branch?: string | null) => `pull:${JSON.stringify([projectId, folder, branch])}`;
  const key = draftKey(on ?? at?.branch);
  const kept = useWindowDraft<Written>(key);
  const written = kept && (!kept.sent || (at && kept.sent === stamp(at))) ? kept : UNWRITTEN;
  const write = (change: Partial<Written>) => {
    setOn(on ?? at?.branch ?? null);
    setWindowDraft(key, { ...written, ...change, sent: undefined });
  };
  const { title: typedTitle, branch: typedBranch, body } = written;
  const [commit, setCommit] = useState(true);
  const [target, setTarget] = useState<Awaited<ReturnType<typeof getPullTarget>> | null>(null);
  useEffect(() => {
    let live = true;
    getPullTarget(projectId).then((found) => live && setTarget(found), () => {});
    return () => {
      live = false;
    };
  }, [projectId]);
  const newBranch = state !== null && (state.mainBranch || state.branch === target?.defaultBranch);
  const remote = (state && githubRepository(state)) ?? "GitHub";
  const into = target?.repository ?? remote;
  const toParent = into.toLowerCase() !== remote.toLowerCase();
  const uncommitted = state ? state.changed - state.leftOut : 0;
  const choiceIn = (at: GitState): Choice | null => {
    if (!picks) return { count: at.changed - at.leftOut, paths: null };
    const ticks = Object.fromEntries(unticked.map((path) => [path, false]));
    return list ? commitChoice(at, list.changes, ticks, list.truncated) : null;
  };
  const choice = state && choiceIn(state);
  const count = choice?.count ?? 0;
  const title = typedTitle ?? (count > 0 || !choice || !state?.last ? (chat ?? "") : state.last.subject);
  const branch = typedBranch ?? branchNameFor(title);
  const committing = commit && count > 0;
  const onBase = newBranch && state.branch === (target?.defaultBranch || state.branch);
  const asksTitle = kind !== "manual" || committing;
  const ready =
    state !== null &&
    choice !== null &&
    (committing || !onBase || uncommitted === 0 || state.ahead > 0 || toParent) &&
    !busy &&
    (!asksTitle || title.trim() !== "") &&
    (!newBranch || branch.trim() !== "") &&
    (!committing || state.identity);
  const submit = () =>
    act(async () => {
      let last = key;
      const keepOn = (name: string | null, sent?: string) => {
        const current = readWindowDraft<Written>(last);
        if (!current) return;
        const next = draftKey(name);
        setWindowDraft(next, { ...current, sent });
        setOn(name);
        if (next !== last) setWindowDraft(last, null);
        last = next;
      };
      write({});
      if (state && key !== draftKey(state.branch)) keepOn(state.branch);
      const draft: Draft = {
        title: title.trim(),
        body,
        branch: branch.trim(),
        choiceIn: (at) => (committing ? choiceIn(at) : null),
      };
      const { url, branch: pushed, sent } = await send(projectId, kind, draft, keepOn);
      if (sent) keepOn(pushed, sent);
      else setWindowDraft(last, null);
      onClose();
      if (sent) openExternalLink(url);
      toast.success(t(sent ? "chatExtras.git.pullPushed" : "chatExtras.git.pullCreated"), {
        action: { label: t("chatExtras.git.openOnGitHub"), onClick: () => openExternalLink(url) },
      });
    });
  return (
    <div data-create-pull={kind} className="flex min-w-0 flex-col gap-4">
      <DialogHeader>
        <DialogTitle className="text-ui-21">{t(PULL_KIND_LABEL[kind])}</DialogTitle>
        <DialogDescription>
          {kind === "manual"
            ? t("chatExtras.git.pullHintManual", { remote })
            : toParent
              ? t("chatExtras.git.pullHintInto", { remote, into })
              : t("chatExtras.git.pullHint", { remote })}
        </DialogDescription>
      </DialogHeader>
      {asksTitle ? (
        <Field label={t("chatExtras.git.pullTitle")}>
          <Input autoFocus={true} dir="auto" maxLength={256} value={title} onChange={(event) => write({ title: event.target.value })} />
        </Field>
      ) : null}
      {kind === "manual" ? null : (
        <Field label={t("chatExtras.git.pullBody")}>
          <Textarea dir="auto" maxLength={65536} value={body} onChange={(event) => write({ body: event.target.value })} className="scroll-rounded max-h-60 min-h-24" />
        </Field>
      )}
      {newBranch ? (
        <Field label={t("chatExtras.git.pullBranch")}>
          <Input dir="ltr" maxLength={200} value={branch} onChange={(event) => write({ branch: event.target.value.replace(/\s+/g, "-") })} />
        </Field>
      ) : null}
      {list === null ? <LoadFailed /> : null}
      {choice && uncommitted > 0 ? (
        // biome-ignore lint/a11y/noLabelWithoutControl: the checkbox is the child
        <label className="flex cursor-pointer items-center gap-2.5 text-sm">
          <Checkbox checked={committing} disabled={count === 0} onCheckedChange={(checked) => setCommit(checked === true)} />
          {t("chatExtras.git.pullCommit", { count })}
        </label>
      ) : null}
      {committing && state && !state.identity ? <IdentityForm projectId={projectId} /> : null}
      <DialogFooter className="gap-2 sm:justify-end">
        <Button
          type="button"
          variant="ghost"
          onClick={() => {
            setWindowDraft(key, null);
            onClose();
          }}
        >
          {t("common.cancel")}
        </Button>
        <Button type="button" variant="dark" disabled={!ready} onClick={() => void submit()}>
          {busy ? <Spinner className="size-3.5" /> : null}
          {t(PULL_KIND_LABEL[kind])}
        </Button>
      </DialogFooter>
    </div>
  );
}

export function CreatePullDialog() {
  const projectId = usePullStore((state) => state.writing);
  const kind = usePullStore((state) => state.kind);
  const [shown, setShown] = useState(projectId);
  if (projectId && projectId !== shown) setShown(projectId);
  const close = () => usePullStore.setState({ writing: null });
  return (
    <Dialog open={projectId !== null} onOpenChange={(open) => !open && close()}>
      <DialogContent className="corner-squircle dialog-soft-surface sm:max-w-md">
        {shown ? <PullForm projectId={shown} kind={kind} onClose={close} /> : null}
      </DialogContent>
    </Dialog>
  );
}
