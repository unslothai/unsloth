// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import { useT } from "@/i18n";
import { openExternalLink } from "@/lib/open-link";
import { toast } from "@/lib/toast";
import { Copy01Icon, GithubIcon, Tick02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  type GithubAccount,
  gitAccount,
  gitCancelSignIn,
  gitSignIn,
} from "../api/project-git-api";
import { signInDone, signInErrorText, signInStep } from "../lib/git-actions";
import { useSignInRefused } from "../lib/sign-in-refused";
import { RowAction } from "./edits";
import { useGitAction } from "./git-common";

const DEVICE_PAGE = "https://github.com/login/device";
const TOOL_PAGE = "https://cli.github.com";
const POLL_MS = 2000;

export function GitSignIn({
  projectId,
  needed,
}: { projectId: string; needed: boolean }) {
  const t = useT();
  const { busy, act } = useGitAction();
  const { copied, copy } = useCopyFeedback();
  const refused = useSignInRefused((of) => Boolean(of[projectId]));
  const [account, setAccount] = useState<GithubAccount | null>(null);
  const started = useRef(false);
  const waiting = Boolean(account?.code);
  const signedIn = Boolean(account?.signedIn);

  const show = useCallback(
    (found: GithubAccount) => {
      setAccount(found);
      if (found.code) started.current = true;
      if (!started.current || !signInDone(found)) return;
      started.current = false;
      useSignInRefused.setState({ [projectId]: undefined });
      toast.success(t("chatExtras.git.signedIn"));
    },
    [projectId, t],
  );
  const read = useCallback(
    (signal: AbortSignal) =>
      gitAccount(projectId, signal).then(
        (found) => signal.aborted || show(found),
        () => undefined,
      ),
    [projectId, show],
  );

  useEffect(() => {
    if (!needed) return;
    const controller = new AbortController();
    void read(controller.signal);
    return () => controller.abort();
  }, [needed, read]);
  useEffect(() => {
    if (signedIn || !(needed || waiting)) return;
    const controller = new AbortController();
    const again = () => void read(controller.signal);
    const timer = waiting ? setInterval(again, POLL_MS) : undefined;
    window.addEventListener("focus", again);
    return () => {
      controller.abort();
      clearInterval(timer);
      window.removeEventListener("focus", again);
    };
  }, [needed, waiting, signedIn, read]);

  const step = signInStep(account, refused);
  if (!step || !account || !(needed || waiting)) return null;
  const { code, error, install } = account;
  // Safari blocks a tab opened after an await.
  const openWithCode = () => {
    if (code) void copy(code);
    openExternalLink(DEVICE_PAGE);
  };
  return (
    <section
      data-git-sign-in={step}
      aria-label={t("chatExtras.git.signIn")}
      className="flex flex-wrap items-center gap-2 rounded-2xl bg-muted/60 p-2.5"
    >
      <div className="flex grow basis-[calc(180px*var(--ui-space-scale,1))] items-start gap-2 px-0.5">
        <HugeiconsIcon
          icon={GithubIcon}
          strokeWidth={1.75}
          className="mt-px size-4 shrink-0"
        />
        <div
          aria-live="polite"
          className="min-w-0 flex-1 text-xs text-pretty text-muted-foreground"
        >
          <p>{t(`chatExtras.git.signInHints.${step}`)}</p>
          {error && !code ? (
            <p title={error} className="mt-1 line-clamp-3 break-words">
              {signInErrorText(error, t)}
            </p>
          ) : null}
        </div>
      </div>
      {step === "code" ? (
        <code className="basis-full select-all rounded-xl bg-background py-2 text-center font-mono text-base font-medium tracking-[0.2em]">
          {code}
        </code>
      ) : null}
      {step === "install" && install ? (
        <div className="flex min-w-0 basis-full items-center gap-1 rounded-xl bg-background ps-3 pe-1">
          <code className="min-w-0 flex-1 truncate font-mono text-xs">
            {install}
          </code>
          <RowAction
            icon={copied ? Tick02Icon : Copy01Icon}
            label={t(
              copied ? "sandboxSetup.copied" : "sandboxSetup.copyCommand",
            )}
            onClick={() => void copy(install)}
          />
        </div>
      ) : null}
      <div className="ms-auto flex flex-wrap items-center justify-end gap-1.5">
        {step === "code" ? (
          <>
            <Button
              type="button"
              variant="ghost"
              size="xs"
              disabled={busy}
              onClick={() =>
                void act(async () => {
                  started.current = false;
                  show(await gitCancelSignIn(projectId));
                })
              }
            >
              {t("common.cancel")}
            </Button>
            <Button
              type="button"
              variant="dark"
              size="xs"
              onClick={openWithCode}
            >
              {t("chatExtras.git.openWithCode")}
            </Button>
          </>
        ) : null}
        {step === "install" ? (
          <>
            <Button
              type="button"
              variant="secondary"
              size="xs"
              disabled={busy}
              onClick={() =>
                void act(async () => show(await gitAccount(projectId)))
              }
              className="gap-1"
            >
              {busy ? <Spinner className="size-3" /> : null}
              {t("claudeAgent.checkAgain")}
            </Button>
            <Button
              type="button"
              variant="dark"
              size="xs"
              onClick={() => openExternalLink(TOOL_PAGE)}
            >
              {t("chatExtras.git.getTool")}
            </Button>
          </>
        ) : null}
        {step === "signIn" || step === "refused" ? (
          <Button
            type="button"
            variant="dark"
            size="xs"
            disabled={busy}
            onClick={() =>
              void act(async () => {
                const found = await gitSignIn(projectId);
                started.current = true;
                show(found);
              })
            }
            className="gap-1"
          >
            {busy ? <Spinner className="size-3" /> : null}
            {t("chatExtras.git.signIn")}
          </Button>
        ) : null}
      </div>
    </section>
  );
}
