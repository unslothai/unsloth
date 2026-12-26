// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { ConnectorLogo } from "@/features/connectors/connector-layout";
import { useCopyFeedback } from "@/hooks/use-copy-feedback";
import { useT } from "@/i18n";
import { openExternalLink } from "@/lib/open-link";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Copy01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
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
  needed: sending,
}: { projectId: string; needed: boolean }) {
  const t = useT();
  const { busy, act } = useGitAction();
  const { copied, copy } = useCopyFeedback();
  const refusal = useSignInRefused((of) => of[projectId]);
  const reading = refusal === "read";
  const needed = sending || Boolean(refusal);
  const [account, setAccount] = useState<GithubAccount | null>(null);
  const started = useRef(false);
  const request = useRef<AbortController | null>(null);
  const waiting = Boolean(account?.code);
  const signedIn = Boolean(account?.signedIn);

  const show = useCallback(
    (found: GithubAccount) => {
      setAccount(found);
      const done = started.current && signInDone(found);
      started.current = Boolean(found.code);
      if (!done) return;
      useSignInRefused.setState({ [projectId]: undefined });
      toast.success(t("chatExtras.git.signedIn"));
    },
    [projectId, t],
  );
  const refresh = useCallback(
    async (action?: "start" | "cancel" | "check") => {
      if (!action && request.current) return;
      request.current?.abort();
      const controller = new AbortController();
      request.current = controller;
      try {
        const found =
          action === "start"
            ? await gitSignIn(projectId, reading)
            : action === "cancel"
              ? await gitCancelSignIn(projectId, reading)
              : await gitAccount(projectId, controller.signal, reading);
        if (controller.signal.aborted) return;
        if (action) started.current = action === "start";
        show(found);
      } finally {
        if (request.current === controller) request.current = null;
      }
    },
    [projectId, reading, show],
  );
  const again = useCallback(
    () => void refresh().catch(() => undefined),
    [refresh],
  );
  useEffect(() => {
    if (needed) again();
    return () => {
      request.current?.abort();
      request.current = null;
    };
  }, [needed, again]);
  useEffect(() => {
    if (!(needed || waiting) || (signedIn && !refusal)) return;
    const timer = waiting ? setInterval(again, POLL_MS) : undefined;
    window.addEventListener("focus", again);
    return () => {
      clearInterval(timer);
      window.removeEventListener("focus", again);
    };
  }, [needed, waiting, signedIn, refusal, again]);

  const step = signInStep(account, Boolean(refusal));
  if (!step || !account || !(needed || waiting)) return null;
  const { code, error, install } = account;
  // Safari blocks a tab opened after an await.
  const openWithCode = () => {
    if (code) void copy(code);
    openExternalLink(DEVICE_PAGE);
  };
  const failed = Boolean(error) && (step === "signIn" || step === "refused");
  const note = failed
    ? signInErrorText(error ?? "", t)
    : step === "refused" || step === "install"
      ? t(`chatExtras.git.signInNotes.${step}`)
      : null;
  return (
    <section
      data-git-sign-in={step}
      aria-label={t("chatExtras.git.signIn")}
      className="flex flex-wrap items-center gap-x-3 gap-y-2.5 rounded-2xl border border-border/70 bg-background p-2.5"
    >
      <div className="flex grow basis-[calc(220px*var(--ui-space-scale,1))] items-center gap-3">
        <ConnectorLogo
          connectorId="github"
          name="GitHub"
          className="ms-1 size-7"
        />
        <div aria-live="polite" className="min-w-0 flex-1 text-pretty">
          <p className="text-ui-13 font-medium">
            {t(
              `chatExtras.git.signInHints.${step === "install" ? "signIn" : step}`,
            )}
          </p>
          {code ? (
            <p className="mt-0.5 flex items-center gap-1.5 text-xs text-muted-foreground">
              <Spinner className="size-3" />
              {t("shell.navigation.chatAwaitingApproval")}
            </p>
          ) : null}
          {note ? (
            <p
              className={cn(
                "mt-0.5 line-clamp-3 text-xs break-words",
                failed
                  ? "text-amber-700 dark:text-amber-400"
                  : "text-muted-foreground",
              )}
            >
              {note}
            </p>
          ) : null}
        </div>
      </div>
      {code ? (
        <code
          dir="ltr"
          className="basis-full py-1 text-center font-sans text-lg font-semibold whitespace-nowrap tabular-nums select-all"
        >
          {[...code].map((letter, at) => (
            <span
              // biome-ignore lint/suspicious/noArrayIndexKey: a code's letters repeat and never move
              key={at}
              className={
                letter === "-"
                  ? "inline-block w-[5%] text-muted-foreground"
                  : "mx-[0.5%] inline-block w-[10%] max-w-9 rounded-[10px] bg-muted py-2"
              }
            >
              {letter}
            </span>
          ))}
        </code>
      ) : null}
      {step === "install" && install ? (
        <div className="flex min-w-0 basis-full items-center gap-1 rounded-xl bg-muted/60 py-1 ps-3 pe-1">
          <code
            dir="ltr"
            className="min-w-0 flex-1 truncate text-start font-mono text-xs select-all"
          >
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
              size="sm"
              className="text-ui-13"
              disabled={busy}
              onClick={() => void act(() => refresh("cancel"))}
            >
              {t("common.cancel")}
            </Button>
            <Button
              type="button"
              variant="dark"
              size="sm"
              className="text-ui-13"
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
              size="sm"
              disabled={busy}
              onClick={() => void act(() => refresh("check"))}
              className="gap-1.5 text-ui-13"
            >
              {busy ? <Spinner className="size-3.5" /> : null}
              {t("claudeAgent.checkAgain")}
            </Button>
            <Button
              type="button"
              variant="dark"
              size="sm"
              className="text-ui-13"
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
            size="sm"
            disabled={busy}
            onClick={() => void act(() => refresh("start"))}
            className="gap-1.5 text-ui-13"
          >
            {busy ? <Spinner className="size-3.5" /> : null}
            {t("chatExtras.git.signIn")}
          </Button>
        ) : null}
      </div>
    </section>
  );
}
