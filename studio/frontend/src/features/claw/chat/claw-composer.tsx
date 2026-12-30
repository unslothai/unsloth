// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Alert02Icon,
  ArrowRight02Icon,
  Cancel01Icon,
  InformationCircleIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, type ReactNode, useMemo, useState } from "react";
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { clawJobAction, dismissClawNotice, retryClaw, patchClawSettings } from "../api";
import { useClawThread } from "../claw-thread-context";
import { CLAW_COMMANDS } from "../commands";
import { useJobActions } from "../jobs/job-item";
import { ApprovalItem } from "./claw-approval-item";
import { ClawAvatarImage } from "./claw-avatar";
import { ClawCommandList } from "./claw-command-list";
import { answeringInstead, elapsedLabel, modelLabel } from "./claw-state";
import { ModelGone } from "../pickers";
import { useNow } from "../use-now";
import { openApprovals } from "../event-state";
import { useClawStore } from "../store";
import { useClawLifecycle } from "./use-claw-lifecycle";
import { useClawView } from "./use-claw-view";

const NOTICE_WINDOW_MS = 2 * 3600 * 1000;
function Card({
  children,
  tone = "neutral",
  onDismiss,
}: {
  children: ReactNode;
  tone?: "neutral" | "warning";
  onDismiss?: () => void;
}): ReactElement {
  const t = useT();
  return (
    <div
      className="glass-float-surface flex w-full items-start gap-3 rounded-[calc(22px*var(--ui-space-scale,1))] bg-white py-3 pr-3 pl-4 text-sm text-foreground shadow-[var(--composer-shadow)] fade-in animate-in duration-300 dark:bg-card"
    >
      <span className="flex h-[1lh] shrink-0 items-center">
        <HugeiconsIcon
          icon={tone === "warning" ? Alert02Icon : InformationCircleIcon}
          strokeWidth={1.75}
          className={cn("size-4.5", tone === "warning" ? "text-amber-600 dark:text-amber-400" : "text-muted-foreground")}
        />
      </span>
      <div className="min-w-0 flex-1">{children}</div>
      {onDismiss ? (
        <span className="flex h-[1lh] shrink-0 items-center">
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            onClick={onDismiss}
            aria-label={t("claw.cards.dismiss")}
            className="shrink-0 text-muted-foreground"
          >
            <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-4" />
          </Button>
        </span>
      ) : null}
    </div>
  );
}

export function ClawComposerTop(): ReactElement | null {
  const t = useT();
  const thread = useClawThread();
  const cards = useClawStore((state) => state.commandCards);
  const dismissCard = useClawStore((state) => state.dismissCard);
  const status = useClawStore((state) => state.status);
  const name = status?.name || t("claw.defaultName");
  const now = useNow(openApprovals(status).length > 0 ? 1000 : 60_000);
  const notices = useMemo(() => {
    const cutoff = now - NOTICE_WINDOW_MS;
    return (status?.notices ?? []).filter((notice) => notice.at >= cutoff).slice(-3);
  }, [status?.notices, now]);
  if (!thread || !thread.current) return null;
  const waitingFor = openApprovals(status).filter(
    (approval) => approval.thread_id === thread.threadId && approval.origin === "chat",
  );
  const waiting = waitingFor.length > 0;
  const inPanel = waiting && waitingFor.every((approval) => approval.kind === "browser");
  const answering = answeringInstead(status);
  const gone = Boolean(status?.running && status.model.problem);
  if (cards.length === 0 && notices.length === 0 && !waiting && !answering && !gone) return null;
  const dismissNotice = (id: string) => {
    useClawStore.setState((store) =>
      store.status
        ? { status: { ...store.status, notices: store.status.notices.filter((n) => n.id !== id) } }
        : {},
    );
    void dismissClawNotice(id).catch(() => undefined);
  };
  return (
    <div
      className="mx-auto mb-2 flex w-full max-w-[var(--custom-chat-shell-max-width,var(--thread-content-max-width,46rem))] flex-col gap-2"
      data-claw-composer-top=""
    >
      {notices.map((notice) => (
        <Card key={notice.id} tone="warning" onDismiss={() => dismissNotice(notice.id)}>
          <p className="whitespace-pre-wrap break-words">{notice.text}</p>
          {notice.action === "retry" ? (
            <Button
              size="sm"
              variant="outline"
              className="mt-2"
              onClick={() => {
                dismissNotice(notice.id);
                void retryClaw().catch(() => undefined);
              }}
            >
              {t("claw.cards.retry")}
            </Button>
          ) : null}
        </Card>
      ))}
      {gone ? (
        <Card tone="warning">
          <ModelGone model={status?.model.id ?? null} className="text-inherit dark:text-inherit" />
        </Card>
      ) : null}
      {cards.map((card) => (
        <Card key={card.id} onDismiss={() => dismissCard(card.id)}>
          {card.kind === "help" ? (
            <div className="flex flex-col gap-1.5">
              <p className="text-ui-13 font-medium">{t("claw.commands.title")}</p>
              <ClawCommandList commands={CLAW_COMMANDS} />
              <p className="text-ui-12 text-muted-foreground">{t("claw.commands.hint", { name })}</p>
            </div>
          ) : card.markdown ? (
            <MarkdownPreview
              markdown={card.text.replace(/([^\n])\n(?!\n)/g, "$1  \n")}
              className="max-h-64 border-0 bg-transparent p-0 text-sm"
            />
          ) : (
            <p className="max-h-64 overflow-y-auto whitespace-pre-wrap break-words">{card.text}</p>
          )}
        </Card>
      ))}
      {waitingFor
        .filter((approval) => approval.kind === "tool" && approval.tool_call_id === null)
        .map((approval) => (
          <div
            key={approval.key}
            className="glass-float-surface w-full rounded-[calc(22px*var(--ui-space-scale,1))] bg-white p-4 shadow-[var(--composer-shadow)] dark:bg-card"
          >
            <ApprovalItem approval={approval} />
          </div>
        ))}
      {waiting ? (
        <p
          className="mx-auto flex max-w-full items-center gap-2 rounded-full bg-amber-500/10 px-4 py-2 text-ui-13 text-amber-800 dark:text-amber-200"
          data-claw-approval-wait=""
        >
          <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="size-3.5 shrink-0" />
          <span className="min-w-0 truncate">
            {inPanel
              ? t("claw.composer.approvalWaitingPanel", { name })
              : t("claw.composer.approvalWaiting", {
                  name,
                  time: elapsedLabel(
                    now,
                    Math.max(now, Math.min(...waitingFor.map((approval) => approval.expires_at))),
                  ),
                })}
          </span>
        </p>
      ) : null}
      {answering ? (
        <p
          className="mx-auto max-w-full rounded-2xl bg-muted px-3 py-1 text-center text-ui-12 text-pretty wrap-anywhere text-foreground/80"
          data-claw-model-instead=""
        >
          {t("claw.status.modelInstead", { model: answering })}{" "}
          <button
            type="button"
            onClick={() => void patchClawSettings({ model: status?.model.id ?? null }).catch(() => undefined)}
            className="cursor-pointer font-medium text-foreground underline-offset-2 hover:underline focus-visible:underline focus-visible:outline-none"
            data-claw-use-chosen=""
          >
            {t("claw.composer.useChosen", { model: modelLabel(status?.model.id) })}
          </button>
        </p>
      ) : null}
    </div>
  );
}

export function ClawComposerSlot({ children }: { children: ReactNode }): ReactElement {
  const t = useT();
  const thread = useClawThread();
  const runThreads = useClawStore((state) => state.runThreads);
  const status = useClawStore((state) => state.status);
  const { openConversation } = useClawView();
  const [stopping, setStopping] = useState<string>();
  const { act } = useJobActions(() => setStopping(thread?.threadId));
  if (!thread) return <>{children}</>;
  if (thread.readOnly) {
    const live = status?.jobs_running.find((run) => run.thread_id === thread.threadId);
    const job = live?.slug ?? runThreads[thread.threadId];
    const label = job ? t("claw.composer.jobRun", { name: job }) : t("claw.composer.pastConversation");
    const back = job ? t("claw.composer.backToConversation") : t("claw.composer.goToCurrent");
    return (
      <div className="@container">
        <div
          className="mx-auto flex h-12 w-fit max-w-full items-center gap-1.5 rounded-full border border-border/60 bg-popover pr-1.5 pl-5 text-sm shadow-[0_1px_4px_rgb(0_0_0/0.04)]"
          data-claw-composer-stand=""
        >
          <span className="mr-1.5 min-w-0 truncate text-muted-foreground" title={label}>
            {label}
          </span>
          {live ? (
            <Button
              size="sm"
              variant="outline"
              className="shrink-0 rounded-full"
              disabled={stopping === thread.threadId}
              onClick={() => act(() => clawJobAction(live.slug, "stop"))}
              data-claw-stop-run=""
            >
              {t("claw.jobs.stop")}
            </Button>
          ) : null}
          <Button
            size="sm"
            variant="dark"
            className="min-h-[calc(34px*var(--ui-space-scale,1))] shrink-0 rounded-full"
            onClick={() => openConversation(null)}
            aria-label={back}
            title={back}
          >
            <span className={cn(live && "hidden @sm:inline")}>{back}</span>
            <HugeiconsIcon icon={ArrowRight02Icon} strokeWidth={1.75} className="size-4" data-icon="inline-end" />
          </Button>
        </div>
      </div>
    );
  }
  if (!status?.running) return <ClawStoppedStand />;
  return <>{children}</>;
}

export function ClawStoppedStand(): ReactElement {
  const t = useT();
  const status = useClawStore((state) => state.status);
  const { busy, start } = useClawLifecycle();
  const name = status?.name || t("claw.defaultName");
  const starting = busy === "start" || Boolean(status?.starting);
  const reason = starting ? null : (status?.last_error ?? null);
  return (
    <div
      className="unsloth-composer-surface mx-auto min-h-13 max-w-[var(--custom-chat-shell-max-width,var(--thread-content-max-width,46rem))] flex-row! items-center gap-2.5 rounded-full! p-2!"
      data-claw-composer-stand=""
    >
      <span className={cn("size-9 shrink-0 transition-[filter,opacity]", !starting && "opacity-60 grayscale")}>
        <ClawAvatarImage />
      </span>
      <div className="flex min-w-0 flex-1 flex-col justify-center">
        <span
          className={cn("truncate", reason ? "text-ui-14 leading-tight" : "text-ui-15 text-muted-foreground")}
          title={starting ? undefined : t("claw.composer.stoppedHint")}
        >
          {starting ? t("claw.composer.startingHint", { name }) : t("claw.composer.stopped", { name })}
        </span>
        {reason ? (
          <span className="truncate text-ui-12 leading-tight text-muted-foreground" title={reason} data-claw-error="">
            {reason}
          </span>
        ) : null}
      </div>
      <Button
        size="sm"
        variant="primary"
        className="h-9 shrink-0 rounded-full px-4"
        disabled={starting}
        onClick={() => void start()}
        title={t("claw.actions.startHint")}
      >
        {starting ? <Spinner className="size-3.5" /> : null}
        {t("claw.actions.start", { name })}
      </Button>
    </div>
  );
}
