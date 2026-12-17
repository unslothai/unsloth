// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Alert02Icon,
  Cancel01Icon,
  InformationCircleIcon,
  PlayIcon,
  TelegramIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, type ReactNode, useMemo } from "react";
import { toast } from "sonner";
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ClawApiError, dismissClawNotice, retryClaw, unqueueClawMessage } from "../api";
import { useClawThread } from "../claw-thread-context";
import { useNow } from "../use-now";
import { openApprovals } from "../events";
import { refreshClawStatus, useClawStore } from "../store";
import { useClawLifecycle } from "./use-claw-lifecycle";
import { useClawView } from "./use-claw-view";

// Notices older than this stay out of the strip; ones that stop being true are cleared sooner.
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
      className={cn(
        "relative flex items-start gap-2.5 rounded-2xl border px-3.5 py-2.5 text-ui-14 shadow-sm",
        tone === "warning"
          ? "border-amber-500/25 bg-amber-50 text-amber-950 dark:bg-amber-500/10 dark:text-amber-100"
          : "border-border/70 bg-background",
      )}
    >
      <HugeiconsIcon
        icon={tone === "warning" ? Alert02Icon : InformationCircleIcon}
        strokeWidth={1.75}
        className="mt-0.5 size-4 shrink-0 opacity-70"
      />
      <div className="min-w-0 flex-1">{children}</div>
      {onDismiss ? (
        <button
          type="button"
          onClick={onDismiss}
          aria-label={t("claw.cards.dismiss")}
          className="-mr-1 flex size-6 shrink-0 items-center justify-center rounded-full text-muted-foreground hover:bg-muted hover:text-foreground"
        >
          <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3.5" />
        </button>
      ) : null}
    </div>
  );
}

/** Above the composer in the claw's current conversation: command replies and the claw's notices
 * to this window, what waits in its queue, and a pointer to an approval waiting above. */
export function ClawComposerTop(): ReactElement | null {
  const t = useT();
  const thread = useClawThread();
  const cards = useClawStore((state) => state.commandCards);
  const dismissCard = useClawStore((state) => state.dismissCard);
  const pending = useClawStore((state) => state.pendingSends);
  const status = useClawStore((state) => state.status);
  const now = useNow(60_000);
  const notices = useMemo(() => {
    const cutoff = now - NOTICE_WINDOW_MS;
    return (status?.notices ?? []).filter((notice) => notice.at >= cutoff).slice(-3);
  }, [status?.notices, now]);
  if (!thread || !thread.current) return null;
  const queue = status?.queue ?? [];
  const queuedIds = new Set(queue.map((item) => item.inbound_id));
  const sending = pending.filter((send) => !send.inboundId || !queuedIds.has(send.inboundId));

  const waitingFor = openApprovals(status).filter(
    (approval) => approval.thread_id === thread.threadId && approval.origin === "chat",
  );
  const waiting = waitingFor.length > 0;
  // A browser question waits in the browser panel's bar, not in the thread.
  const inPanel = waiting && waitingFor.every((approval) => approval.kind === "browser");
  // The turn has begun (the owner's message is in the thread) but its reply has not started yet:
  // the model is being checked or loaded.
  const preparing =
    status?.turn.active === true &&
    !status.turn.run_id &&
    status.turn.thread_id === thread.threadId &&
    !waiting;
  if (
    cards.length === 0 &&
    notices.length === 0 &&
    queue.length === 0 &&
    sending.length === 0 &&
    !waiting &&
    !preparing
  ) {
    return null;
  }
  // A waiting message from either channel is withdrawn before its turn; one a turn already took
  // is answered now, and Stop ends that reply.
  const withdraw = (inboundId: string) => {
    void unqueueClawMessage(inboundId).then(
      () => refreshClawStatus(),
      (error: unknown) => {
        toast.error(
          error instanceof ClawApiError && error.status === 409
            ? t("claw.queue.alreadyStarted")
            : t("claw.queue.removeFailed"),
        );
        void refreshClawStatus();
      },
    );
  };
  const dismissNotice = (id: string) => {
    useClawStore.setState((store) =>
      store.status
        ? { status: { ...store.status, notices: store.status.notices.filter((n) => n.id !== id) } }
        : {},
    );
    void dismissClawNotice(id).catch(() => undefined);
  };
  return (
    <div className="mb-2 flex flex-col gap-1.5 px-1" data-claw-composer-top="">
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
      {cards.map((card) => (
        <Card key={card.id} onDismiss={() => dismissCard(card.id)}>
          {card.markdown ? (
            <MarkdownPreview
              // Each line is a line, as Telegram shows it.
              markdown={card.text.replace(/([^\n])\n(?!\n)/g, "$1  \n")}
              className="max-h-64 border-0 bg-transparent p-0 text-ui-14"
            />
          ) : (
            <p className="max-h-64 overflow-y-auto whitespace-pre-wrap break-words">{card.text}</p>
          )}
        </Card>
      ))}
      {preparing ? (
        <p
          className="flex items-center gap-1.5 px-2 text-ui-13 text-muted-foreground"
          data-claw-preparing=""
        >
          <Spinner className="size-3.5" />
          {t("claw.composer.preparing")}
        </p>
      ) : null}
      {waiting ? (
        <p className="flex items-center gap-1.5 px-2 text-ui-13 font-medium text-amber-700 dark:text-amber-400">
          <HugeiconsIcon icon={Alert02Icon} strokeWidth={2} className="size-3.5" />
          {inPanel ? t("claw.composer.approvalWaitingPanel") : t("claw.composer.approvalWaiting")}
        </p>
      ) : null}
      {queue.length > 0 || sending.length > 0 ? (
        <div
          className="flex flex-col gap-0.5 rounded-2xl border border-border/70 bg-background/95 px-3 pt-1.5 pb-2 shadow-sm"
          data-claw-queue=""
        >
          <p className="text-ui-12 font-medium text-muted-foreground">
            {t("claw.queue.label")} · {queue.length + sending.length}
          </p>
          {queue.map((item) => (
            <div key={item.inbound_id} className="flex min-h-6 min-w-0 items-center gap-2 text-ui-13">
              {item.channel === "telegram" ? (
                <HugeiconsIcon
                  icon={TelegramIcon}
                  strokeWidth={1.75}
                  className="size-3.5 shrink-0 text-[#229ED9]"
                  aria-label={t("claw.queue.fromTelegram")}
                />
              ) : (
                <span className="size-1.5 shrink-0 rounded-full bg-muted-foreground/50 mx-1" aria-label={t("claw.queue.fromWindow")} />
              )}
              <span className="min-w-0 flex-1 truncate text-foreground/85">
                {item.text || t("claw.queue.files", { count: item.files })}
              </span>
              <button
                type="button"
                onClick={() => withdraw(item.inbound_id)}
                aria-label={t("claw.queue.removeOne", { text: item.text || t("claw.queue.files", { count: item.files }) })}
                title={t("claw.queue.removeHint")}
                className="flex h-6 shrink-0 items-center gap-1 rounded-full px-2 text-ui-12 text-muted-foreground hover:bg-muted hover:text-foreground"
                data-claw-unqueue=""
              >
                <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3.5" />
                <span>{t("claw.queue.remove")}</span>
              </button>
            </div>
          ))}
          {sending.map((send) => (
            <div key={send.clientId} className="flex min-h-6 min-w-0 items-center gap-2 text-ui-13 text-muted-foreground">
              <Spinner className="size-3.5 shrink-0" />
              <span className="min-w-0 flex-1 truncate">
                {send.text || t("claw.queue.files", { count: send.files })}
              </span>
              <span className="shrink-0 text-ui-12">{t("claw.queue.sending")}</span>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/** The composer, or what stands in for it: a stopped claw, an earlier conversation, a job's run. */
export function ClawComposerSlot({ children }: { children: ReactNode }): ReactElement {
  const t = useT();
  const thread = useClawThread();
  const status = useClawStore((state) => state.status);
  const runThreads = useClawStore((state) => state.runThreads);
  const { busy, start } = useClawLifecycle();
  const { openConversation } = useClawView();
  if (!thread) return <>{children}</>;
  if (thread.readOnly) {
    const job = runThreads[thread.threadId];
    return (
      <Stand>
        <span className="text-ui-14 text-muted-foreground">
          {job ? t("claw.composer.jobRun", { name: job }) : t("claw.composer.pastConversation")}
        </span>
        <Button size="sm" variant="outline" onClick={() => openConversation(null)}>
          {runThreads[thread.threadId] ? t("claw.composer.backToConversation") : t("claw.composer.goToCurrent")}
        </Button>
      </Stand>
    );
  }
  if (!status?.running) {
    const starting = busy === "start" || status?.starting;
    return (
      <Stand>
        <div className="flex min-w-0 flex-col">
          <span className="text-ui-14 font-medium">
            {starting ? t("claw.composer.startingHint") : t("claw.composer.stopped")}
          </span>
          {starting ? null : (
            <span className="text-ui-13 text-muted-foreground">{t("claw.composer.stoppedHint")}</span>
          )}
        </div>
        <Button size="sm" variant="primary" disabled={Boolean(starting)} onClick={() => void start()}>
          {starting ? (
            <Spinner className="size-3.5" />
          ) : (
            <HugeiconsIcon icon={PlayIcon} strokeWidth={2} className="size-3.5 fill-current" />
          )}
          {t("claw.actions.start")}
        </Button>
      </Stand>
    );
  }
  return <>{children}</>;
}

function Stand({ children }: { children: ReactNode }): ReactElement {
  return (
    <div
      className="mx-auto flex w-full max-w-(--thread-max-width) flex-wrap items-center justify-between gap-3 rounded-[22px] border border-border/70 bg-background px-5 py-4 shadow-sm"
      data-claw-composer-stand=""
    >
      {children}
    </div>
  );
}
