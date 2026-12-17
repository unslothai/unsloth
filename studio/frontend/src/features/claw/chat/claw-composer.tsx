// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Alert02Icon,
  Cancel01Icon,
  InformationCircleIcon,
  PowerIcon,
  TelegramIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useAui, useAuiState } from "@assistant-ui/react";
import { type ReactElement, type ReactNode, useMemo } from "react";
import { toast } from "sonner";
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ClawApiError, dismissClawNotice, retryClaw, unqueueClawMessage } from "../api";
import { useClawThread } from "../claw-thread-context";
import { CLAW_COMMANDS, matchingCommands } from "../commands";
import { ClawCommandList } from "./claw-command-list";
import { elapsedLabel } from "./claw-state";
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

function filesLabel(count: number, t: ReturnType<typeof useT>): string {
  return count === 1 ? t("claw.queue.filesOne") : t("claw.queue.files", { count });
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
  const aui = useAui();
  // What is typed: "/" and a command's first letters list the commands to pick from.
  const typed = useAuiState(({ composer }) => composer.text);
  const slash = typed.startsWith("/") && !/\s/.test(typed);
  const matches = slash ? matchingCommands(typed) : [];
  const name = status?.name || t("claw.defaultName");
  // Each second while an approval counts down, else each minute (old notices drop out).
  const now = useNow(openApprovals(status).length > 0 ? 1000 : 60_000);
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
    !preparing &&
    !slash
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
      {slash ? (
        <Card>
          <p className="mb-1 text-ui-12 font-medium text-muted-foreground">{t("claw.commands.title")}</p>
          {matches.length > 0 ? (
            <ClawCommandList
              commands={matches}
              onPick={(item) => {
                // A command that takes a value leaves the cursor after it, to type that value.
                aui.composer().setText(item.arg ? `${item.command} ` : item.command);
                document.querySelector<HTMLTextAreaElement>(".aui-composer-input")?.focus();
              }}
            />
          ) : (
            <p className="text-ui-13 text-muted-foreground">{t("claw.commands.noMatch", { text: typed })}</p>
          )}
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
          {inPanel
            ? t("claw.composer.approvalWaitingPanel", { name })
            : t("claw.composer.approvalWaiting", {
                name,
                time: elapsedLabel(
                  now,
                  Math.max(now, Math.min(...waitingFor.map((approval) => approval.expires_at))),
                ),
              })}
        </p>
      ) : null}
      {queue.length > 0 || sending.length > 0 ? (
        <div
          className="flex flex-col gap-0.5 rounded-2xl border border-border/70 bg-background/95 px-3 pt-1.5 pb-2 shadow-sm"
          data-claw-queue=""
        >
          <p className="text-ui-12 text-muted-foreground">
            <span className="font-medium">{t("claw.queue.label", { count: queue.length + sending.length })}</span>
            {" · "}
            {t("claw.queue.labelHint", { name })}
          </p>
          {queue.map((item) => (
            <div key={item.inbound_id} className="flex min-h-6 min-w-0 items-center gap-2 text-ui-13">
              {item.channel === "telegram" ? (
                <span className="flex shrink-0" title={t("claw.queue.fromTelegram")}>
                  <HugeiconsIcon
                    icon={TelegramIcon}
                    strokeWidth={1.75}
                    className="size-3.5 text-[#229ED9]"
                    aria-label={t("claw.queue.fromTelegram")}
                  />
                </span>
              ) : (
                <span className="sr-only">{t("claw.queue.fromWindow")}</span>
              )}
              <span className="min-w-0 flex-1 truncate text-foreground/85">
                {item.text || filesLabel(item.files, t)}
              </span>
              <button
                type="button"
                onClick={() => withdraw(item.inbound_id)}
                aria-label={t("claw.queue.removeOne", { text: item.text || filesLabel(item.files, t) })}
                title={t("claw.queue.removeHint", { name })}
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
                {send.text || filesLabel(send.files, t)}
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
  const runThreads = useClawStore((state) => state.runThreads);
  const status = useClawStore((state) => state.status);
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
          {job ? t("claw.composer.backToConversation") : t("claw.composer.goToCurrent")}
        </Button>
      </Stand>
    );
  }
  if (!status?.running) return <ClawStoppedStand />;
  return <>{children}</>;
}

/** In place of the composer while the claw is stopped (or starting): what that means, and Start.
 * Also shown when there is no conversation yet to put a composer under. */
export function ClawStoppedStand(): ReactElement {
  const t = useT();
  const status = useClawStore((state) => state.status);
  const { busy, start } = useClawLifecycle();
  const name = status?.name || t("claw.defaultName");
  const starting = busy === "start" || Boolean(status?.starting);
  return (
    <Stand>
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="text-ui-14 font-medium">
          {starting ? t("claw.composer.startingHint", { name }) : t("claw.composer.stopped", { name })}
        </span>
        {starting ? null : (
          <span className="text-ui-13 text-muted-foreground">{t("claw.composer.stoppedHint")}</span>
        )}
        {!starting && status?.last_error ? (
          <span className="text-ui-13 text-destructive" data-claw-error="">
            {t("claw.state.errorNotice", { name, error: status.last_error })}
          </span>
        ) : null}
      </div>
      <Button
        size="sm"
        variant="primary"
        disabled={starting}
        onClick={() => void start()}
        title={t("claw.actions.startHint")}
      >
        {starting ? (
          <Spinner className="size-3.5" />
        ) : (
          <HugeiconsIcon icon={PowerIcon} strokeWidth={2} className="size-3.5" />
        )}
        {t("claw.actions.start", { name })}
      </Button>
    </Stand>
  );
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
