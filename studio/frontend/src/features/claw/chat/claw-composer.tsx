// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Alert02Icon,
  Cancel01Icon,
  InformationCircleIcon,
  PowerIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useAui, useAuiState } from "@assistant-ui/react";
import { type ReactElement, type ReactNode, useMemo } from "react";
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { dismissClawNotice, retryClaw } from "../api";
import { useClawThread } from "../claw-thread-context";
import { CLAW_COMMANDS, matchingCommands } from "../commands";
import { ClawCommandList } from "./claw-command-list";
import { elapsedLabel } from "./claw-state";
import { useNow } from "../use-now";
import { openApprovals } from "../events";
import { useClawStore } from "../store";
import { useClawLifecycle } from "./use-claw-lifecycle";
import { useClawView } from "./use-claw-view";

// Notices older than this stay out of the strip; ones that stop being true are cleared sooner.
const NOTICE_WINDOW_MS = 2 * 3600 * 1000;
// Chat's amber notice (tool-calls-paused-notice) over an opaque page colour: these sit over the
// thread, and a see-through notice would show the messages scrolling under it.
const WARNING_SURFACE =
  "bg-background bg-[linear-gradient(rgb(245_158_11/0.1),rgb(245_158_11/0.1))] text-amber-900 dark:text-amber-200";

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
        "relative flex items-start gap-2.5 rounded-lg px-3 py-2 text-ui-14",
        tone === "warning" ? WARNING_SURFACE : "menu-soft-surface",
      )}
    >
      {/* The icon and the dismiss button each sit in a box one text line tall: centered on a
          single line, and on the first line of a longer card. */}
      <span className="flex h-[1lh] shrink-0 items-center">
        <HugeiconsIcon
          icon={tone === "warning" ? Alert02Icon : InformationCircleIcon}
          strokeWidth={1.75}
          className="size-4 opacity-70"
        />
      </span>
      <div className="min-w-0 flex-1">{children}</div>
      {onDismiss ? (
        <span className="flex h-[1lh] shrink-0 items-center">
          <button
            type="button"
            onClick={onDismiss}
            aria-label={t("claw.cards.dismiss")}
            className="-mr-1 flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-nav-surface-hover hover:text-foreground"
          >
            <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-3.5" />
          </button>
        </span>
      ) : null}
    </div>
  );
}

/** Above the composer in the claw's current conversation: command replies and the claw's notices
 * to this window, and a pointer to an approval waiting above. Waiting messages show in Chat's
 * prompt queue, under these. */
export function ClawComposerTop(): ReactElement | null {
  const t = useT();
  const thread = useClawThread();
  const cards = useClawStore((state) => state.commandCards);
  const dismissCard = useClawStore((state) => state.dismissCard);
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
  const waitingFor = openApprovals(status).filter(
    (approval) => approval.thread_id === thread.threadId && approval.origin === "chat",
  );
  const waiting = waitingFor.length > 0;
  // A browser question waits in the browser panel's bar, not in the thread.
  const inPanel = waiting && waitingFor.every((approval) => approval.kind === "browser");
  if (cards.length === 0 && notices.length === 0 && !waiting && !slash) return null;
  const dismissNotice = (id: string) => {
    useClawStore.setState((store) =>
      store.status
        ? { status: { ...store.status, notices: store.status.notices.filter((n) => n.id !== id) } }
        : {},
    );
    void dismissClawNotice(id).catch(() => undefined);
  };
  return (
    // The composer's own column, as Chat's banner above it uses, so the cards line up with it.
    <div
      className="mx-auto mb-2 flex w-full max-w-[var(--custom-chat-shell-max-width,var(--thread-content-max-width,46rem))] flex-col gap-1.5"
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
      {waiting ? (
        <p className={cn("flex items-start gap-2 rounded-lg px-3 py-2 text-pretty text-ui-12 leading-relaxed", WARNING_SURFACE)}>
          <span className="flex h-[1lh] shrink-0 items-center">
            <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="size-3.5" />
          </span>
          <span className="min-w-0">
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
          <HugeiconsIcon icon={PowerIcon} strokeWidth={1.75} className="size-icon" />
        )}
        {t("claw.actions.start", { name })}
      </Button>
    </Stand>
  );
}

function Stand({ children }: { children: ReactNode }): ReactElement {
  return (
    <div
      className="menu-soft-surface mx-auto flex w-full max-w-(--thread-max-width) flex-wrap items-center justify-between gap-3 rounded-[22px] px-5 py-4"
      data-claw-composer-stand=""
    >
      {children}
    </div>
  );
}
