// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ArrowDown01Icon, Clock01Icon, TrashIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { DropdownMenu as DropdownMenuPrimitive } from "radix-ui";
import { type ReactElement, memo, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { fallbackTitleFromUserText } from "@/features/chat";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { deleteClawConversation, listClawConversations } from "../api";
import { useClawStore } from "../store";
import type { ClawConversation } from "../types";
import { useClawView } from "./use-claw-view";

// A header menu as Chat's title menu: its surface, rows, section label and separator inset.
const MENU = "library-actions-menu menu-soft-surface menu-flat-destructive rounded-[14px] border-0 ring-0";
const LABEL = "px-3 pb-1 pt-2 font-normal text-muted-foreground";
const SEPARATOR = "mx-3";
// A two-line row: py-2 around both lines, rounded up to a whole pixel as min-h-menu-row is.
const TWO_LINE_ROW =
  "min-h-[round(up,calc(1lh_+_2px_+_1.375_*_var(--text-ui-12)_+_16px_*_var(--ui-space-scale,1)),1px)]";
// The row's delete button, shown on hover or keyboard focus (always on touch), as the RAG model
// picker's pin. It is its own menu item, so arrow keys reach it.
const ROW_ACTION =
  "pointer-events-auto flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground opacity-[var(--row-action-opacity,0)] outline-hidden transition-colors group-hover/row:opacity-100 [@media(hover:none)]:opacity-100 hover:bg-[rgb(0_0_0_/_calc(0.06*var(--contrast-wash-gain,1)))] hover:text-destructive data-[highlighted]:bg-[rgb(0_0_0_/_calc(0.06*var(--contrast-wash-gain,1)))] data-[highlighted]:text-destructive dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:data-[highlighted]:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]";

/** "today 09:12", "yesterday 18:40", or a date: when a conversation began. */
function conversationWhen(
  createdAt: number,
  t: ReturnType<typeof useT>,
  now = new Date(),
): string {
  const date = new Date(createdAt);
  const time = date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const day = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const started = new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
  return started === day
    ? t("claw.conversations.today", { time })
    : day - started === 24 * 3600 * 1000
      ? t("claw.conversations.yesterday", { time })
      : date.toLocaleString([], {
          month: "short",
          day: "numeric",
          year: date.getFullYear() === now.getFullYear() ? undefined : "numeric",
          hour: "2-digit",
          minute: "2-digit",
        });
}

/** "Started today 09:12", "Started yesterday 18:40", or with a date. */
function conversationLabel(createdAt: number, t: ReturnType<typeof useT>): string {
  return t("claw.conversations.started", { when: conversationWhen(createdAt, t) });
}

/** Its title, or until it has one its first message as Chat's fallback title; null before any. */
function conversationTitle(item: ClawConversation): string | null {
  if (item.titled) return item.title;
  return item.opening ? fallbackTitleFromUserText(item.opening) : null;
}

/** The title over when it started, as Chat's chat rows; the start alone before any message. */
function ConversationLines({ item }: { item: ClawConversation }): ReactElement {
  const t = useT();
  const title = conversationTitle(item);
  const started = conversationLabel(item.created_at, t);
  if (!title) return <span className="min-w-0 flex-1 truncate">{started}</span>;
  return (
    <span className="flex min-w-0 flex-1 flex-col gap-0.5">
      <span className="truncate">{title}</span>
      <span className="truncate text-ui-12 leading-snug text-muted-foreground">{started}</span>
    </span>
  );
}

/** One earlier conversation, with its delete button. Memoized so a page added to a long list
 * draws only its own rows; the tick comes from the radio group. */
const PastConversation = memo(function PastConversation({
  item,
  onDelete,
}: {
  item: ClawConversation;
  onDelete: (item: ClawConversation) => void;
}): ReactElement {
  const t = useT();
  return (
    <div className="group/row has-[[data-highlighted]]:[--row-action-opacity:1] relative">
      {/* Room on the right for the delete button and the tick (pr-9 holds the tick alone); lit
          while the button is, so it reads as part of the row. */}
      <DropdownMenuRadioItem
        value={item.thread_id}
        className={cn(
          "pr-[calc(4.25rem*var(--ui-space-scale,1))] has-[~_*_[data-row-action][data-highlighted]]:bg-accent",
          conversationTitle(item) ? TWO_LINE_ROW : undefined,
        )}
      >
        <ConversationLines item={item} />
      </DropdownMenuRadioItem>
      <span className="pointer-events-none absolute inset-y-0 right-9 flex items-center">
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <DropdownMenuPrimitive.Item
              aria-label={t("claw.conversations.delete")}
              data-row-action={true}
              data-claw-conversation-delete=""
              onSelect={() => onDelete(item)}
              className={ROW_ACTION}
            >
              <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-3.5!" />
            </DropdownMenuPrimitive.Item>
          </TooltipTrigger>
          <TooltipContent side="top">{t("claw.conversations.delete")}</TooltipContent>
        </Tooltip>
      </span>
    </div>
  );
});

/** The current conversation and the earlier ones (each opens read only). */
export function ClawConversationMenu({ compact }: { compact: boolean }): ReactElement {
  const t = useT();
  const current = useClawStore((state) => state.status?.thread_id ?? null);
  const runThreads = useClawStore((state) => state.runThreads);
  const { conversation, openConversation } = useClawView();
  const [items, setItems] = useState<ClawConversation[] | null>(null);
  const [failed, setFailed] = useState(false);
  // Pages of 20 as Chat's sidebar: the next one loads as the list's end scrolls into view.
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loadingMore, setLoadingMore] = useState(false);
  const [moreFailed, setMoreFailed] = useState(false);
  const [sentinel, setSentinel] = useState<HTMLDivElement | null>(null);
  // Each open starts over from the first page; a page asked for before it is dropped.
  const generation = useRef(0);
  const [deleting, setDeleting] = useState<ClawConversation | null>(null);
  const shown = conversation ?? current;
  const confirmDelete = () => {
    const target = deleting;
    setDeleting(null);
    if (!target) return;
    deleteClawConversation(target.thread_id).then(
      () => {
        // The cursor is the last loaded row's own key, so a row taken out does not move later pages.
        setItems((previous) => previous?.filter((item) => item.thread_id !== target.thread_id) ?? null);
        if (conversation === target.thread_id) openConversation(null);
      },
      (error: unknown) =>
        toast.error(t("claw.conversations.deleteFailed"), {
          description: error instanceof Error ? error.message : String(error),
        }),
    );
  };
  const load = () => {
    const ticket = ++generation.current;
    setFailed(false);
    setNextCursor(null);
    setMoreFailed(false);
    setLoadingMore(false);
    listClawConversations().then(
      (result) => {
        if (ticket !== generation.current) return;
        setItems(result.items);
        setNextCursor(result.next_cursor);
      },
      () => {
        if (ticket === generation.current) setFailed(true);
      },
    );
  };
  // A new observer after each page: one does not fire again while the end stays in view.
  useEffect(() => {
    if (!sentinel || !nextCursor || loadingMore || moreFailed) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        observer.disconnect();
        const ticket = generation.current;
        setLoadingMore(true);
        listClawConversations(nextCursor).then(
          (result) => {
            if (ticket !== generation.current) return;
            setItems((previous) => {
              const seen = new Set((previous ?? []).map((item) => item.thread_id));
              return [
                ...(previous ?? []),
                ...result.items.filter((item) => !seen.has(item.thread_id)),
              ];
            });
            setNextCursor(result.next_cursor);
            setLoadingMore(false);
          },
          () => {
            if (ticket !== generation.current) return;
            setMoreFailed(true);
            setLoadingMore(false);
          },
        );
      },
      {
        root: sentinel.closest("[data-slot='dropdown-menu-viewport']"),
        rootMargin: "0px 0px 200px 0px",
      },
    );
    observer.observe(sentinel);
    return () => observer.disconnect();
  }, [sentinel, nextCursor, loadingMore, moreFailed]);
  const past = (items ?? []).filter((item) => item.thread_id !== current);
  const currentItem = (items ?? []).find((item) => item.thread_id === current);
  return (
    <>
      <DropdownMenu onOpenChange={(open) => (open ? load() : undefined)}>
        <DropdownMenuTrigger asChild={true}>
          <Button
            variant="ghost"
            size={compact ? "icon-sm" : "sm"}
            className={cn("rounded-[10px] text-muted-foreground aria-expanded:bg-nav-surface-hover", compact && "!size-[calc(30px*var(--ui-space-scale,1))]")}
            aria-label={t("claw.conversations.menu")}
            title={t("claw.conversations.menu")}
            data-claw-conversations=""
          >
            <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-icon" />
            {compact ? null : (
              <>
                <span className="max-w-48 truncate">
                  {shown && runThreads[shown]
                    ? t("claw.conversations.jobRun")
                    : conversation && conversation !== current
                      ? t("claw.conversations.past")
                      : t("claw.conversations.current")}
                </span>
                <HugeiconsIcon icon={ArrowDown01Icon} strokeWidth={2} className="size-3.5 shrink-0 text-muted-foreground" />
              </>
            )}
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="end"
          className={cn(MENU, "max-h-[min(60vh,var(--radix-dropdown-menu-content-available-height))] w-64 overflow-y-auto")}
        >
          {items === null && !failed ? (
            <div className="flex items-center justify-center p-3">
              <Spinner className="size-4" />
            </div>
          ) : null}
          {failed ? (
            <p className="p-3 text-ui-13 text-muted-foreground">{t("claw.conversations.loadFailed")}</p>
          ) : null}
          {items !== null ? (
            <DropdownMenuRadioGroup
              value={shown ?? ""}
              onValueChange={(threadId) => openConversation(threadId === current ? null : threadId)}
            >
              {currentItem ? (
                <>
                  <DropdownMenuLabel className={LABEL}>{t("claw.conversations.current")}</DropdownMenuLabel>
                  <DropdownMenuRadioItem
                    value={currentItem.thread_id}
                    className={conversationTitle(currentItem) ? TWO_LINE_ROW : undefined}
                  >
                    <ConversationLines item={currentItem} />
                  </DropdownMenuRadioItem>
                </>
              ) : (
                <DropdownMenuRadioItem value={current ?? ""}>
                  <span className="min-w-0 flex-1 truncate">{t("claw.conversations.current")}</span>
                </DropdownMenuRadioItem>
              )}
              <DropdownMenuSeparator className={SEPARATOR} />
              <DropdownMenuLabel className={LABEL}>{t("claw.conversations.pastHeading")}</DropdownMenuLabel>
              {past.length === 0 ? (
                <p className="px-3 pb-2 pt-1 text-ui-13 text-muted-foreground">{t("claw.conversations.none")}</p>
              ) : (
                past.map((item) => <PastConversation key={item.thread_id} item={item} onDelete={setDeleting} />)
              )}
              {nextCursor && !moreFailed ? (
                <div ref={setSentinel} aria-hidden={true} className="flex justify-center">
                  {loadingMore ? <Spinner className="m-2 size-4" /> : <span className="h-px" />}
                </div>
              ) : null}
              {moreFailed ? (
                <p className="px-3 pb-2 text-ui-13 text-muted-foreground">
                  {t("claw.conversations.loadFailed")}
                </p>
              ) : null}
            </DropdownMenuRadioGroup>
          ) : null}
        </DropdownMenuContent>
      </DropdownMenu>
      {/* Outside the menu, which closes as the delete button is chosen. */}
      <ConfirmDestructiveDialog
        open={deleting !== null}
        onOpenChange={(open) => (open ? undefined : setDeleting(null))}
        title={t("claw.conversations.delete")}
        description={t("claw.conversations.deleteBody", {
          when: deleting ? conversationWhen(deleting.created_at, t) : "",
        })}
        confirmLabel={t("common.delete")}
        onConfirm={confirmDelete}
      />
    </>
  );
}
