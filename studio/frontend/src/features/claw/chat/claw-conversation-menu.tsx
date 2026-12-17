// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ArrowDown01Icon, Clock01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, memo, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { listClawConversations } from "../api";
import { useClawStore } from "../store";
import type { ClawConversation } from "../types";
import { useClawView } from "./use-claw-view";

/** "Started today 09:12", "Started yesterday 18:40", or with a date: when a conversation began. */
function conversationLabel(
  createdAt: number,
  t: ReturnType<typeof useT>,
  now = new Date(),
): string {
  const date = new Date(createdAt);
  const time = date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const day = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const started = new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
  const when =
    started === day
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
  return t("claw.conversations.started", { when });
}

/** One earlier conversation. Memoized so a page added to a long list draws only its own rows. */
const PastConversation = memo(function PastConversation({
  item,
  selected,
  onOpen,
}: {
  item: ClawConversation;
  selected: boolean;
  onOpen: (threadId: string) => void;
}): ReactElement {
  const t = useT();
  return (
    <DropdownMenuItem onSelect={() => onOpen(item.thread_id)}>
      <span className="flex-1">{conversationLabel(item.created_at, t)}</span>
      {selected ? <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="size-4" /> : null}
    </DropdownMenuItem>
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
  const shown = conversation ?? current;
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
    <DropdownMenu onOpenChange={(open) => (open ? load() : undefined)}>
      <DropdownMenuTrigger asChild={true}>
        <Button
          variant="ghost"
          size={compact ? "icon-sm" : "sm"}
          className="text-muted-foreground"
          aria-label={t("claw.conversations.menu")}
          title={t("claw.conversations.menu")}
          data-claw-conversations=""
        >
          <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-4" />
          {compact ? null : (
            <>
              <span className="max-w-48 truncate">
                {shown && runThreads[shown]
                  ? t("claw.conversations.jobRun")
                  : conversation && conversation !== current
                    ? t("claw.conversations.past")
                    : t("claw.conversations.current")}
              </span>
              <HugeiconsIcon icon={ArrowDown01Icon} strokeWidth={2} className="size-3.5" />
            </>
          )}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        className="app-user-menu menu-soft-surface max-h-[min(60vh,var(--radix-dropdown-menu-content-available-height))] w-64 overflow-y-auto rounded-[14px] border-0 font-heading ring-0"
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
          <>
            <DropdownMenuItem onSelect={() => openConversation(null)}>
              <span className="flex-1">
                {t("claw.conversations.current")}
                {currentItem ? (
                  <span className="block text-ui-12 text-muted-foreground">
                    {conversationLabel(currentItem.created_at, t)}
                  </span>
                ) : null}
              </span>
              {shown === current ? (
                <HugeiconsIcon icon={Tick02Icon} strokeWidth={2} className="size-4" />
              ) : null}
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuLabel className="text-ui-12 font-medium text-muted-foreground">
              {t("claw.conversations.pastHeading")}
            </DropdownMenuLabel>
            {past.length === 0 ? (
              <p className="px-2 pb-2 text-ui-13 text-muted-foreground">{t("claw.conversations.none")}</p>
            ) : (
              past.map((item) => (
                <PastConversation
                  key={item.thread_id}
                  item={item}
                  selected={shown === item.thread_id}
                  onOpen={openConversation}
                />
              ))
            )}
            {nextCursor && !moreFailed ? (
              <div ref={setSentinel} aria-hidden={true} className="flex justify-center">
                {loadingMore ? <Spinner className="m-2 size-4" /> : <span className="h-px" />}
              </div>
            ) : null}
            {moreFailed ? (
              <p className="px-2 pb-2 text-ui-13 text-muted-foreground">
                {t("claw.conversations.loadFailed")}
              </p>
            ) : null}
          </>
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
