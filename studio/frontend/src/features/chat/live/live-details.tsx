// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"use client";

import "@/i18n/en/surfaces";
import { DetailRow, DetailSection } from "@/components/assistant-ui/message-response-details-sheet";
import { useT } from "@/i18n";
import { type ThreadMessage, useAui, useAuiState } from "@assistant-ui/react";
import { useMemo, useSyncExternalStore } from "react";
import { endedEarlyInPart } from "../utils/continuation";
import { readDrawing } from "./drawing-svg";
import { cutOffLiveSource, findLiveFences, liveSource } from "./live-fences";
import { livePages, pageHash } from "./live-pages";
import { liveMarkOf } from "./live-replies";
import { type LiveNames, liveTitle } from "./live-text";
import { type MessageWithFiles, savedPageKey, savedPages } from "./python-page";
import { findLivePage } from "./use-live-page";

/** The key of a page whose file has no hash isn't known here, only the file. */
type PageRef = { key: string } | { file: string };
type Ended = { title: string; how: "shown" | "failed" | "endedEarly" } | { title: string; page: PageRef };

/** The live blocks of a reply and how each one ended. One that is still being written isn't there yet. */
function endedBlocks(message: ThreadMessage, messages: readonly MessageWithFiles[], names: LiveNames): Ended[] {
  const parts = message.content;
  const pages = new Map<string, number>();
  return parts.flatMap((part, index): Ended[] => {
    if (part.type !== "text") return [];
    const writing = message.status?.type === "running" && index === parts.length - 1;
    const early = endedEarlyInPart({ ...message, parts }, index) ? cutOffLiveSource(part.text) : null;
    return findLiveFences(part.text)
      .filter(({ closed }) => closed || !writing)
      .map((fence) => {
        const title = liveTitle(fence, names);
        if (early === liveSource(fence.source)) return { title, how: "endedEarly" };
        if (fence.kind === "page") {
          const saved = savedPages(fence.source, messages, message.id, index);
          const hash = saved ? savedPageKey(saved[0]) : pageHash(fence.source);
          if (hash === null) return { title, page: { file: saved?.[0]?.file ?? "" } };
          // As page-manager.ts numbers equal pages.
          const number = (pages.get(hash) ?? 0) + 1;
          pages.set(hash, number);
          return { title, page: { key: number > 1 ? `${hash}-${number}` : hash } };
        }
        return { title, how: typeof readDrawing(fence.source) === "string" ? "failed" : "shown" };
      });
  });
}

/** A page and its state now, or the first error it had. */
function PageRow({ title, messageId, page: ref }: { title: string; messageId: string; page: PageRef }) {
  const t = useT();
  const chatId = useAuiState(({ threadListItem }) => threadListItem.remoteId ?? threadListItem.id);
  const page = findLivePage(messageId, ref);
  const pageKey = "key" in ref ? ref.key : (page?.id.pageKey ?? "");
  const view = useSyncExternalStore(
    page?.subscribe ?? (() => () => undefined),
    page?.view ?? (() => null),
    () => null,
  );
  const stopped = view ? view.state === "stopped" && view.ran : false;
  // After a reload only the mark tells that it was stopped.
  const marked = livePages.row({ chatId, messageId, pageKey })?.startMark && view?.state !== "running";
  const state = view?.state === "running" ? "running" : stopped || marked ? "stopped" : "notStarted";
  return <DetailRow label={title} value={view?.errors[0]?.text ?? t(`liveReplies.details.${state}`)} />;
}

/** Loads with the first sheet that needs it. */
export default function LiveDetails({ message }: { message: ThreadMessage }) {
  const t = useT();
  const aui = useAui();
  const blocks = useMemo(() => {
    const names = { drawing: t("liveReplies.names.drawing"), page: t("liveReplies.names.page") };
    return endedBlocks(message, aui.thread().getState().messages, names);
  }, [message, aui, t]);
  const allowed = liveMarkOf(message.metadata) === "pages" ? "drawingsAndPages" : "drawings";
  return (
    <DetailSection title={t("liveReplies.details.title")}>
      <DetailRow label={t("liveReplies.details.allowed")} value={t(`liveReplies.details.${allowed}`)} />
      {blocks.map((block, index) =>
        "page" in block ? (
          <PageRow key={index} messageId={message.id} {...block} />
        ) : (
          <DetailRow key={index} label={block.title} value={t(`liveReplies.details.${block.how}`)} />
        ),
      )}
    </DetailSection>
  );
}
