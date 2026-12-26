// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import "@/i18n/en/surfaces";
import { MarkdownRendererBoundary } from "@/components/assistant-ui/markdown-block-boundary";
import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { useAuiState } from "@assistant-ui/react";
import { type ReactNode, Suspense, lazy, useCallback, useMemo, useState } from "react";
import { buildDrawingFixPrompt } from "../artifacts/canvas-console";
import type { LiveFence } from "../artifacts/html-fences";
import { type DrawingFault, readDrawing } from "./drawing-svg";
import { CodeWithNote, useCodeView } from "./live-actions";
import { LiveDrawing } from "./live-drawing";
import { liveSource } from "./live-fences";
import { liveNames } from "./live-names";
import { livePages, pageHash } from "./live-pages";
import { useLiveReply, useSavedPages } from "./live-reply";
import { liveTitle } from "./live-text";
import { useAddToMessageBox } from "./message-box";
import { savedPageKey } from "./python-page";

const LivePage = lazy(() => import("./live-page"));

type LiveBlockProps = {
  fence: LiveFence;
  writing: boolean;
  code: (source: string) => ReactNode;
  counted?: boolean;
};

function DrawingBlock({ fence, writing, code: codeOf, counted }: LiveBlockProps) {
  const t = useT();
  const code = codeOf(fence.source);
  const addToMessageBox = useAddToMessageBox();
  const { place, showCode, setShowCode } = useCodeView();
  const [choice, setChoice] = useState<"play" | "pause" | null>(null);
  const drawing = useMemo(() => (writing ? null : readDrawing(fence.source)), [writing, fence.source]);
  const [refused, setRefused] = useState<string | null>(null);
  const onUnreadable = useCallback(() => setRefused(fence.source), [fence.source]);
  const fault: DrawingFault | null =
    typeof drawing === "string" ? drawing : refused === fence.source ? "unreadable" : null;

  const title = liveTitle(fence, liveNames());
  if (fault || typeof drawing === "string") {
    const reason = fault ?? "unreadable";
    const fix = () => addToMessageBox(buildDrawingFixPrompt(title, reason));
    return (
      <CodeWithNote
        code={code}
        note={
          <>
            <span>{t(`liveReplies.${reason}`)}</span>
            <Button size="xs" title={t("settings.chat.artifacts.errorHint")} onClick={fix}>
              {t("settings.chat.artifacts.errorBannerAction")}
            </Button>
          </>
        }
      />
    );
  }
  return (
    <div
      ref={place}
      role="group"
      aria-label={title}
      tabIndex={-1}
      className="aui-live my-4 outline-none"
      data-chat-snippet={counted || showCode || fence.source.trim() === "" ? undefined : ""}
    >
      {showCode ? (
        <CodeWithNote
          code={code}
          note={
            <Button size="xs" onClick={() => setShowCode(false)}>
              {t("liveReplies.showDrawing")}
            </Button>
          }
        />
      ) : (
        <LiveDrawing
          fence={fence}
          drawing={drawing}
          choice={choice}
          onChoice={setChoice}
          onCode={() => setShowCode(true)}
          onUnreadable={onUnreadable}
        />
      )}
    </div>
  );
}

const CARD_HEIGHT = 74;

function PageSpace({ source }: { source: string }) {
  const { messageId = "", running = false } = useLiveReply() ?? {};
  const chatId = useAuiState(({ threadListItem }) => threadListItem.remoteId ?? threadListItem.id);
  const saved = useSavedPages(source);
  const pageKey = saved ? savedPageKey(saved[0]) : pageHash(source);
  const row = pageKey === null ? undefined : livePages.row({ chatId, messageId, pageKey });
  const height = running || row?.startMark ? null : row?.height;
  return (
    <div className="my-4">
      <div className="max-h-[75vh]" style={{ height: height ?? CARD_HEIGHT }} />
      {height != null && <div className="aui-live-below" />}
    </div>
  );
}

export function LiveBlock(props: LiveBlockProps) {
  const t = useT();
  const { cutOff } = useLiveReply() ?? {};
  if (!props.writing && cutOff === liveSource(props.fence.source)) {
    return <CodeWithNote note={t("liveReplies.endedEarly")} code={props.code(props.fence.source)} />;
  }
  return (
    <MarkdownRendererBoundary
      fallback={<CodeWithNote note={t("liveReplies.failed")} code={props.code(props.fence.source)} />}
    >
      {props.fence.kind === "page" ? (
        <Suspense fallback={<PageSpace source={props.fence.source} />}>
          <LivePage fence={props.fence} code={props.code} counted={props.counted} />
        </Suspense>
      ) : (
        <DrawingBlock {...props} />
      )}
    </MarkdownRendererBoundary>
  );
}
