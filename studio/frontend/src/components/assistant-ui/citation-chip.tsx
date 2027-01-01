// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import {
  HoverCard,
  HoverCardContent,
  HoverCardTrigger,
} from "@/components/ui/hover-card";
import { RagDocumentTrigger } from "@/features/rag";
import { FileGlyph } from "@/lib/file-icon";
import { useAui, useAuiState } from "@assistant-ui/react";
import { type ReactNode, createContext, useContext, useMemo } from "react";
import { type NumberedPassage, supportingSentence } from "./citation-refs";
import {
  type Citation,
  type MessageParts,
  citationLabel,
  citationsByNumber,
  isPassage,
  numberedCitations,
} from "./citation-utils";
import { memoOnArray } from "./message-derived";

export type MessageCitations = {
  numbers: number[];
  passages: NumberedPassage[];
  byNumber: ReadonlyMap<number, Citation>;
  bracketed?: boolean;
};

const OLD_REMINDER = "in square brackets, like [";

const CitationsContext = createContext<MessageCitations | null>(null);

const searchedPassages = memoOnArray((parts: MessageParts) =>
  parts
    .map((part, i) =>
      part.type === "tool-call" &&
      part.toolName === "search_knowledge_base" &&
      part.result != null
        ? i
        : "",
    )
    .join(""),
);

export function useMessageCitations(
  enabled: boolean,
  messageId: string,
): MessageCitations | null {
  const aui = useAui();
  const signature = useAuiState(({ message }) =>
    enabled ? searchedPassages(message.parts as MessageParts) : "",
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: another reply in this place has the same signature
  return useMemo(() => {
    if (!signature) return null;
    const parts = aui.message().getState().parts as MessageParts;
    const byNumber = citationsByNumber(numberedCitations(parts));
    if (byNumber.size === 0) return null;
    return {
      numbers: [...byNumber.keys()],
      passages: [...byNumber]
        .filter(([, citation]) => isPassage(citation))
        .map(([number, { text }]) => ({ number, text })),
      byNumber,
      bracketed: parts.some(
        ({ toolName, result }) =>
          toolName === "search_knowledge_base" &&
          typeof result === "string" &&
          result.includes(OLD_REMINDER),
      ),
    };
  }, [signature, messageId, aui]);
}

export function CitationsProvider({
  value,
  children,
}: {
  value: MessageCitations | null;
  children: ReactNode;
}) {
  return (
    <CitationsContext.Provider value={value}>
      {children}
    </CitationsContext.Provider>
  );
}

const CONTEXT_CHARS = 220;

function PassageExcerpt({
  text,
  sentence,
}: { text: string; sentence: string | null }) {
  const at = sentence ? text.indexOf(sentence) : -1;
  if (!sentence || at < 0) {
    return (
      <span className="line-clamp-8 whitespace-pre-wrap break-words">
        {text.trim()}
      </span>
    );
  }
  const from = Math.max(0, at - CONTEXT_CHARS);
  const end = at + sentence.length;
  const to = Math.min(text.length, end + CONTEXT_CHARS);
  return (
    <span className="whitespace-pre-wrap break-words">
      {from > 0 ? "…" : ""}
      {text.slice(from, at).trimStart()}
      <mark className="rounded-sm bg-primary/20 px-0.5 text-foreground">
        {sentence}
      </mark>
      {text.slice(end, to).trimEnd()}
      {to < text.length ? "…" : ""}
    </span>
  );
}

export function CitationRef({
  number,
  claim,
  children,
}: { number?: string; claim?: string; children?: ReactNode }) {
  const citation = useContext(CitationsContext)?.byNumber.get(Number(number));
  const sentence = useMemo(
    () => (citation && claim ? supportingSentence(claim, citation.text) : null),
    [citation, claim],
  );
  if (!citation) return <>{children}</>;
  const label = citationLabel(citation);
  const chip = (
    <button
      type="button"
      data-slot="citation-ref"
      aria-label={`Open passage ${number}: ${label}`}
      className="ml-0.5 inline-flex select-none h-4 min-w-4 -translate-y-px cursor-pointer items-center justify-center rounded-full bg-muted px-1 align-middle text-ui-10 font-medium tabular-nums leading-none text-muted-foreground transition-colors hover:bg-primary/15 hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
    >
      {number}
    </button>
  );
  return (
    <HoverCard openDelay={150} closeDelay={100}>
      <HoverCardTrigger asChild={true}>
        <span className="whitespace-nowrap">
          {citation.documentId ? (
            <RagDocumentTrigger
              documentId={citation.documentId}
              filename={citation.filename}
              page={citation.page ?? undefined}
              quote={sentence ?? undefined}
            >
              {chip}
            </RagDocumentTrigger>
          ) : (
            chip
          )}
        </span>
      </HoverCardTrigger>
      <HoverCardContent
        align="start"
        className="w-96 max-w-[calc(100vw-2rem)] p-3 text-xs"
      >
        <span className="mb-1.5 flex min-w-0 items-center gap-1.5 font-medium">
          <FileGlyph className="size-3 shrink-0" />
          <span className="truncate" title={label}>
            {label}
          </span>
        </span>
        <span className="block max-h-56 overflow-y-auto leading-relaxed text-muted-foreground">
          <PassageExcerpt text={citation.text} sentence={sentence} />
        </span>
      </HoverCardContent>
    </HoverCard>
  );
}
