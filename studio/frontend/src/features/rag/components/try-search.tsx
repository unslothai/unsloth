// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { supportingSentence } from "@/components/assistant-ui/citation-refs";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { cn } from "@/lib/utils";
import { type FormEvent, useEffect, useRef, useState } from "react";
import { trySearch } from "../api/rag-api";
import type { TriedPassage, TriedSearch } from "../types/rag";
import { RagDocumentTrigger } from "./rag-document-trigger";

const percent = (value: number) => `${Math.round(value * 100)}%`;

/** One line on what chat would do with the question. */
export function searchSummary(
  found: TriedSearch,
  cutoff: number,
  autoRetrieve: string,
): string {
  if (found.results.length === 0) return "No passage matches this question.";
  if (autoRetrieve === "off") {
    return "Auto-retrieve is off in Chat, so the model only sees passages it searches for itself.";
  }
  const used = found.results.filter((passage) => passage.used).length;
  const passages = `${used} passage${used === 1 ? "" : "s"}`;
  if (found.clearsCutoff)
    return `Chat would read the ${passages} marked below.`;
  const best =
    found.bestMatch == null
      ? ""
      : ` The best is ${percent(found.bestMatch)} and the cut-off is ${percent(cutoff)}.`;
  if (used === 0) {
    return `No close match.${best} Chat would answer without these files.`;
  }
  return `No close match.${best} Chat would still read the ${passages} marked below, as this knowledge base is picked.`;
}

function PassageRow({
  passage,
  rank,
  query,
}: { passage: TriedPassage; rank: number; query: string }) {
  const [open, setOpen] = useState(false);
  const where = passage.page == null ? "" : ` · page ${passage.page}`;
  return (
    <li
      className={cn(
        "flex gap-2.5 px-3 py-2.5",
        !passage.used && "text-muted-foreground",
      )}
    >
      <span className="w-4 shrink-0 pt-px text-right text-xs tabular-nums text-muted-foreground">
        {rank}
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
          <RagDocumentTrigger
            documentId={passage.documentId}
            filename={passage.filename}
            page={passage.page ?? undefined}
            quote={supportingSentence(query, passage.text) ?? undefined}
          >
            <button
              type="button"
              aria-label={`Preview ${passage.filename}`}
              className="min-w-0 max-w-full truncate rounded-sm text-left text-sm font-medium underline-offset-2 hover:underline focus-visible:underline focus-visible:outline-none"
            >
              {passage.filename}
              {where}
            </button>
          </RagDocumentTrigger>
          {passage.used ? (
            <Badge variant="secondary" className="shrink-0">
              Used in chat
            </Badge>
          ) : null}
          <span
            className="ml-auto shrink-0 text-xs tabular-nums text-muted-foreground"
            title="How close the passage is in meaning, and whether it shares words with the question"
          >
            {[
              passage.meaning == null
                ? null
                : `${percent(passage.meaning)} match`,
              passage.keywords ? "shares words" : null,
            ]
              .filter(Boolean)
              .join(" · ")}
          </span>
        </div>
        <button
          type="button"
          aria-expanded={open}
          aria-label={open ? "Show less" : "Show the whole passage"}
          onClick={() => setOpen((value) => !value)}
          className={cn(
            "break-words rounded-sm text-left text-xs leading-relaxed focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
            open ? "whitespace-pre-wrap" : "line-clamp-3",
          )}
        >
          {passage.text.trim()}
        </button>
      </div>
    </li>
  );
}

/** Asks a knowledge base a question the way chat does, and shows which passages chat would read. */
export function TrySearch({ kbId }: { kbId: string }) {
  const topK = useChatRuntimeStore((s) => s.ragTopK);
  const mode = useChatRuntimeStore((s) => s.ragMode);
  const cutoff = useChatRuntimeStore((s) => s.ragAutoInjectMinScore);
  const autoRetrieve = useChatRuntimeStore((s) => s.ragAutoInject);
  const [query, setQuery] = useState("");
  const [asked, setAsked] = useState("");
  const [found, setFound] = useState<TriedSearch | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [searching, setSearching] = useState(false);
  const running = useRef<AbortController | null>(null);
  useEffect(() => () => running.current?.abort(), []);

  async function search(event: FormEvent) {
    event.preventDefault();
    const question = query.trim();
    if (!question) return;
    running.current?.abort();
    const controller = new AbortController();
    running.current = controller;
    setSearching(true);
    setError(null);
    try {
      const result = await trySearch(
        { kb_id: kbId },
        question,
        { chat_top_k: topK, min_score: cutoff, mode },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setAsked(question);
      setFound(result);
    } catch (cause) {
      if (controller.signal.aborted) return;
      setFound(null);
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (running.current === controller) setSearching(false);
    }
  }

  return (
    <div className="flex min-w-0 flex-col gap-3">
      <form className="flex gap-2" onSubmit={(event) => void search(event)}>
        <Input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Ask something you would ask in chat"
          aria-label="Question to try"
          maxLength={4000}
        />
        <Button type="submit" disabled={!query.trim() || searching}>
          {searching ? <Spinner /> : null}
          Search
        </Button>
      </form>
      {error ? (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      ) : found ? (
        <>
          <p aria-live="polite" className="text-sm">
            {searchSummary(found, cutoff, autoRetrieve)}
          </p>
          {found.results.length ? (
            <ol className="flex max-h-[45dvh] flex-col divide-y overflow-y-auto scroll-rounded rounded-xl border">
              {found.results.map((passage, i) => (
                <PassageRow
                  key={passage.chunkId}
                  passage={passage}
                  rank={i + 1}
                  query={asked}
                />
              ))}
            </ol>
          ) : null}
        </>
      ) : (
        <p className="rounded-xl border border-dashed px-4 py-6 text-center text-sm text-muted-foreground">
          See which passages a question finds before you use this knowledge base
          in chat. Uses your chat's retrieval settings.
        </p>
      )}
    </div>
  );
}
