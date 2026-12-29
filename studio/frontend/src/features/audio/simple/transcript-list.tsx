// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ClosedCaptionIcon,
  Delete02Icon,
  MoreHorizontalIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactNode } from "react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";
import { formatSeconds } from "../components/waveform-peaks";
import { transcriptTitle } from "../transcript/transcript-document";
import type { TranscriptRecord } from "../transcript-stream";
import { dayOf } from "./clip-list";
import { ANY_WAY, IconTile, LIST_HEAD, ROW, RowEnd, SOFT, SmallButton } from "./look";

export function SimpleTranscripts({
  records,
  query,
  loading,
  archived,
  byDay,
  onClear,
  onMore,
  onOpen,
  menuOf,
  held,
}: {
  records: readonly TranscriptRecord[];
  query: string;
  loading: boolean;
  archived: boolean;
  byDay: boolean;
  onClear: (() => void) | null;
  onMore: (() => void) | null;
  onOpen: (record: TranscriptRecord) => void;
  menuOf: (record: TranscriptRecord) => ReactNode;
  held: string | null;
}) {
  const heads = byDay
    ? records.map(({ created_at }) => dayOf(new Date(created_at).getTime()))
    : [];
  const more = onClear && (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <SmallButton icon={MoreHorizontalIcon} label="More for your transcripts" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="create-menu w-52">
        <DropdownMenuItem variant="destructive" onSelect={() => setTimeout(onClear)}>
          <HugeiconsIcon icon={Delete02Icon} />
          Delete all
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
  return (
    <section id="simple-list" aria-label="Transcripts" className="grid min-w-0 scroll-mt-8 content-start gap-1">
      <div className="relative">
        <h2 className={LIST_HEAD}>
          {archived ? "Archived" : (heads[0] ?? "Your transcripts")}
        </h2>
        {more && <span className="absolute -top-2.5 right-2.5">{more}</span>}
      </div>
      <ul className="grid min-w-0 gap-0.5">
        {records.map((record, i) => (
          <li key={record.id} className="contents">
            {!archived && i > 0 && heads[i] !== heads[i - 1] && (
              <p className={cn(LIST_HEAD, "pt-3")}>
                {heads[i]}
              </p>
            )}
            <div className={ROW}>
              <button
                type="button"
                onClick={() => onOpen(record)}
                aria-label={`Open ${transcriptTitle(record.title)}`}
                className="absolute inset-0 cursor-pointer rounded-[20px] outline-none focus-visible:ring-2 focus-visible:ring-ring"
              />
              <IconTile icon={ClosedCaptionIcon} seed={record.id} size={44} />
              <span className="pointer-events-none grid min-w-0 flex-1 gap-0.5">
                <span dir="auto" className={cn(ANY_WAY, "truncate text-ui-15 font-medium")}>
                  {transcriptTitle(record.title)}
                </span>
                <span dir="auto" className={cn(ANY_WAY, "truncate text-ui-13 text-muted-foreground")}>
                  {record.text.slice(0, 200) || "No words"}
                </span>
              </span>
              <RowEnd
                held={held === record.id}
                says={[
                  (record.speakers?.length ?? 0) > 1 &&
                    `${record.speakers?.length} speakers`,
                  record.duration && formatSeconds(record.duration),
                ]
                  .filter(Boolean)
                  .join(" · ")}
              >
                {menuOf(record)}
              </RowEnd>
            </div>
          </li>
        ))}
      </ul>
      {records.length === 0 && !loading && (
        <p className="px-2.5 py-6 text-ui-14 text-muted-foreground [overflow-wrap:anywhere]">
          {query.trim() ? `Nobody says “${query.trim()}”.` : archived
              ? "Nothing archived."
              : "All your transcripts are archived."}
        </p>
      )}
      {onMore && (
        <button
          type="button"
          disabled={loading}
          onClick={onMore}
          className={cn(SOFT, "mt-2 justify-self-center")}
        >
          {loading ? "Loading" : "Show more"}
        </button>
      )}
    </section>
  );
}
