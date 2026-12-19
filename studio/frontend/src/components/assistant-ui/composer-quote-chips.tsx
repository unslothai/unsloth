// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";

import {
  Cancel01Icon,
  Comment01Icon,
  Edit03Icon,
  MoreHorizontalIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type FC, useState } from "react";

import { CARD_EDGE, CARD_SURFACE } from "@/components/assistant-ui/attachment";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverAnchor,
  PopoverContent,
} from "@/components/ui/popover";
import {
  type QuoteParts,
  quoteChipLabel,
} from "@/features/chat/quotes/quote-prompt";
import {
  EMPTY_QUOTES,
  useSelectionQuotes,
} from "@/features/chat/quotes/selection-quotes-store";
import { useT } from "@/i18n";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";

const LIST_PANEL = "w-[min(30rem,calc(100vw-32px))] gap-0 p-1.5";

/** Annotations added with Add to chat, sent ahead of the typed prompt. */
export const ComposerQuoteChips: FC<{ threadKey: string }> = ({
  threadKey,
}) => {
  const t = useT();
  const quotes = useSelectionQuotes(
    (s) => s.byThread[threadKey] ?? EMPTY_QUOTES,
  );
  const [listOpen, setListOpen] = useState(false);
  if (quotes.length === 0) {
    // Or the list reopens on its own with the next Add to chat.
    if (listOpen) {
      setListOpen(false);
    }
    return null;
  }
  const store = () => useSelectionQuotes.getState();

  return (
    <Popover open={listOpen} onOpenChange={setListOpen}>
      <PopoverAnchor asChild={true}>
        <div className="aui-composer-quotes mb-[calc(0.5rem*var(--ui-space-scale,1))] flex w-full min-w-0 flex-row items-center gap-0.5 px-1.5 pb-1">
          <div className="flex min-w-0 flex-row items-center gap-2 overflow-hidden pt-1.5 pr-1.5">
            {/* Padded so the overflow clip leaves room for each chip's corner remove button. */}
            {quotes.map((quote) => (
              <div
                key={quote.id}
                className="group/quote-chip relative min-w-0 max-w-56 shrink-0"
              >
                {/* The sent annotations chip's look (AnnotationsAttachmentUI), one per passage. */}
                <button
                  type="button"
                  className={cn(
                    "inline-flex h-9 w-full items-center gap-1.5 rounded-full px-3.5 text-left text-sm transition-colors",
                    CARD_EDGE,
                    CARD_SURFACE,
                  )}
                  title={
                    quote.comment
                      ? `${quote.text}\n\n${quote.comment}`
                      : quote.text
                  }
                  onClick={() => setListOpen(true)}
                >
                  <HugeiconsIcon
                    icon={Comment01Icon}
                    strokeWidth={1.75}
                    className="size-4 shrink-0 text-muted-foreground"
                  />
                  <span className="truncate">{quoteChipLabel(quote.text)}</span>
                </button>
                {/* The attachment cards' remove button. */}
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  aria-label={t("chatComposer.quotes.remove")}
                  onClick={() => store().remove(threadKey, quote.id)}
                  className="absolute -top-1.5 -right-1.5 size-5 rounded-full bg-white p-0 opacity-0 shadow-sm ring-1 ring-black/15 transition-opacity hover:bg-white! focus-visible:opacity-100 group-hover/quote-chip:opacity-100 dark:bg-black dark:ring-white/20 dark:hover:bg-black! [@media(pointer:coarse)]:opacity-100 [&_svg]:text-black dark:[&_svg]:text-white"
                >
                  <HugeiconsIcon
                    icon={Cancel01Icon}
                    className="size-3 stroke-[2.5px]"
                  />
                </Button>
              </div>
            ))}
          </div>
          {/* Right after the last chip, not pinned to the composer edge. */}
          {quotes.length > 0 ? (
            <DropdownMenu>
              <DropdownMenuTrigger asChild={true}>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  aria-label={t("chatComposer.quotes.more")}
                  className="mt-1.5 size-9 shrink-0 rounded-full text-muted-foreground hover:text-foreground aria-expanded:text-foreground"
                >
                  <HugeiconsIcon
                    icon={MoreHorizontalIcon}
                    strokeWidth={1.75}
                    className="size-icon"
                  />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent
                side="top"
                align="end"
                className="w-auto min-w-40"
                // Focus returning to the trigger would count as outside the list and close it.
                onCloseAutoFocus={(event) => event.preventDefault()}
              >
                <DropdownMenuItem
                  // After the menu has closed, or its dismissal closes the list too.
                  onSelect={() => window.setTimeout(() => setListOpen(true), 0)}
                >
                  {t("chatComposer.quotes.viewAll")}
                </DropdownMenuItem>
                <DropdownMenuItem
                  variant="destructive"
                  onSelect={() => store().clear(threadKey)}
                >
                  {t("chatComposer.quotes.removeAll")}
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          ) : null}
        </div>
      </PopoverAnchor>
      <PopoverContent
        side="top"
        align="start"
        sideOffset={6}
        className={LIST_PANEL}
        onOpenAutoFocus={(event) => event.preventDefault()}
        onFocusOutside={(event) => event.preventDefault()}
      >
        <AnnotationList
          annotations={quotes}
          onComment={(index, comment) => {
            const quote = quotes[index];
            if (quote) {
              store().setComment(threadKey, quote.id, comment);
            }
          }}
          onRemove={(index) => {
            const quote = quotes[index];
            if (quote) {
              store().remove(threadKey, quote.id);
            }
          }}
        />
        <div className="mt-1 flex justify-end border-border/60 border-t pt-1.5">
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => {
              setListOpen(false);
              store().clear(threadKey);
            }}
          >
            {t("chatComposer.quotes.removeAll")}
          </Button>
        </div>
      </PopoverContent>
    </Popover>
  );
};

/** Numbered "Selected text / User comment" rows; editable when handlers are given. */
const AnnotationList: FC<{
  annotations: readonly QuoteParts[];
  onComment?: (index: number, comment: string) => void;
  onRemove?: (index: number) => void;
}> = ({ annotations, onComment, onRemove }) => (
  <ol className="flex max-h-96 flex-col divide-y divide-border/60 overflow-y-auto">
    {annotations.map((annotation, index) => (
      <AnnotationRow
        // biome-ignore lint/suspicious/noArrayIndexKey: only a sent list, which never changes, falls back to the index.
        key={"id" in annotation ? String(annotation.id) : index}
        index={index}
        annotation={annotation}
        onComment={onComment}
        onRemove={onRemove}
      />
    ))}
  </ol>
);

const AnnotationRow: FC<{
  index: number;
  annotation: QuoteParts;
  onComment?: (index: number, comment: string) => void;
  onRemove?: (index: number) => void;
}> = ({ index, annotation, onComment, onRemove }) => {
  const t = useT();
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(annotation.comment);
  const save = () => {
    onComment?.(index, draft);
    setEditing(false);
  };
  const label = "text-muted-foreground text-sm";

  return (
    <li className="flex gap-3 px-3 py-3">
      <span className={cn(label, "tabular-nums")}>{index + 1}.</span>
      <div className="flex min-w-0 flex-1 flex-col gap-1 text-sm">
        <span className={label}>{t("chatComposer.quotes.selectedText")}</span>
        <span className="line-clamp-4 whitespace-pre-wrap break-words">
          {annotation.text}
        </span>
        {editing ? (
          <Input
            // biome-ignore lint/a11y/noAutofocus: opened by the edit button to change this comment.
            autoFocus={true}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onBlur={save}
            onKeyDown={(event) => {
              if (event.nativeEvent.isComposing) {
                return;
              }
              if (event.key === "Enter") {
                event.preventDefault();
                save();
              } else if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                setDraft(annotation.comment);
                setEditing(false);
              }
            }}
            placeholder={t("chatComposer.quotes.commentPlaceholder")}
            aria-label={t("chatComposer.quotes.commentPlaceholder")}
            className="mt-1.5"
          />
        ) : annotation.comment ? (
          <>
            <span className={cn(label, "mt-2")}>
              {t("chatComposer.quotes.userComment")}
            </span>
            <span className="whitespace-pre-wrap break-words">
              {annotation.comment}
            </span>
          </>
        ) : null}
      </div>
      {onComment && onRemove ? (
        <div className="flex shrink-0 items-start gap-0.5">
          <TooltipIconButton
            type="button"
            tooltip={t("chatComposer.quotes.editComment")}
            className="size-7 p-1 text-muted-foreground"
            onClick={() => {
              setDraft(annotation.comment);
              setEditing(true);
            }}
          >
            <HugeiconsIcon
              icon={Edit03Icon}
              strokeWidth={1.75}
              className="size-icon"
            />
          </TooltipIconButton>
          <TooltipIconButton
            type="button"
            tooltip={t("chatComposer.quotes.remove")}
            className="size-7 p-1 text-muted-foreground hover:!text-destructive"
            onClick={() => onRemove(index)}
          >
            <HugeiconsIcon
              icon={TrashIcon}
              strokeWidth={1.75}
              className="size-icon"
            />
          </TooltipIconButton>
        </div>
      ) : null}
    </li>
  );
};
