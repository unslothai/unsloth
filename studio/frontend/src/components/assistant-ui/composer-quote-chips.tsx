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
import { type FC, useLayoutEffect, useRef, useState } from "react";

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
import { isImeKey } from "@/lib/ime-key";

const LIST_PANEL = "w-[min(30rem,calc(100vw-32px))] gap-0 p-1.5";
const CHIP =
  "inline-flex h-9 w-full items-center gap-1.5 rounded-full px-3.5 text-left text-sm transition-colors";
const CHIP_GAP = 8;
// The more button, the row's gap before it, and the chip strip's end padding.
const MORE_RESERVE = 36 + 2 + 8;

const ChipFace: FC<{ text: string }> = ({ text }) => (
  <>
    <HugeiconsIcon
      icon={Comment01Icon}
      strokeWidth={1.75}
      className="size-4 shrink-0 text-muted-foreground"
    />
    <span className="truncate">{quoteChipLabel(text)}</span>
  </>
);

export const ComposerQuoteChips: FC<{ threadKey: string }> = ({
  threadKey,
}) => {
  const t = useT();
  const quotes = useSelectionQuotes(
    (s) => s.byThread[threadKey] ?? EMPTY_QUOTES,
  );
  const [listOpen, setListOpen] = useState(false);
  const rowRef = useRef<HTMLDivElement>(null);
  const measureRef = useRef<HTMLDivElement>(null);
  const [shown, setShown] = useState(quotes.length);
  // Chips that do not fit fold into a "+N" button, measured from an invisible copy of the row.
  // biome-ignore lint/correctness/useExhaustiveDependencies: re-measure when the chips change.
  useLayoutEffect(() => {
    const row = rowRef.current;
    const measure = measureRef.current;
    if (!row || !measure) {
      return;
    }
    const fit = () => {
      const style = getComputedStyle(row);
      const room =
        row.clientWidth -
        Number.parseFloat(style.paddingLeft) -
        Number.parseFloat(style.paddingRight) -
        MORE_RESERVE;
      let used = 0;
      let count = 0;
      for (const chip of measure.children) {
        used += (count ? CHIP_GAP : 0) + (chip as HTMLElement).offsetWidth;
        if (used > room) {
          break;
        }
        count += 1;
      }
      setShown(Math.max(1, count));
    };
    fit();
    const observer = new ResizeObserver(fit);
    observer.observe(row);
    return () => observer.disconnect();
  }, [quotes]);
  if (quotes.length === 0) {
    if (listOpen) {
      setListOpen(false);
    }
    return null;
  }
  const store = () => useSelectionQuotes.getState();

  return (
    <Popover open={listOpen} onOpenChange={setListOpen}>
      <PopoverAnchor asChild={true}>
        <div
          ref={rowRef}
          className="aui-composer-quotes relative mb-[calc(0.5rem*var(--ui-space-scale,1))] flex w-full min-w-0 flex-row items-center gap-0.5 px-1.5 pb-1"
        >
          <div
            ref={measureRef}
            aria-hidden={true}
            className="pointer-events-none invisible absolute top-0 left-0 flex gap-2"
          >
            {quotes.map((quote) => (
              <span
                key={quote.id}
                className={cn(
                  CHIP,
                  "w-auto max-w-56 border border-transparent",
                )}
              >
                <ChipFace text={quote.text} />
              </span>
            ))}
          </div>
          <div className="flex min-w-0 flex-row items-center gap-2 overflow-hidden pt-2 pr-2">
            {quotes.slice(0, shown).map((quote) => (
              <div
                key={quote.id}
                className="group/quote-chip relative min-w-0 max-w-56 shrink-0"
              >
                <button
                  type="button"
                  className={cn(CHIP, CARD_EDGE, CARD_SURFACE)}
                  title={
                    quote.comment
                      ? `${quote.text}\n\n${quote.comment}`
                      : quote.text
                  }
                  onClick={() => setListOpen(true)}
                >
                  <ChipFace text={quote.text} />
                </button>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  aria-label={t("chatComposer.quotes.remove")}
                  onClick={() => store().remove(threadKey, quote.id)}
                  className="absolute -top-0.5 -right-0.5 size-3.5 min-h-0 min-w-0 rounded-full border-0 bg-background p-0 text-muted-foreground opacity-0 shadow-[0_1px_3px_rgba(0,0,0,0.18)] ring-1 ring-border transition-opacity hover:bg-background! hover:text-foreground focus-visible:opacity-100 group-hover/quote-chip:opacity-100 [@media(pointer:coarse)]:opacity-100"
                >
                  <HugeiconsIcon
                    icon={Cancel01Icon}
                    strokeWidth={2.5}
                    className="size-2"
                  />
                </Button>
              </div>
            ))}
          </div>
          {quotes.length > 0 ? (
            <DropdownMenu>
              <DropdownMenuTrigger asChild={true}>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  aria-label={t("chatComposer.quotes.more")}
                  className={cn(
                    "mt-2 h-9 shrink-0 rounded-full text-muted-foreground hover:text-foreground aria-expanded:text-foreground",
                    // A count is a filled pill that widens past one digit; the dots stay a ghost circle.
                    quotes.length > shown
                      ? "w-auto min-w-9 bg-muted px-2 text-sm tabular-nums hover:bg-accent aria-expanded:bg-accent dark:hover:bg-accent"
                      : "w-9 p-0",
                  )}
                >
                  {quotes.length > shown ? (
                    `+${quotes.length - shown}`
                  ) : (
                    <HugeiconsIcon
                      icon={MoreHorizontalIcon}
                      strokeWidth={1.75}
                      className="size-icon"
                    />
                  )}
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent
                side="top"
                align="end"
                className="w-auto min-w-40"
                onCloseAutoFocus={(event) => event.preventDefault()}
              >
                <DropdownMenuItem
                  // After the menu closes, or its dismissal closes the list too.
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

const AnnotationList: FC<{
  annotations: readonly QuoteParts[];
  onComment?: (index: number, comment: string) => void;
  onRemove?: (index: number) => void;
}> = ({ annotations, onComment, onRemove }) => (
  <ol className="flex max-h-96 flex-col divide-y divide-border/60 overflow-y-auto">
    {annotations.map((annotation, index) => (
      <AnnotationRow
        // biome-ignore lint/suspicious/noArrayIndexKey: ids are used when present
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
            // biome-ignore lint/a11y/noAutofocus: opened by the edit button
            autoFocus={true}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onBlur={save}
            onKeyDown={(event) => {
              if (isImeKey(event.nativeEvent)) {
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
