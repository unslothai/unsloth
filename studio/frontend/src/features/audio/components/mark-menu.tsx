// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type KeyboardEvent,
  type RefObject,
  useEffect,
  useId,
  useState,
} from "react";
import { createPortal } from "react-dom";

import { cn } from "@/lib/utils";
import {
  type MarkGroup,
  type SpeechMark,
  findMarks,
  openMark,
  placeMark,
  speechMarks,
} from "../speech-marks";

const GROUPS: readonly MarkGroup[] = ["Feelings", "Sounds", "Delivery"];

export type MarkMenu = ReturnType<typeof useMarkMenu>;

export function useMarkMenu({
  family,
  text,
  setText,
  box,
}: {
  family: string | null | undefined;
  text: string;
  setText: (text: string) => void;
  box: RefObject<HTMLTextAreaElement | null>;
}) {
  const all = speechMarks(family);
  const id = useId();
  const [open, setOpen] = useState<{
    from: number;
    query: string;
    asked?: boolean;
  } | null>(null);
  const [at, setAt] = useState(0);
  const found = open ? findMarks(all, open.query) : [];
  const shown = open !== null && found.length > 0;
  useEffect(() => {
    if (!shown) return;
    const moved = ({ target }: Event) => {
      if (target !== box.current && (target as Node).contains(box.current))
        setOpen(null);
    };
    window.addEventListener("scroll", moved, true);
    return () => window.removeEventListener("scroll", moved, true);
  }, [shown, box]);
  const read = () => {
    const element = box.current;
    if (all.length === 0 || !element) return;
    if (open?.asked && open.from === element.selectionStart) return;
    const next = openMark(element.value, element.selectionStart);
    setOpen(next);
    setAt(0);
  };
  const pick = (mark: SpeechMark) => {
    const element = box.current;
    if (!element) return;
    const caret = element.selectionStart;
    const next = placeMark(text, open?.from ?? caret, caret, mark);
    setText(next.text);
    setOpen(null);
    requestAnimationFrame(() => {
      element.focus();
      element.setSelectionRange(next.caret, next.caret);
    });
  };
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (!open || found.length === 0) return;
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (step) {
      event.preventDefault();
      setAt((now) => (now + step + found.length) % found.length);
    } else if (
      (event.key === "Enter" || event.key === "Tab") &&
      !event.metaKey &&
      !event.ctrlKey
    ) {
      event.preventDefault();
      pick(found[at]);
    } else if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      setOpen(null);
    }
  };
  const card = box.current
    ?.closest(".create-composer")
    ?.getBoundingClientRect();
  const above = (card?.top ?? 0) - 72;
  const below = window.innerHeight - (card?.bottom ?? 0) - 20;
  const menu =
    shown && card
      ? createPortal(
          <div
            id={id}
            role="listbox"
            aria-label="Moods and sounds"
            className="hover-scrollbar fixed z-50 w-64 overflow-y-auto rounded-[20px] bg-popover p-1.5 text-popover-foreground shadow-lg ring-1 ring-border/60"
            style={{
              left: card.left + 12,
              ...(above > below
                ? { bottom: window.innerHeight - card.top + 8 }
                : { top: card.bottom + 8 }),
              maxHeight: Math.min(320, Math.max(above, below)),
            }}
          >
            {GROUPS.map((group) => {
              const here = found.filter((mark) => mark.group === group);
              return here.length === 0 ? null : (
                <div key={group} role="group" aria-label={group}>
                  <p className="px-3 pb-1 pt-2 text-ui-12 text-muted-foreground">
                    {group}
                  </p>
                  {here.map((mark) => {
                    const index = found.indexOf(mark);
                    return (
                      <button
                        key={mark.insert}
                        id={`${id}-${index}`}
                        type="button"
                        tabIndex={-1}
                        role="option"
                        aria-selected={index === at}
                        ref={(row) => {
                          if (index === at)
                            row?.scrollIntoView({ block: "nearest" });
                        }}
                        onPointerDown={(event) => event.preventDefault()}
                        onPointerEnter={() => setAt(index)}
                        onClick={() => pick(mark)}
                        className={cn(
                          "block w-full cursor-pointer rounded-xl px-3 py-1.5 text-left text-ui-14",
                          index === at && "bg-wash-8",
                        )}
                      >
                        {mark.label}
                      </button>
                    );
                  })}
                </div>
              );
            })}
          </div>,
          document.body,
        )
      : null;
  return {
    menu,
    toggle:
      all.length === 0
        ? null
        : () => {
            const element = box.current;
            if (!element) return;
            element.focus();
            setOpen(
              open
                ? null
                : { from: element.selectionStart, query: "", asked: true },
            );
            setAt(0);
          },
    field: {
      onKeyDown,
      onSelect: read,
      onBlur: () => setOpen(null),
      "aria-controls": shown ? id : undefined,
      "aria-activedescendant": shown ? `${id}-${at}` : undefined,
    },
  };
}
