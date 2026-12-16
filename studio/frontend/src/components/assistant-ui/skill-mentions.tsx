// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The composers take @ mentions in the + menu (plus-menu-skills.tsx); this picker serves plain textareas.
import "@/i18n/en/surfaces";
import {
  type SkillRecord,
  refreshSkillsCatalog,
  useSkillsCatalog,
} from "@/features/chat";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { Scroll01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type KeyboardEvent,
  type MutableRefObject,
  type RefObject,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  type MentionToken,
  mentionTokenAt,
  mentionableSkills,
  rankMentionSkills,
  replaceMentionToken,
} from "./skill-mention-token";

// cap results because each root can contain 1,000 skills.
const MAX_MENTION_RESULTS = 50;

type MentionRange = MentionToken | null;

export function useTextareaSkillMentions({
  text,
  setText,
  inputRef,
  composingRef,
  enabled: mentionsEnabled,
  only = null,
  placement = "above",
}: {
  text: string;
  setText: (text: string) => void;
  inputRef: RefObject<HTMLTextAreaElement | null>;
  composingRef: MutableRefObject<boolean>;
  enabled: boolean;
  only?: readonly string[] | null;
  placement?: "above" | "below";
}) {
  const t = useT();
  const { skills } = useSkillsCatalog();
  const [range, setRange] = useState<MentionRange>(null);
  const listboxId = useId();
  const [highlighted, setHighlighted] = useState(0);
  const onlyKey = only ? only.join("\n") : null;
  const results = useMemo(() => {
    if (!range || !mentionsEnabled) return [];
    const allowed = onlyKey === null ? null : new Set(onlyKey.split("\n"));
    return rankMentionSkills(
      mentionableSkills(skills).filter((skill) => !allowed || allowed.has(skill.name)),
      range.query,
      MAX_MENTION_RESULTS,
    );
  }, [mentionsEnabled, onlyKey, range, skills]);

  const open = range !== null && results.length > 0;
  const activeOptionId = open
    ? `${listboxId}-option-${highlighted}`
    : undefined;
  useEffect(() => {
    if (
      !mentionsEnabled ||
      (range &&
        (text.length < range.end ||
          !text.slice(range.start, range.end).startsWith("@")))
    ) {
      setRange(null);
    }
  }, [mentionsEnabled, range, text]);

  const resultsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!range) return;
    resultsRef.current
      ?.querySelector<HTMLElement>(`[data-mention-index="${highlighted}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [highlighted, range]);

  const update = useCallback(
    (nextText: string, caret: number) => {
      if (composingRef.current) {
        setRange(null);
        return;
      }
      const next = mentionTokenAt(nextText, caret);
      // A fresh @ re-reads the folders, so a skill written since page load is offered.
      if (next?.query === "") refreshSkillsCatalog();
      setRange(next);
      setHighlighted(0);
    },
    [composingRef],
  );

  const insert = useCallback(
    (skill: SkillRecord) => {
      if (!range) return;
      const directive = `@${skill.name}`;
      const next = replaceMentionToken(text, range, directive);
      setText(next.text);
      setRange(null);
      requestAnimationFrame(() => {
        inputRef.current?.focus();
        inputRef.current?.setSelectionRange(next.caret, next.caret);
      });
    },
    [inputRef, range, setText, text],
  );

  const onKeyDown = useCallback(
    (event: KeyboardEvent<HTMLTextAreaElement>): boolean => {
      if (!range || composingRef.current || results.length === 0) return false;
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        const direction = event.key === "ArrowDown" ? 1 : -1;
        setHighlighted(
          (index) => (index + direction + results.length) % results.length,
        );
        return true;
      }
      if ((event.key === "Enter" && !event.shiftKey) || event.key === "Tab") {
        event.preventDefault();
        insert(results[highlighted] ?? results[0]);
        return true;
      }
      if (event.key === "Escape") {
        event.preventDefault();
        setRange(null);
        return true;
      }
      return false;
    },
    [composingRef, highlighted, insert, range, results],
  );

  const popover = open ? (
    <div className={cn("dropdown-surface animate-in fade-in-0 zoom-in-95 absolute left-3 z-40", placement === "above" ? "bottom-[calc(100%+8px)]" : "top-[calc(100%+8px)] origin-top-left", "w-[min(360px,calc(100%-24px))] overflow-hidden rounded-lg border border-border/60 bg-popover p-1 text-popover-foreground shadow-border duration-100")}>
      <div className="px-2 py-1.5 text-xs font-medium text-muted-foreground">
        {t("skills.mentions")}
      </div>
      <div
        ref={resultsRef}
        id={listboxId}
        role="listbox"
        aria-label={t("skills.mentions")}
        className="max-h-64 overflow-y-auto"
      >
        {results.map((skill, index) => (
          <button
            key={`${skill.source}:${skill.name}`}
            type="button"
            id={`${listboxId}-option-${index}`}
            role="option"
            aria-selected={index === highlighted}
            tabIndex={-1}
            data-mention-index={index}
            data-highlighted={index === highlighted}
            className="flex w-full items-start gap-2.5 rounded-md px-3 py-2 text-left outline-none transition-colors hover:bg-accent hover:text-accent-foreground data-[highlighted=true]:bg-accent data-[highlighted=true]:text-accent-foreground"
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => insert(skill)}
            onMouseEnter={() => setHighlighted(index)}
          >
            <HugeiconsIcon
              icon={Scroll01Icon}
              strokeWidth={1.75}
              className="mt-0.5 size-4 shrink-0 text-primary"
            />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-medium">
                {skill.name}
              </span>
              <span className="line-clamp-2 max-h-8 overflow-hidden break-words text-xs leading-4 text-muted-foreground">
                {skill.description}
              </span>
            </span>
          </button>
        ))}
      </div>
    </div>
  ) : null;

  return {
    update,
    onKeyDown,
    popover,
    close: () => setRange(null),
    inputProps: {
      role: "combobox" as const,
      "aria-autocomplete": "list" as const,
      "aria-expanded": open,
      "aria-controls": open ? listboxId : undefined,
      "aria-activedescendant": activeOptionId,
    },
  };
}
