// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon } from "@hugeicons/react";
import { type RefObject, useEffect, useRef, useState } from "react";

import {
  StudioDictationAdapter,
  isStudioDictationAvailable,
  notifyStudioDictationUnavailable,
} from "@/features/chat/adapters/studio-dictation-adapter";
import { useT } from "@/i18n";
import { MicIcon } from "@/lib/mic-icon";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

export type Box = { left: number; top: number; width: number; height: number };

export function Mark({
  box,
  label,
  number,
  onOpen,
  outline = true,
  compact = false,
  edge = Number.POSITIVE_INFINITY,
  onPaper = false,
}: {
  box: Box;
  label: string;
  number: number;
  onOpen?: () => void;
  /** Off: only the numbered bubble, at the box's top right. */
  outline?: boolean;
  /** A smaller bubble, for marks over chat text. */
  compact?: boolean;
  /** Width of the view: a box running past it keeps its number in sight. */
  edge?: number;
  /** On a page or picture that stays light in the dark theme. */
  onPaper?: boolean;
}) {
  const pinLeft = box.left < edge ? Math.min(box.left + box.width - 14, Math.max(box.left, edge - 44)) : box.left + box.width - 14;
  return (
    <>
      {outline ? (
        <div
          className={cn(
            "absolute animate-in rounded-md border-[1.5px] border-dashed border-wash-60 bg-wash-5 fade-in-0 duration-150",
            onPaper && "dark:border-primary dark:bg-primary/10",
          )}
          style={box}
        />
      ) : null}
      <button
        type="button"
        data-annotate-ui=""
        aria-label={label}
        title={label}
        onClick={onOpen}
        disabled={!onOpen}
        className={cn(
          "pointer-events-auto absolute flex animate-in cursor-pointer items-center justify-center rounded-full rounded-bl-[4px] bg-primary font-semibold tabular-nums text-primary-foreground shadow-md ring-2 ring-background transition-transform fade-in-0 zoom-in-50 duration-150 hover:scale-110 disabled:cursor-default",
          compact ? "size-6 text-ui-11" : "size-8 text-ui-13",
        )}
        style={
          compact
            ? { left: box.left + box.width - 10, top: box.top - 14 }
            : { left: pinLeft, top: box.top - 18 }
        }
      >
        {number}
      </button>
    </>
  );
}

// Deep shadow and faint rim so it stands out on dark pages.
export const SURFACE =
  "border border-border bg-background text-foreground shadow-[0_8px_28px_-6px_rgba(0,0,0,0.18)] dark:border-white/10 dark:bg-neutral-800 dark:text-white dark:shadow-[0_12px_40px_-4px_rgba(0,0,0,0.85),0_4px_12px_-2px_rgba(0,0,0,0.6)]";

function useCommentDictation(draft: string, onDraft: (value: string) => void) {
  const t = useT();
  const session = useRef<ReturnType<StudioDictationAdapter["listen"]> | null>(
    null,
  );
  const [listening, setListening] = useState(false);
  useEffect(() => () => session.current?.cancel(), []);
  const start = () => {
    if (!isStudioDictationAvailable()) {
      notifyStudioDictationUnavailable();
      return;
    }
    let base = draft;
    const joined = (text: string) =>
      base && text && !base.endsWith(" ") ? `${base} ${text}` : base + text;
    try {
      const next = new StudioDictationAdapter({ chatId: null }).listen();
      session.current = next;
      setListening(true);
      next.onSpeech((result) => {
        if (session.current !== next) return;
        const text = joined(result.transcript);
        if (result.isFinal !== false) base = text;
        onDraft(text);
      });
      const end = () => {
        if (session.current !== next) return;
        session.current = null;
        setListening(false);
      };
      next.onSpeechEnd(end);
      next.onEnd?.(end);
    } catch (error) {
      session.current = null;
      setListening(false);
      toast.error(t("browser.annotate.dictateFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    }
  };
  const stop = () => void session.current?.stop();
  return { listening, toggle: () => (listening ? stop() : start()) };
}

export function CommentForm({
  inputRef,
  box,
  layer,
  draft,
  onDraft,
  onSave,
  placeholder,
}: {
  placeholder?: string;
  inputRef: RefObject<HTMLInputElement | null>;
  box: Box;
  layer: { width: number; height: number };
  draft: string;
  onDraft: (value: string) => void;
  onSave: () => void;
}) {
  const t = useT();
  const dictation = useCommentDictation(draft, onDraft);
  const width = Math.min(448, Math.max(240, layer.width - 24));
  const top =
    box.top + box.height + 8 + 48 > layer.height
      ? Math.max(8, box.top - 56)
      : box.top + box.height + 8;
  const left = Math.min(
    Math.max(12, box.left + box.width - width),
    layer.width - width - 12,
  );
  const micLabel = t(
    dictation.listening
      ? "browser.annotate.stopDictating"
      : "browser.annotate.dictate",
  );
  // The tick replaces the microphone unless it is listening, so dictation can always be stopped.
  const canSave = Boolean(draft.trim()) && !dictation.listening;
  return (
    <form
      data-annotate-ui=""
      data-annotate-chrome=""
      data-native-cover=""
      onSubmit={(event) => {
        event.preventDefault();
        onSave();
      }}
      className={cn(
        "pointer-events-auto absolute flex h-12 animate-in items-center gap-2 rounded-full pr-1.5 pl-5 fade-in-0 zoom-in-95 duration-150",
        SURFACE,
      )}
      style={{ top, left, width }}
    >
      <input
        ref={inputRef}
        value={draft}
        onChange={(event) => onDraft(event.target.value)}
        placeholder={placeholder ?? t("browser.annotate.placeholder")}
        aria-label={placeholder ?? t("browser.annotate.placeholder")}
        className="min-w-0 flex-1 bg-transparent text-ui-15 outline-none placeholder:text-muted-foreground dark:placeholder:text-neutral-400"
      />
      {canSave ? (
        <button
          type="submit"
          aria-label={t("browser.annotate.save")}
          title={t("browser.annotate.save")}
          className="flex size-9 shrink-0 animate-in cursor-pointer items-center justify-center rounded-full bg-action text-background transition-opacity fade-in-0 zoom-in-75 duration-150 hover:opacity-90"
        >
          <HugeiconsIcon
            icon={Tick02Icon}
            strokeWidth={2}
            className="size-4.5"
          />
        </button>
      ) : (
        <button
          type="button"
          aria-label={micLabel}
          title={micLabel}
          aria-pressed={dictation.listening}
          onClick={() => {
            dictation.toggle();
            inputRef.current?.focus();
          }}
          className={cn(
            "flex size-9 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground dark:text-neutral-300 dark:hover:bg-neutral-700 dark:hover:text-white",
            dictation.listening &&
              "animate-pulse bg-primary text-primary-foreground hover:bg-primary hover:text-primary-foreground dark:bg-primary dark:text-primary-foreground dark:hover:bg-primary dark:hover:text-primary-foreground",
          )}
        >
          <MicIcon className="size-4.5" />
        </button>
      )}
    </form>
  );
}
