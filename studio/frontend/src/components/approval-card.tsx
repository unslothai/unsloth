// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FenceTokenChunk } from "@/components/assistant-ui/code-fence-defer";
import { CopyBtn, DownloadBtn } from "@/components/assistant-ui/tool-code-cell";
import { useLineTokens } from "@/components/assistant-ui/use-line-tokens";
import { Button } from "@/components/ui/button";
import { ShortcutKbd } from "@/components/ui/shortcut-kbd";
import { type TranslationKey, useT } from "@/i18n";
import { MAX_HIGHLIGHT_CHARS } from "@/lib/markdown-plugins";
import { reviewInline, reviewText } from "@/lib/review-text";
import { cn } from "@/lib/utils";
import { ArrowTurnBackwardIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  Fragment,
  type ReactNode,
  type Ref,
  type RefObject,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";

/** Text from a model, page or server: set apart, so it can't read as our own words. */
export function ForeignText({ children, whole = false }: { children: string; whole?: boolean }) {
  return (
    <bdi
      data-slot="foreign-text"
      className="rounded-md bg-wash-8 px-1 py-0.5 font-mono text-[0.92em] font-medium whitespace-pre-wrap [box-decoration-break:clone] [overflow-wrap:anywhere]"
    >
      {whole ? reviewText(children) : reviewInline(children)}
    </bdi>
  );
}

/** Our sentence, with each {placeholder} filled by a foreign value in its own span. */
export function ApprovalSentence({
  id,
  values = {},
  own = {},
}: {
  id: TranslationKey;
  /** Our own words, shown as part of the sentence. */
  own?: Record<string, string>;
  /** `host` and `tool` are always shown whole. */
  values?: Record<string, string>;
}) {
  const t = useT();
  return t(id)
    .split(/(\{\w+\})/)
    .map((part, index) => {
      const name = /^\{(\w+)\}$/.exec(part)?.[1];
      const value = name === undefined ? undefined : values[name];
      const plain = (name === undefined ? undefined : own[name]) ?? part;
      return (
        // biome-ignore lint/suspicious/noArrayIndexKey: the split is stable for one sentence
        <Fragment key={index}>
          {value === undefined ? plain : <ForeignText whole={name === "host" || name === "tool"}>{value}</ForeignText>}
        </Fragment>
      );
    });
}

export function ApprovalCard({
  icon,
  context,
  aside,
  title,
  note,
  compact = false,
  cardRef,
  children,
  ...rest
}: {
  icon: ReactNode;
  context: ReactNode;
  aside?: ReactNode;
  title: ReactNode;
  note?: ReactNode;
  compact?: boolean;
  cardRef?: Ref<HTMLDivElement>;
  children: ReactNode;
  "data-replaces-details"?: boolean;
}) {
  const id = useId();
  return (
    <div
      ref={cardRef}
      role="group"
      aria-labelledby={`${id}-title`}
      data-slot="approval-card"
      className={cn(
        "flex w-full min-w-0 flex-col rounded-2xl border border-border bg-card text-card-foreground",
        compact ? "gap-2 p-3" : "mt-2 gap-2.5 p-4",
      )}
      {...rest}
    >
      <div className="flex items-start gap-2 text-ui-12p5 text-muted-foreground [&_svg]:mt-px [&_svg]:size-4 [&_svg]:shrink-0">
        {icon}
        <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{context}</span>
        {aside ? <span className="shrink-0 tabular-nums">{aside}</span> : null}
      </div>
      <div className="flex flex-col gap-1">
        {/* The run waits for this answer, so it is read out at once. */}
        <p
          id={`${id}-title`}
          role="alert"
          className={cn("font-semibold leading-snug", compact ? "text-ui-14" : "text-ui-15")}
        >
          {title}
        </p>
        {note ? <p className="text-ui-12p5 text-muted-foreground">{note}</p> : null}
      </div>
      {children}
    </div>
  );
}

/** `start` holds Always allow alone; the everyday answers sit at the end. */
export function ApprovalActions({ children }: { children: ReactNode }) {
  return <div className="mt-1 flex flex-wrap items-center gap-2">{children}</div>;
}

export function ApprovalWarning({ children, ...rest }: { children: ReactNode; "data-slot"?: string }) {
  return (
    <p className="text-ui-12p5 text-foreground/85 [overflow-wrap:anywhere]" {...rest}>
      {children}
    </p>
  );
}

const DIFF_TONE: Record<string, string> = {
  "+": "bg-emerald-500/10 text-emerald-800 dark:text-emerald-300",
  "-": "bg-red-500/10 text-red-800 dark:text-red-300",
};

/** A line whose tokens do not spell it exactly stays plain. */
function CodeLines({ text, language, sign }: { text: string; language: string | null; sign?: string }) {
  const tokens = useLineTokens(text, language);
  if (!tokens && sign === undefined) return text;
  return text.split("\n").map((line, index, lines) => {
    const colours = tokens?.[index];
    const shown =
      colours && colours.map((token) => token.content).join("") === line ? (
        <FenceTokenChunk tokens={colours} foreground={null} start={0} />
      ) : (
        line
      );
    return sign === undefined ? (
      // biome-ignore lint/suspicious/noArrayIndexKey: lines never move
      <Fragment key={index}>
        {shown}
        {index < lines.length - 1 ? "\n" : null}
      </Fragment>
    ) : (
      // biome-ignore lint/suspicious/noArrayIndexKey: lines never move
      <span key={index} className={cn("-mx-3 block min-h-[1lh] px-3", DIFF_TONE[sign])}>
        {sign ? `${sign} ` : null}
        {shown}
      </span>
    );
  });
}

/** Colours `text`, which must already be safe to show. */
export function ApprovalCode({ text, language, diff = false }: { text: string; language: string | null; diff?: boolean }) {
  const colour = text.length <= MAX_HIGHLIGHT_CHARS ? language : null;
  if (!diff) return <CodeLines text={text} language={colour} />;
  // Each side alone: a comment opened in the old text must not grey out the new.
  const runs: { sign: string; lines: string[] }[] = [];
  for (const line of text.split("\n")) {
    const sign = DIFF_TONE[line[0] ?? ""] ? line[0] : "";
    const code = sign ? line.slice(2) : line;
    const last = runs.at(-1);
    if (last?.sign === sign) last.lines.push(code);
    else runs.push({ sign, lines: [code] });
  }
  return runs.map(({ sign, lines }, index) => (
    // biome-ignore lint/suspicious/noArrayIndexKey: runs never move
    <CodeLines key={index} sign={sign} text={lines.join("\n")} language={sign ? colour : null} />
  ));
}

/** What will run, whole. Past the fold it says so; `onFolded` tells whether some is out of sight. */
export function ApprovalDetails({
  label,
  text,
  language = null,
  diff = false,
  downloadName,
  onFolded,
}: {
  label?: string;
  text: string;
  language?: string | null;
  diff?: boolean;
  /** For code: adds Copy and Download, which keep the original text. */
  downloadName?: string;
  onFolded?: (folded: boolean) => void;
}) {
  const t = useT();
  const box = useRef<HTMLPreElement>(null);
  const [open, setOpen] = useState(false);
  const [overflows, setOverflows] = useState(false);
  const shown = reviewText(text);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el || open) return;
    const measure = () => setOverflows(el.clientHeight === 0 || el.scrollHeight > el.clientHeight + 1);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [open, shown]);
  const folded = overflows && !open;
  useEffect(() => onFolded?.(folded), [folded, onFolded]);
  return (
    <div data-slot="approval-details" className="flex min-w-0 flex-col gap-1">
      {label ? <span className="text-ui-12 text-muted-foreground">{label}</span> : null}
      <div className="flex items-start overflow-hidden rounded-xl bg-wash-5">
        <pre
          ref={box}
          dir="ltr"
          className={cn(
            "min-w-0 flex-1 overflow-hidden whitespace-pre-wrap px-3 py-2 font-mono text-ui-12p5 leading-relaxed [overflow-wrap:anywhere]",
            !open && "max-h-44",
            folded && "mask-b-from-[calc(100%-3.5rem)]",
          )}
        >
          <ApprovalCode text={shown} language={language} diff={diff} />
        </pre>
        {downloadName ? (
          <div className="flex shrink-0 items-center gap-1 p-2 ps-0">
            <CopyBtn text={text} />
            <DownloadBtn code={text} name={downloadName} />
          </div>
        ) : null}
      </div>
      {overflows ? (
        <Button
          type="button"
          size="xs"
          variant="ghost"
          className="self-start text-foreground"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
        >
          {t(open ? "approvalCard.showLess" : "approvalCard.showAll")}
        </Button>
      ) : null}
    </div>
  );
}

/** Faint while the key would do nothing; never removed, so buttons stay put under the pointer. */
export function ApprovalKey({ label, live, filled = false }: { label: string | null; live: boolean; filled?: boolean }) {
  return label ? (
    <span aria-hidden={true} className={cn("-my-1 inline-flex transition-opacity", !live && "opacity-35")}>
      <ShortcutKbd className={cn("text-ui-11", filled && "bg-background/20 text-background/90")}>
        {/* The font draws this arrow off-centre. */}
        {label === "↩" ? <HugeiconsIcon icon={ArrowTurnBackwardIcon} strokeWidth={2} className="size-3" /> : label}
      </ShortcutKbd>
    </span>
  ) : null;
}

const subscribeFocus = (listener: () => void) => {
  document.addEventListener("focusin", listener);
  document.addEventListener("focusout", listener);
  return () => {
    document.removeEventListener("focusin", listener);
    document.removeEventListener("focusout", listener);
  };
};

const typing = () => {
  const el = document.activeElement as HTMLElement | null;
  return el?.tagName === "INPUT" || el?.tagName === "TEXTAREA" || Boolean(el?.isContentEditable);
};

export const useTypingInField = (): boolean => useSyncExternalStore(subscribeFocus, typing, () => true);

export const ARM_DELAY_MS = 800;
const ARM_LOOKS = 4;

const HIT_STEP_PX = 16;

/** The whole request, from its first line to the button. */
export function onScreen(card: HTMLElement | null): boolean {
  const button = card?.querySelector("[data-approve]");
  if (!card || !button || document.visibilityState !== "visible" || !document.hasFocus()) return false;
  const { left, top, width } = card.getBoundingClientRect();
  const { left: buttonLeft, top: buttonTop, width: buttonWidth, height } = button.getBoundingClientRect();
  const end = buttonTop + height / 2;
  // The ends are round, so the top and bottom edges are tested in the middle.
  for (const [x, y] of [[0.1, height / 2], [0.9, height / 2], [0.5, 1], [0.5, height / 2], [0.5, height - 1]]) {
    if (!button.contains(document.elementFromPoint(buttonLeft + buttonWidth * x, buttonTop + y))) return false;
  }
  // Hit tests from the first line to the button also catch what covers the card, such as a toast.
  for (let y = Math.min(top + HIT_STEP_PX, end); ; y = Math.min(y + HIT_STEP_PX, end)) {
    for (const x of [0.1, 0.5, 0.9]) {
      if (!card.contains(document.elementFromPoint(left + width * x, y))) return false;
    }
    if (y === end) return true;
  }
}

/** Approving by key needs the whole card to have been in view for a moment. `request` is null while no key may answer. */
export function useArmedApproval(
  card: RefObject<HTMLElement | null>,
  request: string | null,
): { armed: boolean; mayApprove: () => boolean } {
  const [armedFor, setArmedFor] = useState<string | null>(null);
  useEffect(() => {
    const el = card.current;
    if (request === null || !el) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let looks = 0;
    // No event tells when a toast or dialog covers the card, so look several times.
    const look = () => {
      looks = onScreen(card.current) ? looks + 1 : 0;
      if (looks > ARM_LOOKS) setArmedFor(request);
      else timer = setTimeout(look, ARM_DELAY_MS / ARM_LOOKS);
    };
    const rearm = () => {
      clearTimeout(timer);
      setArmedFor(null);
      looks = 0;
      look();
    };
    rearm();
    const seen = new IntersectionObserver(rearm, { threshold: [0, 1] });
    seen.observe(el);
    window.addEventListener("focus", rearm);
    document.addEventListener("visibilitychange", rearm);
    return () => {
      clearTimeout(timer);
      seen.disconnect();
      window.removeEventListener("focus", rearm);
      document.removeEventListener("visibilitychange", rearm);
      setArmedFor(null);
    };
  }, [card, request]);
  const armed = request !== null && armedFor === request;
  const mayApprove = useCallback(() => armed && onScreen(card.current), [armed, card]);
  return { armed, mayApprove };
}

const DOUBLE_PRESS_MS = 500;
const MODIFIERS = ["ctrlKey", "metaKey", "altKey", "shiftKey"] as const;

/** The key that denied must not go on to stop the reply while it is held or pressed twice. */
export function swallowKey(event: KeyboardEvent): void {
  if (!event.code) return;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const onDown = (next: KeyboardEvent) => {
    if (next.code !== event.code) return;
    // Without the shortcut's modifiers a new press is typing, and so are its repeats.
    if (!next.repeat && MODIFIERS.some((key) => next[key] !== event[key])) return stop();
    clearTimeout(timer);
    next.preventDefault();
    next.stopImmediatePropagation();
  };
  const stop = () => {
    clearTimeout(timer);
    window.removeEventListener("keydown", onDown, true);
    window.removeEventListener("keyup", onUp, true);
    window.removeEventListener("blur", stop);
  };
  const onUp = (next: KeyboardEvent) => {
    if (next.code !== event.code) return;
    clearTimeout(timer);
    timer = setTimeout(stop, DOUBLE_PRESS_MS);
  };
  window.addEventListener("keydown", onDown, true);
  window.addEventListener("keyup", onUp, true);
  window.addEventListener("blur", stop);
}
