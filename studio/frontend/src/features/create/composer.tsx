// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ImageAdd01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { ArrowUpIcon } from "lucide-react";
import {
  type ComponentProps,
  type MouseEvent,
  type ReactNode,
  type RefObject,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import "@/i18n/en/surfaces";
import { WritingSizeIcon } from "@/components/assistant-ui/writing-size-icon";
import { ClearCornerCards } from "@/components/clear-corner-cards";
import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import {
  Popover,
  PopoverAnchor,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import type { PromptKind } from "@/features/chat/api/prompts-api";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";

import { useCreateView } from "./create-store";
import { SavePromptButton } from "./save-prompt";
import "./create.css";

export const COMPOSER_CARD =
  "create-composer unsloth-composer-surface @container/composer";
export const COMPOSER_INPUT =
  "create-prompt peer block min-h-[calc(42px*var(--ui-space-scale,1))] w-full resize-none overflow-y-auto rounded-none border-0 bg-transparent px-1.5 pt-[calc(5px*var(--ui-space-scale,1))] pb-[calc(11px*var(--ui-space-scale,1))] text-ui-16 font-[450] leading-[1.6] shadow-none md:text-ui-15 outline-none placeholder:text-muted-foreground/80 focus-visible:border-0 focus-visible:ring-0 field-sizing-content focus:!bg-transparent dark:bg-transparent dark:focus:!bg-transparent";
export const COMPOSER_ROW =
  "flex min-w-0 items-center justify-end gap-1.5 pt-2 @max-[44rem]/composer:grid @max-[44rem]/composer:grid-cols-[minmax(0,max-content)_minmax(auto,1fr)_auto] @max-[25rem]/composer:gap-x-1";
export const COMPOSER_RUN =
  "flex shrink-0 items-center gap-1.5 @max-[44rem]/composer:col-start-3 @max-[25rem]/composer:gap-1";
export const PHONE_HIDDEN = "@max-[30rem]/composer:hidden";
export const NARROW_HIDDEN = "@max-[44rem]/composer:hidden";
export const RUN_AWAY = cn(PHONE_HIDDEN, "@max-[44rem]/composer:col-start-2 @max-[44rem]/composer:justify-self-end");
export const COMPOSER_CHIPS =
  "create-chips flex min-w-0 flex-auto items-center gap-1.5 overflow-x-auto [scrollbar-width:none]!";
export const COMPOSER_CHIP =
  "h-[calc(34px*var(--ui-space-scale,1))] shrink-0 gap-1.5 rounded-full border-0 bg-wash-5 px-3 text-ui-13 font-medium text-foreground/85 hover:bg-wash-10 hover:text-foreground aria-expanded:bg-wash-10 aria-expanded:text-foreground dark:hover:bg-wash-10";
export const COMPOSER_STOP =
  "h-9 shrink-0 gap-1.5 rounded-full border-0 bg-wash-8 px-3 py-0 text-ui-13 font-medium text-foreground @max-[25rem]/composer:px-2 hover:bg-wash-10 dark:hover:bg-wash-10";
export const COMPOSER_ESTIMATE =
  "shrink-0 whitespace-nowrap pl-1 pr-0.5 text-ui-12 tabular-nums text-muted-foreground @max-[44rem]/composer:hidden";
export const COMPOSER_NOTE =
  "line-clamp-2 min-w-36 max-w-60 shrink-[99999] px-1 text-right text-ui-12 leading-snug tabular-nums text-muted-foreground @max-[44rem]/composer:order-last @max-[44rem]/composer:col-span-full @max-[44rem]/composer:min-w-0 @max-[44rem]/composer:max-w-none";

export function promptBox(
  from: HTMLElement | null,
): HTMLTextAreaElement | null {
  const boxes = from
    ?.closest(".create-composer")
    ?.querySelectorAll<HTMLTextAreaElement>("textarea:not(:disabled)");
  if (!boxes) return null;
  return (
    [...boxes].find((box) => box.dataset.typeToActivate === "prompt") ??
    boxes[boxes.length - 1] ??
    null
  );
}

export function keepPlace(event: MouseEvent<HTMLElement>) {
  if (event.detail === 0) promptBox(event.currentTarget)?.focus();
}

export function keepQueuePlace(event: MouseEvent<HTMLElement>) {
  const pressed = (event.target as Element).closest("button");
  if (event.detail !== 0 || !pressed) return;
  const row = pressed.closest("li");
  if (row && pressed.nextElementSibling) return;
  const next = row?.nextElementSibling ?? row?.previousElementSibling;
  const prompt = pressed
    .closest(".create-dock")
    ?.querySelector<HTMLElement>(".create-composer textarea");
  (next?.querySelector<HTMLElement>("button:last-of-type") ?? promptBox(prompt ?? null))?.focus();
}

export function RunArrow({
  label,
  hint = label,
  disabled,
  onClick,
  ...button
}: Omit<ComponentProps<typeof TooltipIconButton>, "tooltip" | "children"> & {
  label: string;
  hint?: string;
}) {
  const dictating = useCreateView((s) => s.dictating);
  return (
    <TooltipIconButton
      type="button"
      variant="primary"
      size="icon"
      side="top"
      tooltip={hint}
      aria-label={label}
      disabled={disabled || dictating}
      onClick={(event) => {
        keepPlace(event);
        onClick?.(event);
      }}
      className="aui-composer-send size-9 shrink-0 rounded-full"
      {...button}
    >
      <ArrowUpIcon className="unsloth-send-icon aui-composer-send-icon size-[calc(21px*var(--ui-space-scale,1))] stroke-2" />
    </TooltipIconButton>
  );
}

export function ComposerModel({
  choosing,
  filled = choosing,
  loading = false,
  className,
  children,
}: { choosing: boolean; filled?: boolean; loading?: boolean; className?: string; children: ReactNode }) {
  return (
    <div
      className={cn(
        "flex min-w-14 items-center gap-1.5 @max-[44rem]/composer:max-w-full @max-[44rem]/composer:justify-self-end",
        className,
        choosing
          ? "order-1 shrink-0 @max-[44rem]/composer:col-start-3"
          : "shrink-[999] @max-[44rem]/composer:col-start-2",
        !filled && "-mr-1.5 @max-[30rem]/composer:mr-0",
        loading && "@max-[44rem]/composer:mr-0 @max-[44rem]/composer:-col-end-1",
      )}
    >
      {children}
    </div>
  );
}

const SECOND_CLICK = 300;

export function ComposerPrompt({
  pictures,
  hint,
  save,
  children,
}: {
  pictures?: ReactNode;
  hint?: string;
  save?: { text: string; kind: PromptKind };
  children: ReactNode;
}) {
  const t = useT();
  const text = save?.text ?? "";
  const typed = Boolean(text.trim());
  const frame = useRef<HTMLDivElement>(null);
  // "rest" shows two lines, "writing" four; "tall" is asked for. All of them lie over the page.
  const [size, setSize] = useState<"rest" | "writing" | "tall">("rest");
  const [long, setLong] = useState(false);
  const tall = size === "tall";
  const field = () => frame.current?.querySelector("textarea") ?? null;
  // A press keeps the box still, also between two clicks, or what it points at moves away under it.
  const pressed = useRef(false);
  const next = useRef<"rest" | "writing" | null>(null);
  const rest = () => {
    next.current = null;
    setSize("rest");
    const box = field();
    if (box) box.scrollTop = 0;
  };
  const settle = () => {
    if (pressed.current || !next.current) return;
    if (next.current === "rest") return rest();
    next.current = null;
    setSize((now) => (now === "rest" ? "writing" : now));
  };
  const write = (event: { target: EventTarget }) => {
    if (event.target !== field()) return;
    next.current = "writing";
    settle();
  };
  // biome-ignore lint/correctness/useExhaustiveDependencies: settle reads refs only
  useEffect(() => {
    let timer: number | undefined;
    const press = () => {
      window.clearTimeout(timer);
      pressed.current = true;
    };
    const release = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        pressed.current = false;
        settle();
      }, SECOND_CLICK);
    };
    window.addEventListener("pointerdown", press, true);
    window.addEventListener("pointerup", release, true);
    window.addEventListener("pointercancel", release, true);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("pointerdown", press, true);
      window.removeEventListener("pointerup", release, true);
      window.removeEventListener("pointercancel", release, true);
    };
  }, []);
  // biome-ignore lint/correctness/useExhaustiveDependencies: measured again as the text changes
  useLayoutEffect(() => {
    const box = field();
    if (!box) return;
    const style = getComputedStyle(box);
    const pad = Number.parseFloat(style.paddingTop) + Number.parseFloat(style.paddingBottom);
    setLong(box.scrollHeight - pad > Number.parseFloat(style.lineHeight) * 2.5);
  }, [text]);
  const runs = useCreateView((s) => s.runs.image + s.runs.video);
  const seenRuns = useRef(runs);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a run gives the picture its room back
  useEffect(() => {
    if (seenRuns.current === runs) return;
    seenRuns.current = runs;
    rest();
  }, [runs]);
  return (
    <>
      {pictures}
      <div
        ref={frame}
        data-prompt-size={size}
        className="flex min-w-0 items-start gap-2 pl-1.5"
        onFocus={write}
        onPointerDown={write}
        onInput={write}
        onBlur={(event) => {
          // Another window in front is not a click elsewhere on the page.
          if (event.currentTarget.contains(event.relatedTarget) || !document.hasFocus()) return;
          next.current = "rest";
          settle();
        }}
        onKeyDown={(event) => {
          if (event.key.startsWith("Arrow")) write(event);
          if (event.key !== "Escape" || !tall || event.defaultPrevented) return;
          event.preventDefault();
          event.stopPropagation();
          setSize("writing");
        }}
      >
        <div className="relative min-w-0 flex-1">{children}</div>
        {(hint || typed || tall) && (
          <span
            // Keeps the prompt's focus, or the box shrinks away under the press.
            onMouseDown={(event) => event.preventDefault()}
            className={cn(
              "flex h-[calc(36px*var(--ui-space-scale,1))] shrink-0 items-center",
              !(hint || long || tall) && "@max-[30rem]/composer:hidden",
            )}
          >
            {hint && (
              <span className="grid w-8 place-items-center">
                <InfoHint>{hint}</InfoHint>
              </span>
            )}
            {(long || tall) && (
              <TooltipIconButton
                type="button"
                tooltip={t(tall ? "chatComposer.collapse" : "chatComposer.expand")}
                aria-expanded={tall}
                className="-mt-1 size-8 rounded-full bg-transparent text-muted-foreground hover:bg-transparent hover:text-foreground dark:hover:bg-transparent aria-expanded:bg-transparent"
                onClick={() => {
                  setSize(tall ? "writing" : "tall");
                  field()?.focus();
                }}
              >
                <WritingSizeIcon expanded={tall} />
              </TooltipIconButton>
            )}
            {save && typed && (
              <SavePromptButton
                {...save}
                className="create-pop -mt-1 @max-[30rem]/composer:hidden"
              />
            )}
          </span>
        )}
      </div>
    </>
  );
}

export function ComposerSlot({
  before,
  after,
  onClick,
}: { before: string; after?: string; onClick: () => void }) {
  return (
    <div className="create-rise pointer-events-none invisible absolute inset-x-0 top-0 flex h-[calc(36px*var(--ui-space-scale,1))] min-w-0 items-center gap-1.5 overflow-hidden whitespace-nowrap px-1.5 text-ui-16 text-muted-foreground/80 md:text-ui-15 peer-placeholder-shown:visible">
      <span className="min-w-0 truncate">{before}</span>
      <button
        type="button"
        onClick={onClick}
        className="pointer-events-auto inline-flex h-[calc(30px*var(--ui-space-scale,1))] shrink-0 items-center gap-1.5 rounded-lg border border-dashed border-muted-foreground/50 px-2 text-ui-14 text-foreground/85 outline-none transition-colors hover:border-muted-foreground hover:bg-wash-5 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
      >
        <HugeiconsIcon
          icon={ImageAdd01Icon}
          strokeWidth={1.75}
          className="size-4"
        />
        add picture
      </button>
      {after && <span className="truncate">{after}</span>}
    </div>
  );
}

export function ComposerPopover({
  button,
  className,
  children,
  ...props
}: ComponentProps<typeof PopoverContent> & {
  button: RefObject<HTMLElement | null>;
}) {
  const spot = useRef({
    get contextElement() {
      return button.current?.closest(".create-composer") ?? undefined;
    },
    getBoundingClientRect: () => {
      const own = button.current?.getBoundingClientRect() ?? new DOMRect();
      const bar =
        button.current?.closest(".create-composer")?.getBoundingClientRect() ??
        own;
      const across = window.innerWidth < 640 ? bar : own;
      return new DOMRect(across.x, bar.y, across.width, bar.height);
    },
  });
  return (
    <>
      <PopoverAnchor virtualRef={spot} />
      <PopoverContent
        side="top"
        align="start"
        sideOffset={8}
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          (event.currentTarget as HTMLElement | null)?.focus();
        }}
        className={cn(
          "create-popover flex w-80 flex-col gap-4 rounded-xl p-4 max-sm:w-(--radix-popover-trigger-width) max-sm:max-w-none",
          EVEN_LABELS,
          className,
        )}
        {...props}
      >
        {children}
        <ClearCornerCards of=".create-popover" />
      </PopoverContent>
    </>
  );
}

export function ComposerChip({
  icon,
  label,
  children,
  popover,
  open,
  onOpenChange,
  className,
  attention = false,
  dataTour,
  short,
}: {
  icon: ReactNode;
  label: string;
  children: ReactNode;
  popover: ReactNode;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  className?: string;
  attention?: boolean;
  dataTour?: string;
  short?: "icon" | "icon-narrow" | "text-narrow";
}) {
  const button = useRef<HTMLButtonElement>(null);
  return (
    <Popover open={open} onOpenChange={onOpenChange}>
      <PopoverTrigger asChild={true}>
        <Button
          ref={button}
          type="button"
          variant="ghost"
          aria-label={label}
          title={label}
          data-tour={dataTour}
          data-short={short}
          className={cn(
            COMPOSER_CHIP,
            attention && "ring-1 ring-inset ring-control-accent/60",
          )}
        >
          {icon}
          <span className="max-w-44 truncate tabular-nums">{children}</span>
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            className="size-3.5 text-muted-foreground"
          />
        </Button>
      </PopoverTrigger>
      <ComposerPopover button={button} className={className}>
        {popover}
      </ComposerPopover>
    </Popover>
  );
}

export const EVEN_LABELS =
  "[&_.text-xs.font-medium.text-muted-foreground]:text-ui-13 [&_.text-xs.font-medium.text-muted-foreground]:text-nav-fg";

export const COMPOSER_QUEUE =
  "create-rise unsloth-composer-surface overflow-hidden !pt-0 text-ui-13 beside:max-lg:tool-rail:self-end beside:max-lg:tool-rail:w-[calc(100%-68px*var(--ui-space-scale,1))]!";

const RING = 2 * Math.PI * 8;

export function StopRing({
  progress,
  square = true,
}: { progress: number | null; square?: boolean }) {
  return (
    <span
      className="relative grid size-5 place-items-center"
      aria-hidden="true"
    >
      <svg
        viewBox="0 0 20 20"
        className="!m-0 absolute inset-0 size-5 -rotate-90"
      >
        <title>Progress</title>
        <circle
          cx="10"
          cy="10"
          r="8"
          fill="none"
          strokeWidth="2.25"
          className="stroke-current opacity-20"
        />
        <circle
          cx="10"
          cy="10"
          r="8"
          fill="none"
          strokeWidth="2.25"
          strokeLinecap="round"
          strokeDasharray={RING}
          strokeDashoffset={RING * (1 - (progress ?? 0.25))}
          className={cn(
            "stroke-control-accent transition-[stroke-dashoffset] duration-300",
            progress === null && "create-ring-spin",
          )}
        />
      </svg>
      {square && <span className="size-1.5 rounded-[2px] bg-current" />}
    </span>
  );
}
