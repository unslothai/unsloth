// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Cancel01Icon,
  DiceFaces03Icon,
  SlidersHorizontalIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type ComponentProps,
  type ReactNode,
  type RefObject,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
} from "react";

import { SegmentedPill } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import {
  Popover,
  PopoverAnchor,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { watchComposerClearance } from "@/lib/toast-offset";
import { cn } from "@/lib/utils";

import "./create.css";
import { useCreateView } from "./create-store";

export const COMPOSER_CARD =
  "create-composer @container/composer flex w-full flex-col rounded-[28px] p-2.5 backdrop-blur-2xl";
export const COMPOSER_INPUT =
  "block max-h-[min(16rem,34dvh)] min-h-12 w-full resize-none overflow-y-auto rounded-none border-0 bg-transparent px-1.5 py-[calc(11px*var(--ui-space-scale,1))] text-ui-16 leading-[1.6] shadow-none md:text-ui-16 outline-none placeholder:text-muted-foreground/80 focus-visible:border-0 focus-visible:ring-0 field-sizing-content focus:!bg-transparent dark:bg-transparent dark:focus:!bg-transparent";
// On a phone the chips take a line of their own above the buttons.
export const COMPOSER_ROW =
  "flex min-w-0 items-center justify-end gap-1.5 pt-2 @max-[44rem]/composer:flex-wrap @max-[34rem]/composer:gap-y-2";
export const COMPOSER_RUN =
  "flex shrink-0 items-center gap-1.5 @max-[34rem]/composer:flex-1";
export const COMPOSER_CHIPS =
  "flex min-w-0 flex-auto items-center gap-1.5 overflow-x-auto [scrollbar-width:none] @max-[34rem]/composer:order-first @max-[34rem]/composer:-mx-2.5 @max-[34rem]/composer:basis-full @max-[34rem]/composer:px-2.5";
export const COMPOSER_CHIP =
  "h-[calc(34px*var(--ui-space-scale,1))] shrink-0 gap-1.5 rounded-full border-0 bg-wash-5 px-3 text-ui-13 font-medium text-foreground/85 hover:bg-wash-10 hover:text-foreground aria-expanded:bg-wash-10 aria-expanded:text-foreground dark:hover:bg-wash-10";
export const COMPOSER_GO =
  "h-[calc(38px*var(--ui-space-scale,1))] min-w-28 shrink-0 @max-[34rem]/composer:flex-1 gap-2 rounded-full px-5 py-0 text-ui-14 font-semibold bg-control-accent text-control-accent-foreground transition-[background-color,opacity,transform] hover:bg-control-accent/85 active:scale-[0.97] disabled:bg-control-accent/25 disabled:text-foreground/45 disabled:opacity-100 motion-reduce:active:scale-100";
export const COMPOSER_CHOOSE =
  "h-[calc(38px*var(--ui-space-scale,1))] shrink-0 @max-[34rem]/composer:flex-1 gap-2 rounded-full bg-foreground px-5 py-0 text-ui-14 font-semibold text-background transition-[opacity,transform] hover:bg-foreground hover:opacity-90 active:scale-[0.97] motion-reduce:active:scale-100";
export const COMPOSER_STOP =
  "h-[calc(38px*var(--ui-space-scale,1))] shrink-0 gap-2 rounded-full border-0 bg-wash-8 px-4 py-0 text-ui-13 font-medium text-foreground hover:bg-wash-10 dark:hover:bg-wash-10";
export const COMPOSER_NOTE =
  "line-clamp-2 min-w-0 max-w-80 shrink-[999] px-1 text-right text-ui-12 leading-snug tabular-nums text-muted-foreground @max-[44rem]/composer:order-last @max-[44rem]/composer:max-w-none @max-[44rem]/composer:basis-full @max-[34rem]/composer:order-none @max-[34rem]/composer:px-3 @max-[34rem]/composer:text-left";

export interface CreateTool {
  id: string;
  label: string;
  icon: IconSvgElement;
  /** Why it cannot run now; the button stays visible, greyed, and says so. */
  blocked?: string;
}

export function ComposerTools({
  label,
  dataTour,
  tools,
  value,
  onPick,
  fix,
}: {
  label: string;
  dataTour?: string;
  tools: readonly CreateTool[];
  value: string | null;
  onPick: (id: string) => void;
  fix?: { label: string; onClick: () => void };
}) {
  const group = useId();
  const ref = useRef<HTMLDivElement>(null);
  const fade = () => {
    const el = ref.current;
    if (!el) return;
    const end = el.scrollWidth - el.clientWidth - el.scrollLeft;
    el.style.setProperty("--fade-start", el.scrollLeft > 1 ? "28px" : "0px");
    el.style.setProperty("--fade-end", end > 1 ? "28px" : "0px");
  };
  // biome-ignore lint/correctness/useExhaustiveDependencies: the open tool scrolls into sight when it changes
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const show = () => {
      const on = el.querySelector<HTMLElement>("[aria-pressed=true]");
      if (on && el.scrollWidth > el.clientWidth)
        el.scrollLeft = on.offsetLeft - (el.clientWidth - on.offsetWidth) / 2;
      fade();
    };
    show();
    const observer = new ResizeObserver(show);
    observer.observe(el);
    return () => observer.disconnect();
  }, [value]);
  return (
    <div
      ref={ref}
      role="toolbar"
      aria-label={label}
      data-tour={dataTour}
      onScroll={fade}
      className="create-tools relative isolate mb-2 flex shrink-0 items-center gap-0.5 overflow-x-auto"
    >
      {tools.map((tool) => {
        const on = value === tool.id;
        return (
          <button
            key={tool.id}
            type="button"
            aria-pressed={on}
            aria-disabled={tool.blocked ? true : undefined}
            title={tool.blocked}
            onClick={() =>
              tool.blocked
                ? toast.info(tool.blocked, { id: "create-tool", action: fix })
                : onPick(tool.id)
            }
            className={cn(
              "relative flex h-[calc(32px*var(--ui-space-scale,1))] shrink-0 items-center gap-1.5 rounded-full px-3 text-ui-13 font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
              on
                ? "text-foreground"
                : "text-muted-foreground hover:text-foreground",
              tool.blocked && "opacity-45 hover:text-muted-foreground",
            )}
          >
            {on && (
              <SegmentedPill
                group={`${group}-tools`}
                className="!bg-wash-8 !shadow-none"
              />
            )}
            <HugeiconsIcon
              icon={tool.icon}
              strokeWidth={1.75}
              className="size-4 shrink-0"
            />
            {tool.label}
          </button>
        );
      })}
    </div>
  );
}

function PromptButton({
  label,
  icon,
  onClick,
}: { label: string; icon: IconSvgElement; onClick: () => void }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={onClick}
          className={COMPOSER_PROMPT_BUTTON}
        >
          <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon" />
        </button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

export const COMPOSER_PROMPT_BUTTON =
  "grid size-8 shrink-0 place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring aria-expanded:bg-wash-8 aria-expanded:text-foreground";

export function ComposerPrompt({
  slots,
  hint,
  onExample,
  onClear,
  extra,
  children,
}: {
  slots?: ReactNode;
  hint?: string;
  onExample?: () => void;
  onClear?: () => void;
  extra?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="flex min-w-0 items-start gap-2 pl-1.5 has-[>ul]:pl-0">
      {slots}
      <div className="min-w-0 flex-1">{children}</div>
      <div className="flex h-[calc(48px*var(--ui-space-scale,1))] shrink-0 items-center">
        {hint && (
          <span className="grid size-8 place-items-center">
            <InfoHint>{hint}</InfoHint>
          </span>
        )}
        {extra}
        {onExample && (
          <PromptButton
            label="Try an example"
            icon={DiceFaces03Icon}
            onClick={onExample}
          />
        )}
        {onClear && (
          <PromptButton
            label="Clear the prompt"
            icon={Cancel01Icon}
            onClick={onClear}
          />
        )}
      </div>
    </div>
  );
}

/** Moves the app's corner cards, such as an update, above the popover it sits in. */
function ClearCornerCards() {
  const ref = useRef<HTMLSpanElement>(null);
  const uiSpaceScale = useUiSpaceScale();
  useEffect(() => {
    const popover = ref.current?.closest<HTMLElement>(".create-popover");
    return popover
      ? watchComposerClearance(popover, uiSpaceScale, true)
      : undefined;
  }, [uiSpaceScale]);
  return <span ref={ref} hidden={true} />;
}

/** Opens over the whole bar, level with its button, so it never hides what it changes. */
export function ComposerPopover({
  button,
  className,
  children,
  ...props
}: ComponentProps<typeof PopoverContent> & {
  button: RefObject<HTMLElement | null>;
}) {
  const spot = useRef({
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
        // Focusing the first field would open its hint.
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          (event.currentTarget as HTMLElement | null)?.focus();
        }}
        className={cn(
          "create-popover flex w-80 flex-col gap-4 rounded-3xl p-4 max-sm:w-(--radix-popover-trigger-width) max-sm:max-w-none",
          EVEN_LABELS,
          className,
        )}
        {...props}
      >
        {children}
        <ClearCornerCards />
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

export function ComposerSelect({
  id,
  icon,
  label,
  value,
  onChange,
  options,
  disabled,
}: {
  id?: string;
  icon: ReactNode;
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: readonly { value: string; label: string }[];
  disabled?: boolean;
}) {
  return (
    <Select value={value} onValueChange={onChange} disabled={disabled}>
      <SelectTrigger
        id={id}
        aria-label={label}
        title={label}
        className={cn(
          COMPOSER_CHIP,
          "!w-auto max-w-52 !bg-wash-5 shadow-none hover:!bg-wash-10 data-[size=default]:h-[calc(34px*var(--ui-space-scale,1))]",
        )}
      >
        {icon}
        <SelectValue />
      </SelectTrigger>
      <SelectContent side="top" align="start">
        {options.map((option) => (
          <SelectItem key={option.value} value={option.value}>
            {option.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

export function ComposerToggle({
  icon,
  label,
  title,
  on,
  onChange,
  disabled,
  id,
}: {
  icon: ReactNode;
  label: string;
  title?: string;
  on: boolean;
  onChange: (on: boolean) => void;
  disabled?: boolean;
  id?: string;
}) {
  return (
    <Button
      id={id}
      type="button"
      role="switch"
      variant="ghost"
      aria-checked={on}
      disabled={disabled}
      title={title}
      onClick={() => onChange(!on)}
      className={cn(
        COMPOSER_CHIP,
        on &&
          "bg-control-accent/15 text-foreground hover:bg-control-accent/25 dark:hover:bg-control-accent/25",
      )}
    >
      {on ? (
        <HugeiconsIcon
          icon={Tick02Icon}
          strokeWidth={2.25}
          className="size-4 text-control-accent"
        />
      ) : (
        icon
      )}
      {label}
    </Button>
  );
}

/** Fields come from several features; here every label reads like the sliders'. */
export const EVEN_LABELS =
  "[&_.text-xs.font-medium.text-muted-foreground]:text-ui-13 [&_.text-xs.font-medium.text-muted-foreground]:text-nav-fg";

export function SettingsToggle() {
  const open = useCreateView((s) => s.panelOpen);
  const setOpen = useCreateView((s) => s.setPanelOpen);
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={open ? "Hide settings" : "All settings"}
          aria-pressed={open}
          onClick={() => setOpen(!open)}
          className={cn(
            COMPOSER_PROMPT_BUTTON,
            "size-[calc(38px*var(--ui-space-scale,1))] aria-pressed:bg-wash-8 aria-pressed:text-foreground",
          )}
        >
          <HugeiconsIcon
            icon={SlidersHorizontalIcon}
            strokeWidth={1.75}
            className="size-icon"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent>{open ? "Hide settings" : "All settings"}</TooltipContent>
    </Tooltip>
  );
}

export const COMPOSER_QUEUE =
  "create-rise create-composer w-full overflow-hidden rounded-[28px] px-2.5 pb-2.5 text-ui-13 backdrop-blur-2xl";

const RING = 2 * Math.PI * 8;

/** How far the run is, around a stop square. Turns while there is nothing to count. */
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
