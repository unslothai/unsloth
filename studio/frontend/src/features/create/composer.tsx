// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type ComponentProps,
  type ReactNode,
  type RefObject,
  createContext,
  useContext,
  useEffect,
  useRef,
} from "react";
import { createPortal } from "react-dom";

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
import { BulbIcon } from "@/lib/bulb-icon";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { Tick02Icon } from "@/lib/tick-icon";
import { watchComposerClearance } from "@/lib/toast-offset";
import { cn } from "@/lib/utils";

import "./create.css";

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
  "flex min-w-0 flex-1 items-center gap-1.5 overflow-x-auto [scrollbar-width:none] @max-[34rem]/composer:order-first @max-[34rem]/composer:-mx-2.5 @max-[34rem]/composer:basis-full @max-[34rem]/composer:px-2.5";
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
          className="grid size-8 shrink-0 place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
        >
          <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon" />
        </button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

/** The chips' place on the prompt bar's last row, which the open tool fills. */
export const ComposerChipsSlot = createContext<HTMLElement | null>(null);

export function ComposerExample({ onClick }: { onClick: () => void }) {
  return (
    <Button
      type="button"
      variant="ghost"
      title="Try an example"
      onClick={onClick}
      className={cn(COMPOSER_CHIP, "order-last")}
    >
      <BulbIcon className="size-4" />
      <span className="@max-[44rem]/composer:sr-only">Try an example</span>
    </Button>
  );
}

export function ComposerPrompt({
  pictures,
  hint,
  onExample,
  onClear,
  children,
}: {
  /** What the prompt works from, on a line above it. */
  pictures?: ReactNode;
  hint?: string;
  onExample?: () => void;
  onClear?: () => void;
  children: ReactNode;
}) {
  const slot = useContext(ComposerChipsSlot);
  return (
    <>
      {pictures}
      <div className="flex min-w-0 items-start gap-2 pl-1.5">
        <div className="min-w-0 flex-1">{children}</div>
        <div className="flex h-[calc(48px*var(--ui-space-scale,1))] shrink-0 items-center">
          {hint && (
            <span className="grid size-8 place-items-center">
              <InfoHint>{hint}</InfoHint>
            </span>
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
      {onExample &&
        slot &&
        createPortal(<ComposerExample onClick={onExample} />, slot)}
    </>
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
