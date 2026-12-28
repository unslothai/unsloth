// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Download01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ComponentProps,
  type ReactNode,
  type Ref,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";

import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { StopIcon } from "@/lib/media-control-icons";
import { cn } from "@/lib/utils";
import { RunArrow } from "@/features/create";
import { DictateButton } from "@/features/create/dictate-button";
import type { GenerateBlocker } from "../generate-blocker";
import { type GettingReady, modelLabel } from "../records/getting-ready";
import { CARD, LINK, POPUP, POPUP_ROOM, SOFT } from "./look";
import { ClosePopup, popupFocus } from "./popup-list";
import { useEdgeFade } from "./use-edge-fade";
import { useKeepsFocus } from "./use-keeps-focus";

export interface Asked {
  here: boolean;
  bytes: string | null;
  name: string;
  why: string | null;
  action: { label: string; onClick: () => void } | null;
}

export interface Run {
  verb: string;
  shortcut: string;
  ready: boolean;
  why: string | null;
  onRun: () => void;
  making: {
    status: string;
    /** Out of a hundred. Beside the status, not in it: a screen reader would read out every change. */
    percent?: number | null;
    onStop: (() => void) | null;
  } | null;
}

export const MAIN_FIELD = "audio-prompt";
/** Text that does not fit wraps out of sight. */
const WHOLE_OR_HIDDEN = "flex h-5 flex-wrap overflow-hidden leading-5";

export interface BoxFrame {
  picker: ReactNode;
  onPicker: () => void;
  asked: Asked | null;
  getting: GettingReady | null;
  waits: boolean;
  onGet: () => void;
  onNotNow: () => void;
}

export function Box({
  children,
  left,
  picker,
  onPicker,
  dictate = false,
  mic,
  run,
  asked,
  getting,
  waits,
  error,
  note,
  onGet,
  onNotNow,
}: BoxFrame & {
  children: ReactNode;
  left?: ReactNode;
  dictate?: boolean;
  mic?: ReactNode;
  run: Run;
  error: GenerateBlocker | null;
  note: ReactNode;
}) {
  const box = useRef<HTMLDivElement>(null);
  useKeepsFocus(box);
  return (
    <div
      ref={box}
      tabIndex={-1}
      data-tour="audio-settings"
      data-testid="audio-composer"
      className={cn(
        CARD,
        "create-composer unsloth-composer-surface @container/composer relative grid gap-3 p-3.5! outline-none",
      )}
    >
        {children}
        {error && (
          <p role="alert" className="px-1.5 text-pretty text-ui-14 text-destructive">
            {error.reason}{" "}
            {error.actions?.map(({ label, onClick }) => (
              <button
                key={label}
                type="button"
                onClick={onClick}
                className={cn(LINK, "mr-3")}
              >
                {label.charAt(0).toUpperCase() + label.slice(1)}
              </button>
            ))}
          </p>
        )}
        {getting ? (
          <Getting getting={getting} waits={waits} />
        ) : (
          asked && (
            <Ask
              asked={asked}
              onGet={onGet}
              onOther={onPicker}
              onNotNow={onNotNow}
            />
          )
        )}
        <div className="flex min-w-0 items-center gap-1.5 @max-[20rem]/composer:-mx-1 @max-[20rem]/composer:gap-1">
          {left}
          <span
            className={cn(
              "min-w-0 flex-1 px-1.5 text-ui-13 tabular-nums text-muted-foreground",
              run.making
                ? "truncate"
                : cn(WHOLE_OR_HIDDEN, "@max-[34rem]/composer:px-0"),
              left && "justify-end text-right",
            )}
          >
            <span role="status" className="h-5">{run.making?.status}</span>
            {run.making?.percent != null && `, ${Math.round(run.making.percent)}%`}
            {!run.making && <span className="whitespace-nowrap @max-[34rem]/composer:hidden">{note}</span>}
          </span>
          <span className={cn("flex min-w-0", run.making && "@max-[34rem]/composer:hidden")}>
            {picker}
          </span>
          {!run.making && mic}
          {dictate && !run.making && (
            <DictateButton active={true} className="@max-[30rem]/composer:hidden" />
          )}
          {run.making?.onStop ? (
            <button
              type="button"
              onClick={(event) => event.detail > 1 || run.making?.onStop?.()}
              className={SOFT}
            >
              <HugeiconsIcon icon={StopIcon} className="[&_path]:fill-current" />
              Stop
            </button>
          ) : (
            <RunArrow
              label={run.verb}
              hint={`${run.verb} (${run.shortcut})`}
              aria-keyshortcuts="Control+Enter Meta+Enter"
              aria-describedby={run.why ? "simple-why" : undefined}
              disabled={!run.ready || asked !== null || (getting !== null && waits)}
              onClick={run.onRun}
            />
          )}
          {run.why && (
            <span id="simple-why" className="sr-only">
              {run.why}
            </span>
          )}
        </div>
    </div>
  );
}

function useTakesFocus<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  useEffect(() => {
    const now = document.activeElement;
    if (now === document.body || now?.matches(":disabled"))
      ref.current?.focus({ preventScroll: true });
  }, []);
  return ref;
}

function Ask({
  asked,
  onGet,
  onOther,
  onNotNow,
}: {
  asked: Asked;
  onGet: () => void;
  onOther: () => void;
  onNotNow: () => void;
}) {
  const main = useTakesFocus<HTMLButtonElement>();
  return (
    <div className="simple-in grid gap-3.5 rounded-[20px] bg-wash-4 p-4">
      <div className="grid gap-1">
        <h2 className="font-heading text-ui-18 font-medium">
          {asked.here ? (
            <>
              <span translate="no">{asked.name}</span> did not open
            </>
          ) : (
            "One download first"
          )}
        </h2>
        <p className="text-pretty text-ui-14 leading-snug text-muted-foreground">
          {asked.here ? (
            [(asked.why ?? "It would not start").replace(/\.?$/, "."), "Everything here is kept."].join(" ")
          ) : (
            <>
              {asked.why ?? "It runs on this computer, so it needs a model once"}:{" "}
              <span translate="no" className="font-medium text-foreground">
                {asked.name}
              </span>
              . Everything here is kept.
            </>
          )}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          ref={main}
          type="button"
          variant="primary"
          onClick={onGet}
          className="h-10 rounded-full px-5 text-ui-14 font-semibold [&_svg]:size-4.5"
        >
          {!asked.here && <HugeiconsIcon icon={Download01Icon} strokeWidth={2} />}
          {asked.here
            ? "Try again"
            : asked.bytes
              ? `Get it, ${asked.bytes}`
              : "Get it"}
        </Button>
        {asked.action && (
          <button type="button" onClick={asked.action.onClick} className={cn(SOFT, "h-10")}>
            {asked.action.label}
          </button>
        )}
        <button type="button" onClick={onOther} className={cn(SOFT, "h-10")}>
          Choose another
        </button>
        <button type="button" onClick={onNotNow} className={cn(SOFT, "h-10")}>
          Not now
        </button>
      </div>
    </div>
  );
}

/** Downloads show in the Downloads box. */
export function Getting({ getting, waits }: { getting: GettingReady; waits: boolean }) {
  if (getting.opening || getting.since === 0) return <Opening getting={getting} waits={waits} />;
  if (!waits && getting.downloading) return null;
  return (
    <p role="status" className="px-1.5 text-pretty text-ui-14 text-muted-foreground">
      {waits ? "Yours starts by itself when the model is ready." : `${getting.line}…`}
    </p>
  );
}

function Opening({ getting, waits }: { getting: GettingReady; waits: boolean }) {
  const stop = useTakesFocus<HTMLButtonElement>();
  const name = modelLabel(getting.id);
  const then = waits ? "Then yours starts by itself." : null;
  return (
    <div className="simple-in grid gap-2.5 rounded-[20px] bg-wash-4 px-4 py-3">
      <div className="flex min-h-9 items-center gap-3">
        <div className="grid min-w-0 flex-1">
          <p role="status" className="truncate text-ui-15 font-medium">
            {name ? (
              <>
                Opening <span translate="no">{name}</span>
              </>
            ) : (
              getting.line
            )}
          </p>
          <p className="truncate text-ui-13 tabular-nums text-muted-foreground">
            {[
              name && "This takes a few seconds.",
              then,
            ]
              .filter(Boolean)
              .join(" ")}
          </p>
        </div>
        {getting.onStop && (
          <button
            ref={stop}
            type="button"
            onClick={getting.onStop}
            className={SOFT}
          >
            {getting.since === 0 ? "Never mind" : "Stop"}
          </button>
        )}
      </div>
      <div
        role="progressbar"
        aria-label="Getting the model ready"
        className="h-1 overflow-hidden rounded-full bg-wash-8"
      >
        <div className="simple-shimmer h-full rounded-full bg-primary" />
      </div>
    </div>
  );
}

export function WriteField({
  id = MAIN_FIELD,
  label,
  value,
  onChange,
  placeholder,
  rows = 3,
  disabled = false,
  handle,
  field,
  className,
}: {
  id?: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder: string;
  rows?: number;
  disabled?: boolean;
  handle?: Ref<HTMLTextAreaElement>;
  className?: string;
  field?: Pick<
    ComponentProps<"textarea">,
    "onKeyDown" | "onSelect" | "onBlur" | "aria-controls"
  >;
}) {
  const box = useRef<HTMLTextAreaElement>(null);
  useImperativeHandle(handle, () => box.current as HTMLTextAreaElement);
  // biome-ignore lint/correctness/useExhaustiveDependencies: measured again for every text
  useEffect(() => {
    const field = box.current;
    if (!field) return;
    const fit = () => {
      field.style.height = "0px";
      field.style.height = `${field.scrollHeight}px`;
    };
    fit();
    const observer = new ResizeObserver(([entry]) => {
      if (Math.round(entry.contentRect.width) !== wide.current) {
        wide.current = Math.round(entry.contentRect.width);
        fit();
      }
    });
    observer.observe(field);
    return () => observer.disconnect();
  }, [value, rows]);
  const wide = useRef(0);
  const fade = useEdgeFade(box, value);
  return (
    <textarea
      {...field}
      ref={box}
      id={id}
      dir="auto"
      data-type-to-activate={id === MAIN_FIELD ? "prompt" : undefined}
      aria-label={label}
      rows={rows}
      value={value}
      disabled={disabled}
      onChange={(event) => onChange(event.target.value)}
      placeholder={placeholder}
      className={cn(
        "hover-scrollbar block max-h-[46dvh] w-full resize-none overflow-y-auto bg-transparent px-1.5 py-1 text-ui-18 leading-[1.6] outline-none placeholder:text-muted-foreground/70 disabled:opacity-60",
        className,
      )}
      style={{ minHeight: `calc(${rows * 1.6}em + 0.5rem)`, ...fade }}
    />
  );
}

export function Chip({
  label,
  children,
  content,
  className,
}: {
  label: string;
  children: ReactNode;
  className?: string;
  content: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild={true}>
        <button type="button" aria-label={label} className={cn(SOFT, "min-w-9 shrink", className)}>
          {children}
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        sideOffset={8}
        collisionPadding={POPUP_ROOM}
        onOpenAutoFocus={popupFocus}
        className={cn(POPUP, "w-auto")}
      >
        <ClosePopup value={() => setOpen(false)}>{content}</ClosePopup>
      </PopoverContent>
    </Popover>
  );
}
