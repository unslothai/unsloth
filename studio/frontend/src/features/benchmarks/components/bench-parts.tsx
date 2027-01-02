// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The pieces a Benchmarks tab is built from: the setup card, its fields, and the results' heading.

import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { InfoHint } from "@/components/ui/info-hint";
import { Input } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { Switch } from "@/components/ui/switch";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { StopIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type CSSProperties,
  type ReactElement,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from "react";
import { timeLeft } from "../lib/bench-math";
import { BENCH_CARD, HAIRLINE } from "./bench-ui";
import { useFitToViewport } from "./use-fit-to-viewport";

/** The setup column: fields and what the run will do, which scroll when the window is short, over a
 * footer that never does, so Run stays in view. */
export function SetupCard({
  summary,
  footer,
  children,
}: {
  summary?: ReactNode;
  footer?: ReactNode;
  children: ReactNode;
}): ReactElement {
  const [fitRef, fitHeight] = useFitToViewport(420);
  const fade = useScrollFades();
  return (
    <section
      ref={fitRef}
      style={
        { "--bench-fit": fitHeight ? `${fitHeight}px` : "none" } as CSSProperties
      }
      className={cn(
        BENCH_CARD,
        "flex min-w-0 flex-col overflow-hidden ease-out motion-safe:transition-[max-height] motion-safe:duration-300",
        "@min-[640px]/bench:sticky @min-[640px]/bench:top-6 @min-[640px]/bench:max-h-(--bench-fit)",
      )}
    >
      <div
        ref={fade.attach}
        onScroll={fade.onScroll}
        className={cn(
          "panel-scroll-fade min-h-0 flex-1 overflow-y-auto overscroll-contain [scrollbar-width:thin]",
          fade.className,
        )}
      >
        {/* One child, so the fades see either part change height. */}
        <div>
          <div className="flex min-w-0 flex-col gap-5 p-5">{children}</div>
          {summary && (
            <div
              className={cn("flex flex-col gap-2 border-t px-5 pt-5 pb-3", HAIRLINE)}
            >
              {summary}
            </div>
          )}
        </div>
      </div>
      {footer && (
        <div
          className={cn(
            "flex shrink-0 flex-col gap-4 px-5 pb-5",
            summary ? "pt-1" : cn("border-t pt-5", HAIRLINE),
          )}
        >
          {footer}
        </div>
      )}
    </section>
  );
}

/** Its own component, so the once-a-second tick repaints one line and not the card. */
export function RunClock({
  since,
  fraction,
}: {
  since: number;
  fraction: number;
}): ReactElement {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, []);
  const elapsed = Math.max(0, now - since);
  const sec = Math.round(elapsed / 1000);
  return (
    <>
      <span>
        {Math.floor(sec / 60)}:{String(sec % 60).padStart(2, "0")} elapsed
      </span>
      <span>{timeLeft(elapsed, fraction)}</span>
    </>
  );
}

/** Takes the setup column's place while a run is going, with Stop where Run was. */
export function RunningCard({
  eyebrow,
  title,
  color,
  step,
  fraction,
  clock,
  stopLabel = "Stop",
  stopNote,
  stopping,
  onStop,
  children,
}: {
  eyebrow: string;
  title: string;
  color?: string;
  step?: ReactNode;
  fraction: number;
  /** Time taken and time left, at either end of the line under the bar. */
  clock: ReactNode;
  stopLabel?: string;
  stopNote?: ReactNode;
  /** Asked for, still finishing the step it is on. */
  stopping: boolean;
  /** Left out once there is nothing to stop, such as while chat's model loads back. */
  onStop?: () => void;
  /** What is being run, as MetaRows. */
  children: ReactNode;
}): ReactElement {
  return (
    <SetupCard
      footer={
        onStop && (
          <div className="flex flex-col gap-2">
            <Button
              variant="destructive"
              size="lg"
              disabled={stopping}
              onClick={onStop}
              className="w-full gap-2 text-ui-13p5 font-semibold tracking-tight"
            >
              <HugeiconsIcon icon={StopIcon} className="size-3.5" />
              {stopLabel}
            </Button>
            {stopNote && (
              <div className="text-center text-ui-11p5 text-muted-foreground">
                {stopNote}
              </div>
            )}
          </div>
        )
      }
    >
      <div className="flex flex-col gap-3" aria-live="polite">
        <div className="flex flex-col gap-1">
          <div className="flex items-baseline justify-between gap-3 text-ui-12 text-muted-foreground">
            <span>{eyebrow}</span>
            <span className="tabular-nums">{Math.round(fraction * 100)}%</span>
          </div>
          <h2 className="flex min-w-0 items-center gap-2 font-heading text-ui-18 font-semibold leading-tight tracking-[-0.02em] text-foreground">
            {color && (
              <span
                className="size-2.5 shrink-0 rounded-[3px] motion-safe:animate-pulse"
                style={{ background: color }}
                aria-hidden={true}
              />
            )}
            <span className="min-w-0 truncate" title={title}>
              {title}
            </span>
          </h2>
          {step && (
            <p className="truncate text-ui-12p5 text-muted-foreground">{step}</p>
          )}
        </div>
        <Progress value={fraction * 100} className="h-1.5 bg-wash-6" />
        <div className="flex justify-between gap-3 text-ui-11p5 tabular-nums text-muted-foreground">
          {clock}
        </div>
      </div>
      <div className={cn("-mx-5 flex flex-col gap-2 border-t px-5 pt-5", HAIRLINE)}>
        {children}
      </div>
    </SetupCard>
  );
}

export function Field({
  label,
  hint,
  aside,
  children,
}: {
  label: string;
  hint?: string;
  aside?: ReactNode;
  children: ReactNode;
}): ReactElement {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between gap-2">
        <FieldLabel label={label} hint={hint} />
        {aside}
      </div>
      {children}
    </div>
  );
}

function FieldLabel({
  label,
  hint,
}: {
  label: string;
  hint?: string;
}): ReactElement {
  return (
    <span className="flex min-w-0 items-center gap-1.5 text-xs font-medium text-muted-foreground">
      {label}
      {hint && <InfoHint>{hint}</InfoHint>}
    </span>
  );
}

/** Clamps on blur, not per keystroke, so clearing it to type doesn't snap to the minimum. */
export function CountInput({
  value,
  min,
  max,
  step,
  label,
  onCommit,
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  label: string;
  onCommit: (n: number) => void;
}): ReactElement {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft === null) return;
    const n = Number(draft);
    if (draft.trim() !== "" && Number.isFinite(n))
      onCommit(Math.min(max, Math.max(min, Math.round(n))));
    setDraft(null);
  };
  return (
    <Input
      type="number"
      aria-label={label}
      value={draft ?? value}
      min={min}
      max={max}
      step={step}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit();
      }}
      className="h-8 w-24 tabular-nums"
    />
  );
}

/** One setting per line: its name on the left, the control on the right. */
export function SettingLine({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: ReactNode;
}): ReactElement {
  return (
    <div className="flex min-h-8 items-center justify-between gap-3">
      <FieldLabel label={label} hint={hint} />
      <div className="shrink-0">{children}</div>
    </div>
  );
}

export function SwitchLine({
  label,
  hint,
  checked,
  onChange,
}: {
  label: string;
  hint?: string;
  checked: boolean;
  onChange: (on: boolean) => void;
}): ReactElement {
  return (
    <SettingLine label={label} hint={hint}>
      <Switch checked={checked} onCheckedChange={onChange} aria-label={label} />
    </SettingLine>
  );
}

/** Settings most runs leave alone, with what they are set to beside the closed toggle. */
export function MoreSettings({
  summary,
  children,
}: {
  summary: string;
  children: ReactNode;
}): ReactElement {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  return (
    <Collapsible ref={root} open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger className="flex w-full cursor-pointer items-center gap-1.5 rounded-sm text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <HugeiconsIcon
          icon={ChevronDownStandardIcon}
          className={cn("size-3.5 transition-transform", open && "rotate-180")}
        />
        Advanced
        {!open && (
          <span className="ml-auto min-w-0 truncate font-normal tabular-nums">
            {summary}
          </span>
        )}
      </CollapsibleTrigger>
      {/* Opened at the foot of a scrolling column, it would otherwise land out of sight. */}
      <CollapsibleContent
        onAnimationEnd={() =>
          open && root.current?.scrollIntoView({ block: "nearest" })
        }
        className="-mx-1 px-1"
      >
        <div className="flex flex-col gap-2 pb-1 pt-3">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  );
}

export function MetaRow({
  label,
  value,
  title,
}: {
  label: string;
  value: ReactNode;
  title?: string;
}): ReactElement {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <span className="shrink-0 text-ui-11p5 text-muted-foreground/85">
        {label}
      </span>
      <span
        title={title}
        className="min-w-0 truncate text-ui-12p5 tabular-nums text-foreground/90"
      >
        {value}
      </span>
    </div>
  );
}

/** What the results below are of, over the actions on them. */
export function ResultsHeading({
  title,
  meta,
  children,
}: {
  title: string;
  meta: ReactNode;
  children?: ReactNode;
}): ReactElement {
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-1">
      <div className="flex min-w-0 flex-1 basis-64 flex-col gap-0.5">
        <h2 className="truncate font-heading text-ui-18 font-semibold leading-tight tracking-[-0.02em] text-foreground">
          {title}
        </h2>
        <p className="text-ui-12p5 leading-tight text-muted-foreground">
          {meta}
        </p>
      </div>
      {children && (
        <div className="-mx-2.5 flex shrink-0 items-center">{children}</div>
      )}
    </div>
  );
}

/** A wide table scrolls sideways; the side it runs off fades, so it doesn't look cut short. */
export function ScrollX({
  className,
  children,
}: {
  className?: string;
  children: ReactNode;
}): ReactElement {
  const ref = useRef<HTMLDivElement>(null);
  const [edge, setEdge] = useState({ left: false, right: false });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const read = () => {
      const left = el.scrollLeft > 1;
      const right = el.scrollLeft + el.clientWidth < el.scrollWidth - 1;
      setEdge((e) => (e.left === left && e.right === right ? e : { left, right }));
    };
    read();
    const observer = new ResizeObserver(read);
    observer.observe(el);
    if (el.firstElementChild) observer.observe(el.firstElementChild);
    el.addEventListener("scroll", read, { passive: true });
    return () => {
      observer.disconnect();
      el.removeEventListener("scroll", read);
    };
  }, []);
  const fade = `linear-gradient(to right, ${edge.left ? "transparent" : "#000"}, #000 28px, #000 calc(100% - 28px), ${edge.right ? "transparent" : "#000"})`;
  return (
    <div
      ref={ref}
      className={cn("min-w-0 overflow-x-auto [scrollbar-width:thin]", className)}
      style={edge.left || edge.right ? { maskImage: fade } : undefined}
    >
      {children}
    </div>
  );
}

export function EmptyPanel({
  icon,
  title,
  body,
}: {
  icon: IconSvgElement;
  title: string;
  body?: string;
}): ReactElement {
  return (
    <div
      className={cn(
        BENCH_CARD,
        "flex h-full min-h-[calc(288px*var(--ui-space-scale,1))] flex-col items-center justify-center gap-3 px-6 text-center",
      )}
    >
      <span className="inline-flex size-11 items-center justify-center rounded-md bg-muted text-muted-foreground">
        <HugeiconsIcon icon={icon} strokeWidth={1.5} className="size-5" />
      </span>
      <div className="flex flex-col gap-1">
        <p className="text-ui-14 font-semibold tracking-tight text-foreground">
          {title}
        </p>
        {body && (
          <p className="max-w-md text-ui-12p5 leading-relaxed text-muted-foreground">
            {body}
          </p>
        )}
      </div>
    </div>
  );
}

export function ErrorNote({ children }: { children: ReactNode }): ReactElement {
  return (
    <div
      role="alert"
      className="rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2 text-xs leading-relaxed text-destructive"
    >
      {children}
    </div>
  );
}
