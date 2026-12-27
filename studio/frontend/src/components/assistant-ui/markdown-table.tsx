// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogTitle,
} from "@/components/ui/dialog";
import { useLocale, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Cancel01Icon, ChartColumnIcon, Download01Icon } from "@hugeicons/core-free-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ComponentProps,
  type CSSProperties,
  type ReactNode,
  useContext,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { flushSync } from "react-dom";
import {
  type ExtraProps,
  StreamdownContext,
  type StreamdownProps,
  TableCopyDropdown,
  TableDownloadDropdown,
  defaultTranslations,
} from "streamdown";
import { ExpandArrowsIcon } from "@/lib/expand-icons";
import { textDirection } from "./rehype-auto-direction";
import { AsWrittenButton } from "./reply-shape-blocks";
import { chartOf, figuresIn, textOf } from "./reply-shapes";
import { ReplyShapesContext, useReplyChoice } from "./reply-shapes-context";

// Streamdown's table glyphs are swapped for ours so icons match elsewhere; `strokeWidth` is
// dropped, as SVG types it string or number while HugeiconsIcon wants a number.
function streamdownIcon(icon: typeof Copy01Icon) {
  return function StreamdownIcon({
    size,
    strokeWidth: _strokeWidth,
    ...props
  }: ComponentProps<"svg"> & { size?: number }) {
    return <HugeiconsIcon icon={icon} size={size} {...props} />;
  };
}
export const MARKDOWN_TABLE_ICONS = {
  CopyIcon: streamdownIcon(Copy01Icon),
  DownloadIcon: streamdownIcon(Download01Icon),
  // Streamdown's key for the table's enlarge control.
  Maximize2Icon: streamdownIcon(ExpandArrowsIcon),
} satisfies NonNullable<StreamdownProps["icons"]>;

// Streamdown's copy and download find the table through this attribute, so the wrapper keeps it.
const TABLE_WRAPPER = "table-wrapper";

// Flags the edges hiding columns (CSS fades them) and the scrollbar height the fade stops above.
export function SidewaysScroll({ children }: { children: ReactNode }) {
  const scroller = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el) {
      return;
    }
    const update = () => {
      const max = el.scrollWidth - el.clientWidth;
      // From the left edge, as the fades are. Right to left, scrollLeft counts down from 0 at the right edge.
      const left = el.scrollLeft + (getComputedStyle(el).direction === "rtl" ? max : 0);
      el.toggleAttribute("data-fade-start", left > 1);
      el.toggleAttribute("data-fade-end", left < max - 1);
      el.style.setProperty(
        "--md-table-scrollbar",
        `${el.offsetHeight - el.clientHeight}px`,
      );
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    // Streaming rows widen the table without resizing the scroller.
    if (el.firstElementChild) {
      observer.observe(el.firstElementChild);
    }
    el.addEventListener("scroll", update, { passive: true });
    return () => {
      observer.disconnect();
      el.removeEventListener("scroll", update);
    };
  }, []);
  return (
    <div ref={scroller} className="aui-md-table-scroll">
      {children}
    </div>
  );
}

function TableScroll({
  children,
  className,
  props,
}: {
  children: ReactNode;
  className?: string;
  props: ComponentProps<"table">;
}) {
  return (
    <SidewaysScroll>
      <table className={className} data-streamdown="table" {...props}>
        {children}
      </table>
    </SidewaysScroll>
  );
}

// rgb()/rgba() and the modern `/ alpha` syntax; anything else is taken as opaque.
const SLASH_ALPHA = /\/\s*([\d.]+%?)\s*\)$/;
const RGBA_ALPHA = /^rgba\([^,]+,[^,]+,[^,]+,\s*([\d.]+)\s*\)$/;
function isOpaque(color: string): boolean {
  const alpha = SLASH_ALPHA.exec(color)?.[1] ?? RGBA_ALPHA.exec(color)?.[1];
  if (alpha === undefined) {
    return true;
  }
  return alpha.endsWith("%")
    ? Number.parseFloat(alpha) >= 100
    : Number(alpha) >= 1;
}

// The controls sit over the header, so they paint whatever is behind the table: every background
// up to the first opaque one, stacked. Chat, the Hub, the browser panel and dialogs all differ.
function paintSurface(wrapper: HTMLElement): void {
  const layers: string[] = [];
  for (let el = wrapper.parentElement; el; el = el.parentElement) {
    const color = getComputedStyle(el).backgroundColor;
    if (color === "transparent" || color === "rgba(0, 0, 0, 0)") {
      continue;
    }
    layers.push(`linear-gradient(${color}, ${color})`);
    if (isOpaque(color)) {
      break;
    }
  }
  layers.push("linear-gradient(var(--background), var(--background))");
  wrapper.style.setProperty("--md-table-surface", layers.join(", "));
}

let TableChart: typeof import("./table-chart").TableChart | undefined;

export function MarkdownTable({
  children,
  className,
  node,
  ...props
}: ComponentProps<"table"> & ExtraProps) {
  const t = useT();
  const reply = useContext(ReplyShapesContext);
  const figures = useMemo(
    () => (reply?.shapes && node ? figuresIn(node) : 0),
    [reply?.shapes, node],
  );
  const text = useMemo(() => (reply && node ? textOf(node) : ""), [reply, node]);
  const [written, setWritten] = useReplyChoice("written", text);
  const large = figures > 0 && !written;
  const locale = useLocale();
  const chart = useMemo(
    () => (reply && node ? chartOf(node, locale) : null),
    [reply, node, locale],
  );
  const [charted, setCharted] = useReplyChoice("chart", text);
  const toggleChart = async () => {
    try {
      TableChart ??= (await import("./table-chart")).TableChart;
      flushSync(() => setCharted(!charted));
      if (!charted) wrapper.current?.querySelector(".aui-md-chart > div")?.scrollIntoView({ block: "nearest" });
    } catch {
      toast.error(t("replyShapes.chartFailed"));
    }
  };
  const { isAnimating } = useContext(StreamdownContext);
  const [expanded, setExpanded] = useState(false);
  const label = defaultTranslations.viewFullscreen;
  const wrapper = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (wrapper.current) {
      paintSurface(wrapper.current);
    }
  }, []);
  // Repainted on each approach, so a theme switch since mount is picked up.
  const repaint = (event: { currentTarget: HTMLDivElement }) =>
    paintSurface(event.currentTarget);
  return (
    <div
      ref={wrapper}
      dir={large && node ? textDirection(node) : undefined}
      className={cn("aui-md-table", large && "aui-shape aui-md-figures")}
      style={large ? ({ "--figures": figures } as CSSProperties) : undefined}
      data-streamdown={TABLE_WRAPPER}
      onPointerEnter={repaint}
      onFocus={repaint}
    >
      <TableScroll className={className} props={props}>
        {children}
      </TableScroll>
      <div className={large ? "aui-shape-actions" : "aui-md-table-actions"}>
        {chart && (
          <button
            type="button"
            title={t("replyShapes.showChart")}
            aria-label={t("replyShapes.showChart")}
            aria-pressed={charted}
            onClick={toggleChart}
          >
            <HugeiconsIcon icon={ChartColumnIcon} size={14} />
          </button>
        )}
        {!large && (
          <>
            <TableCopyDropdown />
            <TableDownloadDropdown />
            <button
              type="button"
              title={label}
              aria-label={label}
              disabled={isAnimating}
              onClick={() => setExpanded(true)}
            >
              <HugeiconsIcon icon={ExpandArrowsIcon} size={14} />
            </button>
          </>
        )}
        {figures > 0 && <AsWrittenButton on={written} onChange={setWritten} />}
      </div>
      {chart && charted && TableChart && <TableChart chart={chart} />}
      <Dialog open={expanded} onOpenChange={setExpanded}>
        <DialogContent
          showCloseButton={false}
          aria-describedby={undefined}
          overlayClassName="bg-black/70"
          overlayTone="dense"
          // The whole window below the desktop titlebar, so a click beside the panel closes it.
          className="top-[var(--studio-window-chrome-top,0px)] right-0 bottom-0 left-0 flex h-auto max-h-none w-auto max-w-none translate-none items-center justify-center gap-0 overflow-hidden rounded-none bg-transparent p-4 ring-0 sm:max-w-none sm:p-16 max-sm:h-auto"
          onClick={(event) => {
            if (event.target === event.currentTarget) {
              setExpanded(false);
            }
          }}
        >
          <DialogTitle className="sr-only">{label}</DialogTitle>
          <div className="aui-md-table aui-md-table-dialog max-h-full max-w-[min(72rem,100%)] overflow-y-auto rounded-3xl bg-popover px-6 py-8 ring-1 ring-border/60 sm:px-14 sm:py-12">
            <TableScroll className={className} props={props}>
              {children}
            </TableScroll>
          </div>
          <DialogClose asChild={true}>
            <button
              type="button"
              aria-label={t("common.close")}
              className="absolute top-4 right-4 flex size-10 cursor-pointer items-center justify-center rounded-full bg-popover text-foreground shadow-lg transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                strokeWidth={1.75}
                className="size-5"
              />
            </button>
          </DialogClose>
        </DialogContent>
      </Dialog>
    </div>
  );
}

// For markdown shown inside another control: the same table, without controls.
export function StaticMarkdownTable({
  children,
  className,
  node: _node,
  ...props
}: ComponentProps<"table"> & ExtraProps) {
  return (
    <div className="aui-md-table">
      <TableScroll className={className} props={props}>
        {children}
      </TableScroll>
    </div>
  );
}
