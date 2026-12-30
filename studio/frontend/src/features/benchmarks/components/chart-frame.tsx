// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The card every Benchmarks chart is drawn on: background, title, fine print and the hover
// tooltip. The SVG carries literal colours, so Download SVG / PNG saves what is on screen.

import { useTheme } from "@/features/settings";
import { cn } from "@/lib/utils";
import {
  type MouseEvent,
  type ReactElement,
  type ReactNode,
  type RefObject,
  useCallback,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";
import { FONT, FOOT_LINE, W, wrapFooter } from "./chart-math";

let probe: CanvasRenderingContext2D | null | undefined;

/** Any CSS colour folded to #rrggbb, since many SVG viewers can't paint oklch(). */
function toPortableColor(value: string): string {
  if (typeof document === "undefined") return value;
  if (probe === undefined) {
    const canvas = document.createElement("canvas");
    canvas.width = 1;
    canvas.height = 1;
    probe = canvas.getContext("2d", { willReadFrequently: true });
  }
  if (!probe) return value;
  probe.clearRect(0, 0, 1, 1);
  probe.fillStyle = "#000";
  probe.fillStyle = value;
  probe.fillRect(0, 0, 1, 1);
  const [r, g, b, a] = probe.getImageData(0, 0, 1, 1).data;
  const hex = (n: number) => n.toString(16).padStart(2, "0");
  return a === 255
    ? `#${hex(r)}${hex(g)}${hex(b)}`
    : `rgba(${r}, ${g}, ${b}, ${(a / 255).toFixed(3)})`;
}

export interface Ink {
  ink: string;
  muted: string;
  grid: string;
  card: string;
}

export function useInk(): Ink {
  // Subscribing re-renders on a theme flip, which is when the tokens change.
  useTheme();
  const style = getComputedStyle(document.documentElement);
  const read = (n: string, fallback: string) =>
    toPortableColor(style.getPropertyValue(n).trim() || fallback);
  return {
    ink: read("--foreground", "#111"),
    muted: read("--muted-foreground", "#777"),
    grid: read("--border", "#ddd"),
    card: read("--card", "#fff"),
  };
}

let ruler: CanvasRenderingContext2D | null | undefined;

/** How wide a chart label draws. An average per character stands in where there is no canvas. */
export function textWidth(text: string, size: number, weight = 400): number {
  if (ruler === undefined)
    ruler =
      typeof document === "undefined"
        ? null
        : document.createElement("canvas").getContext("2d");
  if (!ruler) return text.length * size * 0.56;
  ruler.font = `${weight} ${size}px ${FONT}`;
  return ruler.measureText(text).width;
}

/** The text, cut with an ellipsis where it would run past `width`. */
export function fitText(text: string, width: number, size: number): string {
  if (textWidth(text, size) <= width) return text;
  let n = text.length - 1;
  while (n > 1 && textWidth(`${text.slice(0, n)}…`, size) > width) n--;
  return `${text.slice(0, n).trimEnd()}…`;
}

const MIN_W = 320;

/** The width to draw at: the card's own on screen, the fixed export width otherwise. */
export function useChartWidth(
  bare: boolean,
): [(el: HTMLDivElement | null) => void, number] {
  const [width, setWidth] = useState(W);
  const observer = useRef<ResizeObserver | null>(null);
  const ref = useCallback(
    (el: HTMLDivElement | null) => {
      observer.current?.disconnect();
      observer.current = null;
      if (!el || !bare) return;
      const measure = () => {
        // 0 while a tab hides it: keep the last width rather than redraw at the minimum.
        if (el.clientWidth > 0) setWidth(Math.max(MIN_W, el.clientWidth));
      };
      measure();
      observer.current = new ResizeObserver(measure);
      observer.current.observe(el);
    },
    [bare],
  );
  return [ref, bare ? width : W];
}

export interface Tip {
  x: number;
  y: number;
  lines: string[];
}

export function chartHead(bare: boolean, subtitle?: string): number {
  return bare ? 0 : subtitle ? 74 : 52;
}

export function chartHeight(
  head: number,
  plotH: number,
  footLines: string[],
): number {
  return (
    head + plotH + (footLines.length ? 20 + footLines.length * FOOT_LINE : 0)
  );
}

export function footerLines(bare: boolean, footer: string[]): string[] {
  return bare ? [] : wrapFooter(footer);
}

export function ChartFrame({
  title,
  subtitle,
  footLines,
  bare,
  head,
  plotH,
  height,
  width,
  frameRef,
  card,
  ink,
  muted,
  svgRef,
  tip,
  onMouseMove,
  onMouseLeave,
  children,
}: {
  title: string;
  subtitle?: string;
  footLines: string[];
  bare: boolean;
  head: number;
  plotH: number;
  height: number;
  width: number;
  /** From useChartWidth, so the chart is redrawn when its card resizes. */
  frameRef: (el: HTMLDivElement | null) => void;
  card: string;
  ink: string;
  muted: string;
  svgRef?: RefObject<SVGSVGElement | null>;
  tip: Tip | null;
  onMouseMove?: (e: MouseEvent<SVGSVGElement>) => void;
  onMouseLeave: () => void;
  children: ReactNode;
}): ReactElement {
  const boxRef = useRef<HTMLDivElement | null>(null);
  const setBox = useCallback(
    (el: HTMLDivElement | null) => {
      boxRef.current = el;
      frameRef(el);
    },
    [frameRef],
  );
  return (
    <div ref={setBox} className="relative w-full min-w-0">
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        className="block overflow-visible"
        role="img"
        aria-label={title}
        style={{ fontFamily: FONT }}
        onMouseMove={onMouseMove}
        onMouseLeave={onMouseLeave}
      >
        {!bare && <rect x={0} y={0} width={width} height={height} fill={card} />}
        {!bare && (
          <text x={24} y={34} fontSize={18} fontWeight={650} fill={ink}>
            {title}
          </text>
        )}
        {!bare && subtitle && (
          <text x={24} y={56} fontSize={12.5} fill={muted}>
            {subtitle}
          </text>
        )}
        <g transform={`translate(0, ${head})`}>{children}</g>
        {footLines.map((line, i) => (
          <text
            key={`${i}-${line}`}
            x={24}
            y={head + plotH + 10 + i * FOOT_LINE}
            fontSize={11}
            fill={muted}
          >
            {line}
          </text>
        ))}
      </svg>
      {tip && <ChartTip tip={tip} width={width} height={height} frame={boxRef} />}
    </div>
  );
}

const TIP_GAP = 12;
const EDGE = 8;

/** On document.body, so the chart card's overflow can't clip it; it flips to stay on screen. */
function ChartTip({
  tip,
  width: drawnW,
  height,
  frame,
}: {
  tip: Tip;
  width: number;
  height: number;
  frame: RefObject<HTMLDivElement | null>;
}): ReactElement | null {
  const ref = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);
  useLayoutEffect(() => {
    const place = () => {
      const box = frame.current?.getBoundingClientRect();
      const el = ref.current;
      if (!box || !el) return;
      const x = box.left + (tip.x / drawnW) * box.width;
      const y = box.top + (tip.y / height) * box.height;
      const { width, height: h } = el.getBoundingClientRect();
      let left = x + TIP_GAP;
      if (left + width > window.innerWidth - EDGE) left = x - TIP_GAP - width;
      let top = y + TIP_GAP;
      if (top + h > window.innerHeight - EDGE) top = y - TIP_GAP - h;
      setPos({
        left: Math.max(EDGE, Math.min(left, window.innerWidth - EDGE - width)),
        top: Math.max(EDGE, Math.min(top, window.innerHeight - EDGE - h)),
      });
    };
    place();
    // Fixed on screen, so it follows the chart when anything scrolls or the window resizes.
    window.addEventListener("scroll", place, { capture: true, passive: true });
    window.addEventListener("resize", place);
    return () => {
      window.removeEventListener("scroll", place, { capture: true });
      window.removeEventListener("resize", place);
    };
  }, [tip, drawnW, height, frame]);
  return createPortal(
    <div
      ref={ref}
      className="pointer-events-none fixed z-50 min-w-44 rounded-lg border border-border/60 bg-popover px-3 py-2 text-ui-12 shadow-lg"
      style={pos ? { left: pos.left, top: pos.top } : { left: 0, top: 0, visibility: "hidden" }}
    >
      {tip.lines.map((l, i) => (
        <p
          key={l}
          className={cn(
            i === 0
              ? "font-semibold text-foreground"
              : "tabular-nums text-muted-foreground",
          )}
        >
          {l}
        </p>
      ))}
    </div>,
    document.body,
  );
}
