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

export interface Tip {
  x: number;
  y: number;
  lines: string[];
}

/** Space above the plot: the title and subtitle, or a sliver when bare. */
export function chartHead(bare: boolean, subtitle?: string): number {
  return bare ? 8 : subtitle ? 70 : 48;
}

export function chartHeight(
  head: number,
  plotH: number,
  footLines: string[],
): number {
  return (
    head + plotH + (footLines.length ? 10 + footLines.length * FOOT_LINE : 0) + 10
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
  card: string;
  ink: string;
  muted: string;
  svgRef?: RefObject<SVGSVGElement | null>;
  tip: Tip | null;
  onMouseMove?: (e: MouseEvent<SVGSVGElement>) => void;
  onMouseLeave: () => void;
  children: ReactNode;
}): ReactElement {
  const frameRef = useRef<HTMLDivElement | null>(null);
  return (
    <div
      ref={frameRef}
      className="relative mx-auto max-w-[calc(1000px*var(--ui-space-scale,1))]"
    >
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${height}`}
        width="100%"
        className="mx-auto block max-w-[calc(1000px*var(--ui-space-scale,1))]"
        role="img"
        aria-label={title}
        style={{ fontFamily: FONT }}
        onMouseMove={onMouseMove}
        onMouseLeave={onMouseLeave}
      >
        <rect x={0} y={0} width={W} height={height} fill={card} />
        {!bare && (
          <text x={24} y={30} fontSize={18} fontWeight={650} fill={ink}>
            {title}
          </text>
        )}
        {!bare && subtitle && (
          <text x={24} y={52} fontSize={12.5} fill={muted}>
            {subtitle}
          </text>
        )}
        <g transform={`translate(0, ${head})`}>{children}</g>
        {footLines.map((line, i) => (
          <text
            key={`${i}-${line}`}
            x={24}
            y={head + plotH + 14 + i * FOOT_LINE}
            fontSize={11}
            fill={muted}
          >
            {line}
          </text>
        ))}
      </svg>
      {tip && <ChartTip tip={tip} height={height} frame={frameRef} />}
    </div>
  );
}

const TIP_GAP = 12;
const EDGE = 8;

/** On document.body, so the chart card's overflow can't clip it; it flips to stay on screen. */
function ChartTip({
  tip,
  height,
  frame,
}: {
  tip: Tip;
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
      const x = box.left + (tip.x / W) * box.width;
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
  }, [tip, height, frame]);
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
