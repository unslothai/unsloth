// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ArrowExpandDiagonal01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  type ReactElement,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { createPortal } from "react-dom";
import type { ActivationRecord } from "@/features/training";
import { computeOverlaySets, type OverlaySets } from "./activation-stats";
import { REPLAY_SPEEDS, type Replay, useReplay } from "./use-replay";

type OverlayKey = "dead" | "constant" | "onset_dead";

const PALETTE_SIZE = 256;

const GREY_DARK:         [number, number, number] = [51,  65,  85];
const COLOR_HIGH_DARK:   [number, number, number] = [22, 197, 139];

const LIME_LIGHT:        [number, number, number] = [163, 230,  53];
const COLOR_MID_LIGHT:   [number, number, number] = [22,  197, 139];
const COLOR_HIGH_LIGHT:  [number, number, number] = [20,   83,  45];

const OUTLIER_COLOR_DARK  = "rgb(239,68,68)";
const OUTLIER_COLOR_LIGHT = "rgb(239,68,68)";
const OUTLIER_BLEND_DARK  = `rgb(${COLOR_HIGH_DARK.join(",")})`;
const OUTLIER_BLEND_LIGHT = `rgb(${COLOR_HIGH_LIGHT.join(",")})`;

function subscribe(cb: () => void): () => void {
  const observer = new MutationObserver(cb);
  observer.observe(document.documentElement, { attributeFilter: ["class"] });
  return () => observer.disconnect();
}
function useIsDark(): boolean {
  return useSyncExternalStore(
    subscribe,
    () => document.documentElement.classList.contains("dark"),
    () => false,
  );
}

const LEFT_MARGIN   = 44;
const BOTTOM_MARGIN = 28;
const CELL_SIZE = 8;
const CELL_GAP  = 1;
const CELL_SLOT = CELL_SIZE + CELL_GAP;
const CELL_RADIUS = 2;
const TOP_MARGIN  = 8;

function buildPalette(
  low:  [number, number, number],
  high: [number, number, number],
): Uint8ClampedArray {
  const palette = new Uint8ClampedArray(PALETTE_SIZE * 4);
  for (let i = 0; i < PALETTE_SIZE; i++) {
    const t = i / (PALETTE_SIZE - 1);
    palette[i * 4 + 0] = Math.round(low[0] + t * (high[0] - low[0]));
    palette[i * 4 + 1] = Math.round(low[1] + t * (high[1] - low[1]));
    palette[i * 4 + 2] = Math.round(low[2] + t * (high[2] - low[2]));
    palette[i * 4 + 3] = 255;
  }
  return palette;
}

function buildPalette3(
  low:  [number, number, number],
  mid:  [number, number, number],
  high: [number, number, number],
): Uint8ClampedArray {
  const palette = new Uint8ClampedArray(PALETTE_SIZE * 4);
  for (let i = 0; i < PALETTE_SIZE; i++) {
    const t = i / (PALETTE_SIZE - 1);
    let r: number, g: number, b: number;
    if (t <= 0.5) {
      const u = t / 0.5;
      r = Math.round(low[0] + u * (mid[0] - low[0]));
      g = Math.round(low[1] + u * (mid[1] - low[1]));
      b = Math.round(low[2] + u * (mid[2] - low[2]));
    } else {
      const u = (t - 0.5) / 0.5;
      r = Math.round(mid[0] + u * (high[0] - mid[0]));
      g = Math.round(mid[1] + u * (high[1] - mid[1]));
      b = Math.round(mid[2] + u * (high[2] - mid[2]));
    }
    palette[i * 4 + 0] = r;
    palette[i * 4 + 1] = g;
    palette[i * 4 + 2] = b;
    palette[i * 4 + 3] = 255;
  }
  return palette;
}

const PALETTE_DARK  = buildPalette(GREY_DARK, COLOR_HIGH_DARK);
const PALETTE_LIGHT = buildPalette3(LIME_LIGHT, COLOR_MID_LIGHT, COLOR_HIGH_LIGHT);
const TOOLTIP_PALETTE_DARK  = buildPalette([255, 255, 255], COLOR_HIGH_DARK);
const TOOLTIP_PALETTE_LIGHT = buildPalette3([55, 65, 81], COLOR_MID_LIGHT, COLOR_HIGH_LIGHT);
const MISSING_COLOR = "rgba(128, 128, 128, 0.25)";

function paletteColor(t: number, palette: Uint8ClampedArray): string {
  const idx = Math.min(PALETTE_SIZE - 1, Math.max(0, Math.round(t * (PALETTE_SIZE - 1))));
  return `rgb(${palette[idx * 4]},${palette[idx * 4 + 1]},${palette[idx * 4 + 2]})`;
}

function niceInterval(minStride: number): number {
  const steps = [1, 2, 4, 5, 8, 10, 16, 20, 25, 32, 50, 64, 100, 128, 200, 256];
  for (const s of steps) {
    if (s >= minStride) return s;
  }
  return Math.ceil(minStride / 100) * 100;
}

type HeatmapLayout = {
  cellSlot: number;
  leftMargin: number;
  topMargin: number;
  numLayers: number;
  numChannels: number;
  layerKeys: string[];
  capturedChannels: number[];
  clampMax: number;
};

const OVERLAY_DEFS: Array<[OverlayKey, string]> = [
  ["dead",       "rgba(96,165,250,0.55)"],
  ["constant",   "rgba(251,146,60,0.5)"],
  ["onset_dead", "rgba(147,51,234,0.65)"],
];

type AxisLabels = { layer: string; channelAxis: string };
type LayerValues = ActivationRecord["layers"];

function drawHeatmap(
  canvas: HTMLCanvasElement,
  values: LayerValues,
  capturedChannels: number[],
  outlierColor: string,
  palette: Uint8ClampedArray,
  activeOverlays: Set<OverlayKey>,
  overlaySets: OverlaySets,
  axisLabels: AxisLabels,
  scale = 1,
  pinnedChannels: ReadonlySet<number> = new Set(),
): HeatmapLayout | null {
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  const layerKeys = Object.keys(values).sort((a, b) => Number(a) - Number(b));
  const numLayers = layerKeys.length;
  if (numLayers === 0) return null;

  const numChannels = capturedChannels.length || values[layerKeys[0]]?.length || 0;
  if (numChannels === 0) return null;

  const s       = scale;
  const cSlot   = CELL_SLOT   * s;
  const cSize   = CELL_SIZE   * s;
  const cRadius = CELL_RADIUS * s;
  const lMargin = LEFT_MARGIN   * s;
  const bMargin = BOTTOM_MARGIN * s;
  const tMargin = TOP_MARGIN    * s;

  const gridW = numChannels * cSlot;
  const gridH = numLayers * cSlot;

  const newW = Math.round(lMargin + gridW);
  const newH = Math.round(tMargin + gridH + bMargin);
  if (canvas.width !== newW || canvas.height !== newH) {
    canvas.width  = newW;
    canvas.height = newH;
  }

  const allVals: number[] = [];
  for (const key of layerKeys) {
    for (const v of (values[key] ?? [])) if (v !== null) allVals.push(v);
  }
  allVals.sort((a, b) => a - b);
  const globalMax = allVals[allVals.length - 1] || 1;
  const p99Idx = Math.min(Math.floor(0.99 * allVals.length), allVals.length - 1);
  const clampMax = allVals[p99Idx] > 0 ? allVals[p99Idx] : globalMax;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (let li = 0; li < numLayers; li++) {
    const layerVals = values[layerKeys[li]] ?? [];
    for (let ci = 0; ci < layerVals.length; ci++) {
      const v  = layerVals[ci];
      const cx = lMargin + ci * cSlot;
      const cy = tMargin + li * cSlot;
      ctx.fillStyle = v === null
        ? MISSING_COLOR
        : v > clampMax ? outlierColor : paletteColor(v / clampMax, palette);
      ctx.beginPath();
      ctx.roundRect(cx, cy, cSize, cSize, cRadius);
      ctx.fill();
    }
  }

  if (activeOverlays.size > 0) {
    const layerIndexMap = new Map<string, number>();
    layerKeys.forEach((k, i) => layerIndexMap.set(k, i));

    for (const [overlayKey, overlayColor] of OVERLAY_DEFS) {
      if (!activeOverlays.has(overlayKey)) continue;
      const cellSet =
        overlayKey === "dead"       ? overlaySets.dead :
        overlayKey === "constant"   ? overlaySets.constant :
                                      overlaySets.onsetDead;

      ctx.fillStyle = overlayColor;
      for (const id of cellSet) {
        const colonIdx = id.indexOf(":");
        const layerKey = id.slice(0, colonIdx);
        const ci = Number(id.slice(colonIdx + 1));
        const li = layerIndexMap.get(layerKey) ?? -1;
        if (li < 0 || ci >= numChannels) continue;
        const cx = lMargin + ci * cSlot;
        const cy = tMargin + li * cSlot;
        ctx.beginPath();
        ctx.roundRect(cx, cy, cSize, cSize, cRadius);
        ctx.fill();
      }
    }
  }

  if (pinnedChannels.size > 0) {
    ctx.fillStyle = outlierColor;
    capturedChannels.forEach((ch, ci) => {
      if (!pinnedChannels.has(ch)) return;
      const mx = lMargin + ci * cSlot + cSize / 2;
      ctx.beginPath();
      ctx.moveTo(mx - 3 * s, 1 * s);
      ctx.lineTo(mx + 3 * s, 1 * s);
      ctx.lineTo(mx, 6 * s);
      ctx.closePath();
      ctx.fill();
    });
  }

  const LABEL_COLOR = "rgba(160,160,160,0.9)";
  const TITLE_COLOR = "rgba(120,120,120,0.75)";

  const yCount  = numLayers;
  const yStride = niceInterval(Math.max(1, Math.ceil(yCount / 10)));
  ctx.fillStyle     = LABEL_COLOR;
  ctx.font          = `${10 * s}px monospace`;
  ctx.textAlign     = "right";
  ctx.textBaseline  = "middle";
  for (let yi = 0; yi < yCount; yi += yStride) {
    ctx.fillText(layerKeys[yi], lMargin - 4 * s, tMargin + yi * cSlot + cSize / 2);
  }
  if ((yCount - 1) % yStride !== 0) {
    ctx.fillText(layerKeys[yCount - 1], lMargin - 4 * s, tMargin + (yCount - 1) * cSlot + cSize / 2);
  }

  ctx.save();
  ctx.translate(8 * s, tMargin + gridH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillStyle    = TITLE_COLOR;
  ctx.font         = `${11 * s}px sans-serif`;
  ctx.textAlign    = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(axisLabels.layer, 0, 0);
  ctx.restore();

  const xCount  = numChannels;
  const xStride = niceInterval(Math.max(1, Math.ceil(xCount / 12)));
  ctx.fillStyle     = LABEL_COLOR;
  ctx.font          = `${10 * s}px monospace`;
  ctx.textAlign     = "center";
  ctx.textBaseline  = "top";
  for (let xi = 0; xi < xCount; xi += xStride) {
    ctx.fillText(String(capturedChannels[xi] ?? xi), lMargin + xi * cSlot + cSize / 2, tMargin + gridH + 3 * s);
  }
  if ((xCount - 1) % xStride !== 0) {
    ctx.fillText(String(capturedChannels[xCount - 1] ?? xCount - 1), lMargin + (xCount - 1) * cSlot + cSize / 2, tMargin + gridH + 3 * s);
  }

  ctx.fillStyle    = TITLE_COLOR;
  ctx.font         = `${11 * s}px sans-serif`;
  ctx.textAlign    = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(axisLabels.channelAxis, lMargin + gridW / 2, canvas.height);

  return { cellSlot: cSlot, leftMargin: lMargin, topMargin: tMargin, numLayers, numChannels, layerKeys, capturedChannels, clampMax };
}

type TooltipState = {
  clientX: number;
  clientY: number;
  layerKey: string;
  channelIdx: number;
  value: number | null;
  normalized: number;
  pinned: boolean;
};

function KatexDisplay({ latex }: { latex: string }): ReactElement {
  return (
    <span
      className="block overflow-x-auto text-ui-11"
      dangerouslySetInnerHTML={{
        __html: katex.renderToString(latex, { throwOnError: false, displayMode: true }),
      }}
    />
  );
}

interface OverlayConfig {
  key: OverlayKey;
  label: TranslationKey;
  color: string;
  latex: string;
  description: TranslationKey;
}

const OVERLAY_CONFIGS: OverlayConfig[] = [
  {
    key: "dead",
    label: "studio.interpretability.dead",
    color: "rgb(96,165,250)",
    latex: String.raw`\max_t(\bar{a}_t) < \varepsilon,\quad \varepsilon = 0.01`,
    description: "studio.interpretability.heatmap.deadDescription",
  },
  {
    key: "constant",
    label: "studio.interpretability.constant",
    color: "rgb(251,146,60)",
    latex: String.raw`CV \equiv \sigma/\mu < 0.05`,
    description: "studio.interpretability.heatmap.constantDescription",
  },
  {
    key: "onset_dead",
    label: "studio.interpretability.onsetDead",
    color: "rgb(147,51,234)",
    latex: String.raw`\bar{a}_0 \geq \varepsilon \;\wedge\; \bar{a}_t < \varepsilon`,
    description: "studio.interpretability.heatmap.onsetDeadDescription",
  },
];

function ModePill({
  label,
  active,
  onClick,
  latex,
  description,
  color,
}: {
  label: string;
  active: boolean;
  onClick: () => void;
  latex: string;
  description: string;
  color: string;
}): ReactElement {
  const tint = (alpha: number) => color.replace("rgb", "rgba").replace(")", `, ${alpha})`);

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          aria-pressed={active}
          onClick={onClick}
          style={active ? { borderColor: tint(0.5), backgroundColor: tint(0.15), color } : undefined}
          className={cn(
            "inline-flex cursor-pointer items-center gap-1 rounded-full border px-2 py-0.5 text-ui-10 font-medium transition-colors select-none",
            !active && "border-border/50 text-muted-foreground hover:text-foreground hover:border-border",
          )}
        >
          <span
            className="inline-block h-1.5 w-1.5 rounded-full shrink-0"
            style={{ backgroundColor: active ? color : "currentColor" }}
          />
          {label}
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" className="max-w-[calc(300px*var(--ui-space-scale,1))] p-3">
        <div className="flex flex-col gap-1.5">
          <KatexDisplay latex={latex} />
          <p className="text-xs text-muted-foreground leading-relaxed">{description}</p>
        </div>
      </TooltipContent>
    </Tooltip>
  );
}

function HeatmapCanvas({
  values,
  capturedChannels,
  pinnedChannels,
  activeOverlays,
  overlaySets,
  expanded = false,
  outlierBlend = false,
}: {
  values: LayerValues;
  capturedChannels: number[];
  pinnedChannels: ReadonlySet<number>;
  activeOverlays: Set<OverlayKey>;
  overlaySets: OverlaySets;
  expanded?: boolean;
  outlierBlend?: boolean;
}): ReactElement {
  const canvasRef         = useRef<HTMLCanvasElement>(null);
  const wrapperRef        = useRef<HTMLDivElement>(null);
  const layoutRef         = useRef<HeatmapLayout | null>(null);
  const imperativeDrawRef = useRef<(() => void) | null>(null);
  const [tooltip, setTooltip] = useState<TooltipState | null>(null);
  const t = useT();
  const axisLabels = useMemo<AxisLabels>(
    () => ({
      layer: t("studio.interpretability.layer"),
      channelAxis: t("studio.interpretability.heatmap.axisChannel"),
    }),
    [t],
  );
  const isDark = useIsDark();
  const palette        = isDark ? PALETTE_DARK         : PALETTE_LIGHT;
  const tooltipPalette = isDark ? TOOLTIP_PALETTE_DARK : TOOLTIP_PALETTE_LIGHT;
  const outlierColor   = outlierBlend
    ? (isDark ? OUTLIER_BLEND_DARK  : OUTLIER_BLEND_LIGHT)
    : (isDark ? OUTLIER_COLOR_DARK  : OUTLIER_COLOR_LIGHT);

  useEffect(() => {
    function draw() {
      const canvas = canvasRef.current;
      if (!canvas) return;

      const cw = wrapperRef.current?.offsetWidth ?? 0;
      let physicalScale = 1;
      if (cw > 0) {
        const lKeys   = Object.keys(values);
        const numLays = lKeys.length;
        const numCh   = capturedChannels.length || values[lKeys[0]]?.length || 1;
        const naturalW = LEFT_MARGIN + numCh   * CELL_SLOT;
        const naturalH = numLays    * CELL_SLOT + BOTTOM_MARGIN + TOP_MARGIN;
        const maxH     = expanded ? window.innerHeight * 0.65 : window.innerHeight * 0.4;
        const visualScale = Math.min(cw / naturalW, maxH / naturalH, 8);
        const dpr         = window.devicePixelRatio || 1;
        physicalScale     = visualScale * dpr;
        canvas.style.width  = `${Math.round(naturalW * visualScale)}px`;
        canvas.style.height = `${Math.round(naturalH * visualScale)}px`;
      }

      layoutRef.current = drawHeatmap(
        canvas, values, capturedChannels, outlierColor, palette,
        activeOverlays, overlaySets, axisLabels, physicalScale, pinnedChannels,
      );
    }
    imperativeDrawRef.current = draw;
    draw();
  }, [values, capturedChannels, pinnedChannels, outlierColor, palette, activeOverlays, overlaySets, expanded, axisLabels]);

  useEffect(() => {
    const el = wrapperRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => imperativeDrawRef.current?.());
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      const canvas = e.currentTarget;
      const layout = layoutRef.current;
      if (!layout) return;

      const rect   = canvas.getBoundingClientRect();
      const scaleX = canvas.width  / rect.width;
      const scaleY = canvas.height / rect.height;
      const cx = (e.clientX - rect.left) * scaleX;
      const cy = (e.clientY - rect.top)  * scaleY - layout.topMargin;

      const li = Math.floor(cy / layout.cellSlot);
      const ci = Math.floor((cx - layout.leftMargin) / layout.cellSlot);

      if (li < 0 || li >= layout.numLayers || ci < 0 || ci >= layout.numChannels) {
        setTooltip(null);
        return;
      }

      const layerKey   = layout.layerKeys[li];
      const layerVals  = values[layerKey];
      if (!layerVals || ci >= layerVals.length) { setTooltip(null); return; }

      const value      = layerVals[ci];
      const isOutlier  = value !== null && value > layout.clampMax;
      const normalized = value === null ? 0 : isOutlier ? -1 : value / layout.clampMax;
      const channelIdx = layout.capturedChannels[ci] ?? ci;

      setTooltip({
        clientX: e.clientX, clientY: e.clientY, layerKey, channelIdx, value, normalized,
        pinned: pinnedChannels.has(channelIdx),
      });
    },
    [values, pinnedChannels],
  );

  const handleMouseLeave = useCallback(() => setTooltip(null), []);

  return (
    <>
      <div ref={wrapperRef} className="w-full overflow-hidden">
        <canvas
          ref={canvasRef}
          className="block cursor-crosshair"
          style={{ imageRendering: "auto" }}
          onMouseMove={handleMouseMove}
          onMouseLeave={handleMouseLeave}
        />
      </div>

      {tooltip && createPortal(
        <div
          style={{
            position:      "fixed",
            left:          tooltip.clientX + 14,
            top:           tooltip.clientY - 10,
            pointerEvents: "none",
            zIndex:        9999,
          }}
          className="rounded-lg border border-border/60 bg-popover text-popover-foreground px-2.5 py-1.5 shadow-lg"
        >
          <div className="flex flex-col gap-0.5 text-ui-11">
            <div className="flex items-center justify-between gap-4">
              <span className="text-muted-foreground">{t("studio.interpretability.layer")}</span>
              <span className="font-mono font-medium tabular-nums">{tooltip.layerKey}</span>
            </div>
            <div className="flex items-center justify-between gap-4">
              <span className="text-muted-foreground">{t("studio.interpretability.heatmap.channel")}</span>
              <span className="font-mono font-medium tabular-nums">{tooltip.channelIdx}</span>
            </div>
            <div className="mt-0.5 border-t border-border/40 pt-1 flex items-center justify-between gap-4">
              <span className="text-muted-foreground">{t("studio.interpretability.heatmap.value")}</span>
              <span
                className="font-mono font-semibold tabular-nums"
                style={{ color: tooltip.value === null ? undefined : tooltip.normalized < 0 ? outlierColor : paletteColor(tooltip.normalized, tooltipPalette) }}
              >
                {tooltip.value === null ? t("studio.interpretability.heatmap.missingValue") : tooltip.value.toFixed(4)}{tooltip.normalized < 0 ? " ↑" : ""}
              </span>
            </div>
            {tooltip.pinned && (
              <div className="text-ui-10" style={{ color: outlierColor }}>
                ▼ {t("studio.interpretability.heatmap.pinned")}
              </div>
            )}
          </div>
        </div>,
        document.body,
      )}
    </>
  );
}

function ColorLegend({
  outlierBlend = false,
  onToggleBlend,
  showPinned = false,
}: {
  outlierBlend?: boolean;
  onToggleBlend?: () => void;
  showPinned?: boolean;
}): ReactElement {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const t = useT();
  const isDark = useIsDark();
  const palette = isDark ? PALETTE_DARK : PALETTE_LIGHT;
  const outlierBody = t("studio.interpretability.heatmap.outlierBody").split("{p99}");
  const [blendBefore, blendAfter] = t("studio.interpretability.heatmap.outlierBlendHint").split("{click}");
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    canvas.width = canvas.offsetWidth || 200;
    canvas.height = 8;
    const grad = ctx.createLinearGradient(0, 0, canvas.width, 0);
    grad.addColorStop(0, paletteColor(0, palette));
    grad.addColorStop(1, paletteColor(1, palette));
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }, [isDark, palette]);

  const swatchColor = outlierBlend
    ? (isDark ? OUTLIER_BLEND_DARK  : OUTLIER_BLEND_LIGHT)
    : (isDark ? OUTLIER_COLOR_DARK  : OUTLIER_COLOR_LIGHT);

  return (
    <div className="flex items-center gap-2">
      <span className="text-ui-10 text-muted-foreground">{t("studio.interpretability.heatmap.low")}</span>
      <canvas ref={canvasRef} className="h-2 flex-1 rounded-full" />
      <span className="text-ui-10 text-muted-foreground">{t("studio.interpretability.heatmap.high")}</span>
      <span className="mx-1 text-ui-10 text-muted-foreground/50">·</span>
      <span
        className="inline-block h-2 w-2 rounded-sm flex-shrink-0"
        style={{ backgroundColor: swatchColor }}
      />
      <Tooltip>
        <TooltipTrigger asChild>
          <button
            type="button"
            onClick={onToggleBlend}
            className={cn(
              "inline-flex cursor-pointer items-center rounded-full border px-1.5 py-0.5 text-ui-10 font-medium select-none transition-colors",
              outlierBlend
                ? "border-orange-400/60 bg-orange-400/20 text-orange-400"
                : "border-current/20 bg-muted text-muted-foreground hover:text-foreground",
            )}
          >
            {t("studio.interpretability.heatmap.outlier")}
          </button>
        </TooltipTrigger>
        <TooltipContent className="max-w-[calc(260px*var(--ui-space-scale,1))]">
          <p className="font-medium mb-1">{t("studio.interpretability.heatmap.outlierTitle")}</p>
          <p className="text-xs/relaxed font-normal">
            {outlierBody.map((part, i) => (
              <span key={i}>
                {i > 0 && <code className="font-mono">p99</code>}
                {part}
              </span>
            ))}
          </p>
          <p className="text-xs/relaxed font-normal mt-1.5 border-t border-border/40 pt-1.5">
            {blendBefore}
            <span className="font-medium">{t("studio.interpretability.heatmap.outlierBlendClick")}</span>
            {blendAfter}
          </p>
        </TooltipContent>
      </Tooltip>
      {showPinned && (
        <>
          <span className="mx-1 text-ui-10 text-muted-foreground/50">·</span>
          <Tooltip>
            <TooltipTrigger asChild>
              <span className="cursor-default whitespace-nowrap text-ui-10 text-muted-foreground select-none">
                <span style={{ color: swatchColor }}>▼</span> {t("studio.interpretability.heatmap.pinned")}
              </span>
            </TooltipTrigger>
            <TooltipContent className="max-w-[calc(260px*var(--ui-space-scale,1))]">
              <p className="text-xs/relaxed font-normal">{t("studio.interpretability.heatmap.pinnedBody")}</p>
            </TooltipContent>
          </Tooltip>
        </>
      )}
    </div>
  );
}

function ReplayControls({
  replay,
  currentStep,
}: {
  replay: Replay;
  currentStep: number;
}): ReactElement {
  const t = useT();
  const { playing, speed, loop, stepIndex, totalSteps } = replay;

  if (totalSteps === 0) return <></>;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-2">
        <Button size="sm" variant="outline" className="h-6 w-16 text-ui-11" onClick={replay.toggle}>
          {playing ? `⏸ ${t("studio.interpretability.replay.pause")}` : `▶ ${t("studio.interpretability.replay.play")}`}
        </Button>
        <input
          type="range"
          min={0}
          max={Math.max(0, totalSteps - 1)}
          value={stepIndex}
          onChange={(e) => replay.seek(Number(e.target.value))}
          className="h-1 flex-1 cursor-pointer accent-primary"
        />
        <span className="min-w-[calc(4rem*var(--ui-space-scale,1))] text-right text-ui-11 tabular-nums text-muted-foreground">
          {t("studio.interpretability.step", { step: currentStep })}
        </span>
      </div>
      <div className="flex items-center gap-1.5">
        <span className="text-ui-10 text-muted-foreground">{t("studio.interpretability.replay.speed")}</span>
        {REPLAY_SPEEDS.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => replay.setSpeed(s)}
            className={cn(
              "rounded px-1.5 py-0.5 text-ui-10 font-medium transition-colors",
              speed === s ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground",
            )}
          >
            {s}×
          </button>
        ))}
        <button
          type="button"
          title={loop ? t("studio.interpretability.replay.loopOn") : t("studio.interpretability.replay.loopOff")}
          aria-pressed={loop}
          onClick={replay.toggleLoop}
          className={cn(
            "ml-1 rounded p-0.5 text-ui-12 leading-none transition-colors",
            loop ? "text-primary" : "text-muted-foreground hover:text-foreground",
          )}
        >
          <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" className="h-3.5 w-3.5">
            <path d="M4 12a6 6 0 1 0 1.5-3.9" />
            <polyline points="1 6 4 8 5.5 5.5" />
          </svg>
        </button>
      </div>
    </div>
  );
}

export function NeuronHeatmapSection({
  isTraining,
  records,
}: {
  isTraining: boolean;
  /** At least one. */
  records: ActivationRecord[];
}): ReactElement {
  const t = useT();
  const lastIndex = records.length - 1;
  // null follows the newest snapshot, as a live run always does.
  const [picked, setPicked] = useState<number | null>(null);
  const stepIndex = isTraining || picked === null ? lastIndex : Math.min(picked, lastIndex);
  // Inline and expanded controls drive this one player.
  const replay = useReplay({
    stepIndex,
    totalSteps: records.length,
    onStepChange: setPicked,
    enabled: !isTraining,
  });
  const record = records[stepIndex];
  const pinned = useMemo(() => new Set(record.pinned), [record]);

  const [expanded,     setExpanded]     = useState(false);
  const [outlierBlend, setOutlierBlend] = useState(false);
  const [activeOverlays, setActiveOverlays] = useState<Set<OverlayKey>>(new Set());

  const toggleOverlay = (key: OverlayKey) => {
    setActiveOverlays((prev) => {
      const next = new Set(prev);
      if (!next.delete(key)) next.add(key);
      return next;
    });
  };
  const overlaySets = useMemo(
    () => computeOverlaySets(records, stepIndex),
    [records, stepIndex],
  );
  const size = {
    layers: Object.keys(record.layers).length,
    channels: record.channels.length,
  };

  const body = (large: boolean) => (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-1.5">
        {OVERLAY_CONFIGS.map((ov) => (
          <ModePill
            key={ov.key}
            label={t(ov.label)}
            active={activeOverlays.has(ov.key)}
            onClick={() => toggleOverlay(ov.key)}
            latex={ov.latex}
            description={t(ov.description)}
            color={ov.color}
          />
        ))}
      </div>
      <HeatmapCanvas
        values={record.layers}
        capturedChannels={record.channels}
        pinnedChannels={pinned}
        activeOverlays={activeOverlays}
        overlaySets={overlaySets}
        outlierBlend={outlierBlend}
        expanded={large}
      />
      <ColorLegend
        outlierBlend={outlierBlend}
        onToggleBlend={() => setOutlierBlend((v) => !v)}
        showPinned={pinned.size > 0}
      />
      {!isTraining && records.length > 1 && (
        <ReplayControls replay={replay} currentStep={record.step} />
      )}
    </div>
  );

  return (
    <Card size="sm" className="shadow-border border border-border/60 bg-card/90 backdrop-blur-sm">
      <CardHeader className="pb-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            <CardTitle className="text-sm ml-1">{t("studio.interpretability.heatmap.title")}</CardTitle>
            <span className="rounded border border-border/60 px-2 py-0.5 text-ui-10 leading-none text-muted-foreground whitespace-nowrap">
              {t("studio.interpretability.heatmap.sizeShort", size)}
            </span>
          </div>
          <div className="flex items-center gap-2">
            {isTraining && (
              <span className="flex items-center gap-1 text-ui-10 tabular-nums text-muted-foreground">
                <span className="inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-primary" />
                {t("studio.interpretability.step", { step: record.step })}
              </span>
            )}
            <button
              type="button"
              onClick={() => setExpanded(true)}
              className="rounded p-1 text-muted-foreground opacity-40 transition-opacity hover:opacity-100 hover:bg-muted/60 hover:text-foreground focus:opacity-100"
              title={t("studio.interpretability.heatmap.expandAria")}
              aria-label={t("studio.interpretability.heatmap.expandAria")}
            >
              <HugeiconsIcon icon={ArrowExpandDiagonal01Icon} className="size-3.5" />
            </button>
          </div>
        </div>
      </CardHeader>
      <CardContent>{body(false)}</CardContent>

      <Dialog open={expanded} onOpenChange={setExpanded}>
        <DialogContent className="w-[90vw] max-w-none sm:max-w-none">
          <DialogHeader>
            <DialogTitle className="font-bold">
              {t("studio.interpretability.heatmap.title")}
              <span className="ml-2 text-sm font-normal text-muted-foreground">
                {t("studio.interpretability.heatmap.size", size)}
              </span>
            </DialogTitle>
          </DialogHeader>
          {body(true)}
        </DialogContent>
      </Dialog>
    </Card>
  );
}
