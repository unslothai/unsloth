// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { LazyImportBoundary } from "@/components/lazy-import-boundary";
import {
  FLOATING_PANEL_POSITION_KEYS,
  desiredPanelHeight,
  isDegenerateBox,
  type PanelResizeOptions,
  type ResizeEdges,
  resizedWidth,
} from "@/hooks/floating-panel-position";
import { useFloatingPanelLayout } from "@/hooks/use-floating-panel-layout";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { FIND_PORTAL_ATTRIBUTE } from "@/features/find-in-page/lib/find-attributes";

import { useMonitorOverlayStore } from "@/features/settings/stores/monitor-overlay-store";
import { monitorRefreshMs } from "./monitor-refresh";
import { holdsModelsInVram, npuActive, npuCard, vramCards } from "./monitor-cards";
import { MeterRow, MemoryShareBar } from "./monitor-memory";
import { displayedInferenceCards, poolSplit } from "./monitor-share";
import type { LoadedModelEntry } from "@/features/loaded-models";
import { useNpuStatus } from "@/features/npu";
import { useCornerCardFrameStore } from "@/features/settings/stores/monitor-frame-store";
import { gpuMemoryDisplay } from "@/hooks/gpu-memory-display";
import { gpuMemoryTotalsGb, resolveGpuVramUsedGb } from "@/hooks/gpu-vram";
import { useChatSettingsWidth } from "@/hooks/use-chat-settings-width";
import { useIsMobile } from "@/hooks/use-mobile";
import { useSidebarPin } from "@/hooks/use-sidebar-pin";
import { useSidebarWidth } from "@/hooks/use-sidebar-width";
import {
  aggregateGpuMemoryTotalGb,
  type GpuDevice,
  useSystemInfo,
} from "@/hooks/use-system";
import { useT } from "@/i18n";
import {
  useFloatingPanelOrderStore,
  useFloatingPanelZIndex,
} from "@/lib/floating-panel-order";
import { cn } from "@/lib/utils";
import { useRouterState } from "@tanstack/react-router";
import { AnimatePresence, motion } from "motion/react";
import {
  type CSSProperties,
  lazy,
  type PointerEvent,
  type ReactNode,
  Suspense,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";

import {
  formatGiB,
  formatGiBUsage,
  formatPower,
  formatTemperature,
  type GpuTelemetryRow,
  gpuTelemetryByDevice,
  selectedDetailMetrics,
  swapUsage,
  temperatureLevel,
  usageLevel,
} from "./monitor-details";
import {
  FLOATING_MONITOR_WIDTH,
  floatingMonitorConstraintStyle,
  clampMonitorScale,
  clampResizeWidthToHeight,
  cornerScale,
  createMonitorScaleSyncState,
  FLOATING_MONITOR_SCALE_MAX,
  FLOATING_MONITOR_SCALE_MIN,
  getFloatingMonitorLayout,
  resetMonitorScaleSyncState,
  stepMonitorScaleSync,
} from "./floating-monitor-layout";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { Cancel01Icon, DragDropVerticalIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { ChipIcon } from "@/lib/hugeicons-derived";
import { useTemperatureUnit } from "@/lib/temperature-unit";

function clampPercent(value: number): number {
  return Math.max(0, Math.min(100, value));
}

const ICON_BUTTON_CLASS =
  "flex size-6 shrink-0 items-center justify-center rounded-full transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(7%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";

function MonitorSection({
  title,
  testId,
  children,
}: {
  title: string;
  testId?: string;
  children?: ReactNode;
}) {
  return (
    <div className="flex flex-col gap-2.5 border-t border-border/60 pt-3" data-testid={testId}>
      <div
        className="-mb-1 truncate text-ui-11 font-medium leading-4 text-muted-foreground"
        title={title}
      >
        {title}
      </div>
      {children}
    </div>
  );
}

// A busy GPU is the normal case: only heat warns.
function TelemetryRows({ row }: { row: GpuTelemetryRow }) {
  const t = useT();
  const temperatureUnit = useTemperatureUnit();
  return (
    <>
      {row.loadPct !== null && (
        <MeterRow
          label={t("settings.resources.liveMonitor.gpuLoad")}
          hint={t("settings.resources.liveMonitor.gpuLoadHint")}
          readout={`${Math.round(row.loadPct)}%`}
          percent={row.loadPct}
          compact={true}
        />
      )}
      {row.temperatureC !== null && (
        <MeterRow
          label={t("settings.resources.liveMonitor.temperature")}
          hint={t("settings.resources.liveMonitor.temperatureHint")}
          readout={formatTemperature(row.temperatureC, temperatureUnit)}
          percent={row.temperatureC}
          level={temperatureLevel(row.temperatureC)}
          compact={true}
        />
      )}
      {row.powerDrawW !== null && (
        <MeterRow
          label={t("settings.resources.liveMonitor.power")}
          hint={t("settings.resources.liveMonitor.powerHint")}
          readout={formatPower(
            row.powerDrawW,
            row.powerPct !== null ? row.powerLimitW : null,
          )}
          percent={row.powerPct ?? undefined}
          compact={true}
        />
      )}
    </>
  );
}

const TELEMETRY_LINE_TEXT = {
  ok: undefined,
  warm: "text-amber-600 dark:text-amber-400",
  hot: "text-[#df4530] dark:text-[#ef5b40]",
} as const;

function TelemetryLine({ row }: { row: GpuTelemetryRow }) {
  const t = useT();
  const temperatureUnit = useTemperatureUnit();
  const parts = [
    row.loadPct !== null && {
      key: "load",
      title: t("settings.resources.liveMonitor.gpuLoad"),
      text: `${Math.round(row.loadPct)}%`,
    },
    row.temperatureC !== null && {
      key: "temperature",
      title: t("settings.resources.liveMonitor.temperature"),
      text: formatTemperature(row.temperatureC, temperatureUnit),
      className: TELEMETRY_LINE_TEXT[temperatureLevel(row.temperatureC)],
    },
    row.powerDrawW !== null && {
      key: "power",
      title: t("settings.resources.liveMonitor.power"),
      text: formatPower(row.powerDrawW, null),
    },
  ].filter((part) => part !== false);
  return (
    <div className="flex gap-3 tabular-nums" data-testid="floating-monitor-gpu-details">
      {parts.map((part) => (
        <span key={part.key} title={part.title} className={part.className}>
          {part.text}
        </span>
      ))}
    </div>
  );
}

const MAX_CARD_SECTIONS = 2;

const MonitorLoadedModels = lazy(() => import("./monitor-loaded-models"));

const BACKGROUND_DRAG_EXCLUDED =
  'button, a, input, select, textarea, [role="button"], [data-testid="floating-monitor-resize"]';

const RESIZE_HANDLES: { edge: string; edges: ResizeEdges; className: string }[] = [
  { edge: "w", edges: { x: -1, y: 0 }, className: "inset-y-0 left-0 w-1.5 cursor-ew-resize" },
  { edge: "e", edges: { x: 1, y: 0 }, className: "inset-y-0 right-0 w-1.5 cursor-ew-resize" },
  { edge: "nw", edges: { x: -1, y: -1 }, className: "left-0 top-0 z-20 size-3 cursor-nwse-resize" },
  { edge: "se", edges: { x: 1, y: 1 }, className: "bottom-0 right-0 z-20 size-5 cursor-nwse-resize" },
  { edge: "ne", edges: { x: 1, y: -1 }, className: "right-0 top-0 z-20 size-3 cursor-nesw-resize" },
  { edge: "sw", edges: { x: -1, y: 1 }, className: "bottom-0 left-0 z-20 size-5 cursor-nesw-resize" },
];

const MONITOR_RESIZE = {
  minWidth: 232,
  maxWidth: 520,
  // w-64, in the root font size Studio's text scale sets.
  defaultWidth: () =>
    16 * Number.parseFloat(getComputedStyle(document.documentElement).fontSize),
  storageKey: FLOATING_PANEL_POSITION_KEYS.liveMonitorWidth,
};

// Renamed on the container so the card can multiply them without a cycle.
const MONITOR_SCALE_BASE = {
  "--monitor-font-scale": "var(--ui-font-scale, 1)",
  "--monitor-space-scale": "var(--ui-space-scale, 1)",
} as CSSProperties;

function monitorScaleStyle(scale: number): CSSProperties {
  return {
    "--ui-font-scale": `calc(var(--monitor-font-scale, 1) * ${scale})`,
    "--ui-space-scale": `calc(var(--monitor-space-scale, 1) * ${scale})`,
    "--spacing": "calc(0.25rem * var(--ui-space-scale, 1))",
  } as CSSProperties;
}

function clearMonitorScaleStyle(monitor: HTMLElement | null): void {
  if (!monitor) return;
  for (const name of Object.keys(monitorScaleStyle(1))) {
    monitor.style.removeProperty(name);
  }
}

function readStoredNumber(key: string): number | null {
  try {
    const raw = localStorage.getItem(key);
    const value = raw === null ? Number.NaN : Number(raw);
    return Number.isFinite(value) && value > 0 ? value : null;
  } catch {
    return null;
  }
}

function storeNumber(key: string, value: number | null): void {
  try {
    if (value === null) {
      localStorage.removeItem(key);
    } else {
      localStorage.setItem(key, String(value));
    }
  } catch {
    // Storage blocked.
  }
}

interface ResizeGesture {
  startX: number;
  width: number;
  scale: number;
  edges: ResizeEdges;
  min: number;
  max: number;
}

function initialScale(uiSpaceScale: number): number {
  const stored = readStoredNumber(FLOATING_PANEL_POSITION_KEYS.liveMonitorScale);
  if (stored !== null) {
    storeNumber(FLOATING_PANEL_POSITION_KEYS.liveMonitorWidth, null);
    return clampMonitorScale(stored);
  }
  const width = readStoredNumber(FLOATING_PANEL_POSITION_KEYS.liveMonitorWidth);
  if (width === null) {
    return 1;
  }
  const scale = clampMonitorScale(width / (MONITOR_RESIZE.defaultWidth() * uiSpaceScale));
  storeNumber(FLOATING_PANEL_POSITION_KEYS.liveMonitorScale, scale);
  storeNumber(FLOATING_PANEL_POSITION_KEYS.liveMonitorWidth, null);
  return scale;
}

interface FloatingMonitorPanelProps {
  dockedBesideRunSettings: boolean;
  onClose: () => void;
  settingsWidth: number;
  onRenderedWidth: (width: number) => void;
  suppressed: boolean;
  systemInfo: ReturnType<typeof useSystemInfo>;
  uiSpaceScale: number;
}
function FloatingMonitorPanel({
  dockedBesideRunSettings,
  onClose,
  onRenderedWidth,
  settingsWidth,
  suppressed,
  systemInfo,
  uiSpaceScale,
}: FloatingMonitorPanelProps) {
  const t = useT();
  const [constraintsElement, setConstraintsElement] =
    useState<HTMLDivElement | null>(null);
  const cornerCard = useCornerCardFrameStore((state) => state.frame);
  const [initialPreferredScale] = useState(() => initialScale(uiSpaceScale));
  const preferredScaleRef = useRef(initialPreferredScale);
  const [scale, setScale] = useState(initialPreferredScale);
  const scaleRef = useRef(scale);
  const scaleSyncStateRef = useRef(createMonitorScaleSyncState());
  const uiSpaceScaleRef = useRef(uiSpaceScale);
  uiSpaceScaleRef.current = uiSpaceScale;
  const gestureRef = useRef<ResizeGesture | null>(null);
  // The hook keeps this reference, so limits are updated in place.
  const [resizeOptions] = useState<PanelResizeOptions>(() => ({
    ...MONITOR_RESIZE,
    // w-64 follows the Interface scale; the root font size does not.
    defaultWidth: () =>
      MONITOR_RESIZE.defaultWidth() * uiSpaceScaleRef.current * scaleRef.current,
  }));
  const {
    monitorRef,
    scrollRef,
    contentRef,
    layout,
    startDrag,
    updateDrag,
    finishDrag,
    resetPosition,
    nudge,
    width,
    startResize,
    updateResize,
    finishResize,
    resetWidth,
  } = useFloatingPanelLayout(
    constraintsElement,
    dockedBesideRunSettings || suppressed,
    suppressed,
    undefined,
    FLOATING_PANEL_POSITION_KEYS.liveMonitor,
    cornerCard,
    resizeOptions,
  );

  resizeOptions.constrainWidthForHeight = ({
    width: candidateWidth,
    startWidth,
    naturalHeight,
    availableHeight,
    minWidth,
    maxWidth,
  }) => {
    const constrained = clampResizeWidthToHeight({
      candidateWidth,
      startWidth,
      naturalHeight,
      availableHeight,
      minWidth,
      maxWidth,
    });
    const gesture = gestureRef.current;
    const monitor = monitorRef.current;
    if (gesture && monitor && constrained < candidateWidth) {
      const next = cornerScale(gesture.scale, gesture.width, constrained);
      for (const [name, value] of Object.entries(monitorScaleStyle(next))) {
        monitor.style.setProperty(name, String(value));
      }
      scaleRef.current = next;
      setScale(next);
    }
    return constrained;
  };

  function beginResize(event: PointerEvent<HTMLElement>, edges: ResizeEdges) {
    const monitor = monitorRef.current;
    gestureRef.current = null;
    if (event.button === 0 && monitor && constraintsElement && edges.x !== 0) {
      const box = monitor.getBoundingClientRect();
      const bounds = constraintsElement.getBoundingClientRect();
      const room = edges.x === -1 ? box.right - bounds.left : bounds.right - box.left;
      const defaultPerScale = MONITOR_RESIZE.defaultWidth() * uiSpaceScaleRef.current;
      const perScale =
        Number.isFinite(defaultPerScale) && defaultPerScale > 0
          ? defaultPerScale
          : box.width / scaleRef.current;
      resizeOptions.minWidth = perScale * FLOATING_MONITOR_SCALE_MIN;
      resizeOptions.maxWidth = perScale * FLOATING_MONITOR_SCALE_MAX;
      gestureRef.current = {
        startX: event.clientX,
        width: box.width,
        scale: scaleRef.current,
        edges,
        min: resizeOptions.minWidth,
        max: Math.min(resizeOptions.maxWidth, room),
      };
      if (scrollRef.current) {
        scrollRef.current.style.overflowY = "hidden";
      }
    }
    startResize(event, edges);
  }

  // Scale the node before the hook measures it, or a scrollbar flashes.
  function moveResize(event: PointerEvent<HTMLElement>) {
    const gesture = gestureRef.current;
    const monitor = monitorRef.current;
    if (gesture && monitor) {
      const width = resizedWidth(gesture, event.clientX - gesture.startX, {
        min: gesture.min,
        max: gesture.max,
      });
      const next = cornerScale(gesture.scale, gesture.width, width);
      for (const [name, value] of Object.entries(monitorScaleStyle(next))) {
        monitor.style.setProperty(name, String(value));
      }
      scaleRef.current = next;
      setScale(next);
    }
    updateResize(event);
  }

  function endResize(event: PointerEvent<HTMLElement>) {
    const gesture = gestureRef.current;
    const scaled = gesture !== null;
    gestureRef.current = null;
    if (scrollRef.current) {
      scrollRef.current.style.overflowY = "";
    }
    finishResize(event);
    if (scaled) {
      resetMonitorScaleSyncState(scaleSyncStateRef.current);
      if (scaleRef.current !== gesture.scale) {
        preferredScaleRef.current = scaleRef.current;
        storeNumber(FLOATING_PANEL_POSITION_KEYS.liveMonitorScale, preferredScaleRef.current);
      }
      // A stored width is clamped on restore without the Interface scale; the scaled w-64 matches it.
      resetWidth();
    }
  }

  function resetSize() {
    preferredScaleRef.current = 1;
    scaleRef.current = 1;
    resetMonitorScaleSyncState(scaleSyncStateRef.current);
    setScale(1);
    storeNumber(FLOATING_PANEL_POSITION_KEYS.liveMonitorScale, null);
    clearMonitorScaleStyle(monitorRef.current);
    resetWidth();
  }

  useLayoutEffect(() => {
    const monitor = monitorRef.current;
    const constraints = constraintsElement;
    if (!(monitor && constraints) || suppressed) {
      return;
    }
    const syncEffectiveScale = () => {
      if (gestureRef.current) {
        return;
      }
      const constraintsBox = constraints.getBoundingClientRect();
      if (isDegenerateBox(constraintsBox)) {
        return;
      }
      const monitorBox = monitor.getBoundingClientRect();
      const naturalHeight = desiredPanelHeight(
        monitorBox.height,
        scrollRef.current,
        contentRef.current,
      );
      const next = stepMonitorScaleSync(scaleSyncStateRef.current, {
        preferredScale: preferredScaleRef.current,
        currentScale: scaleRef.current,
        baseWidth: MONITOR_RESIZE.defaultWidth() * uiSpaceScaleRef.current,
        naturalHeight,
        constraintsWidth: constraintsBox.width,
        constraintsHeight: constraintsBox.height,
      });
      if (next !== null) {
        scaleRef.current = next;
        setScale(next);
      }
    };
    syncEffectiveScale();
    const observer = new ResizeObserver(syncEffectiveScale);
    observer.observe(constraints);
    if (contentRef.current) {
      observer.observe(contentRef.current);
    }
    return () => observer.disconnect();
  }, [constraintsElement, contentRef, monitorRef, scrollRef, suppressed, uiSpaceScale]);

  // offsetWidth, not the bounding rect: a drag's transform skews the rect.
  useEffect(() => {
    const monitor = monitorRef.current;
    if (!monitor) {
      return;
    }
    const measure = () => onRenderedWidth(monitor.offsetWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(monitor);
    return () => observer.disconnect();
  }, [monitorRef, onRenderedWidth]);

  const scaleStyle = scale === 1 ? undefined : monitorScaleStyle(scale);

  const zIndex = useFloatingPanelZIndex("resource-monitor");
  const raisePanel = useFloatingPanelOrderStore((state) => state.raise);

  useEffect(() => {
    raisePanel("resource-monitor");
  }, [raisePanel]);

  const ramTotal = systemInfo.memory?.total_gb ?? 0;
  const ramAvailable = systemInfo.memory?.available_gb ?? 0;
  const ramUsed = Math.max(0, ramTotal - ramAvailable);
  const ramPercent = clampPercent(systemInfo.memory?.percent_used ?? 0);
  // The placeholder's zeros are not a reading: loading or a failed first request shows "--".
  const ramKnown = systemInfo.status === "ready";
  const stale = systemInfo.stale === true;
  const swap = ramKnown
    ? swapUsage(systemInfo.memory?.swap_used_gb, systemInfo.memory?.swap_total_gb)
    : null;

  const displayedGpu = systemInfo.gpu?.available
    ? systemInfo.gpu
    : (systemInfo.inference_gpu ?? systemInfo.gpu);
  const separateInferenceGpu =
    systemInfo.gpu?.available &&
    systemInfo.inference_gpu &&
    systemInfo.inference_gpu.backend !== systemInfo.gpu.backend
      ? systemInfo.inference_gpu
      : null;
  const memoryDisplay = gpuMemoryDisplay(displayedGpu);
  const inferenceDisplay = gpuMemoryDisplay(separateInferenceGpu);
  const inferenceVramTotal = separateInferenceGpu
    ? aggregateGpuMemoryTotalGb(inferenceDisplay.usageDevices)
    : 0;
  const devices = memoryDisplay.usageDevices;
  const memoryTotals = gpuMemoryTotalsGb(devices);
  const hasSharedPool = memoryTotals.shared > 0;
  // No dedicated pool (Apple unified memory): the shared total alone is the capacity.
  const unifiedPool = hasSharedPool && memoryTotals.dedicated === 0;
  // null usage = unknown (e.g. Windows ROCm perf counter); 0 would fabricate a
  // readout. The host figure can still be known when no device's is (#7452).
  const resolvedVramUsed = resolveGpuVramUsedGb(memoryDisplay.usageGpu);
  const vramUsageKnown = resolvedVramUsed !== null;
  const vramUsed = resolvedVramUsed ?? 0;
  const unknownLabel = t("settings.resources.environment.unknown");

  const showDetails = useMonitorOverlayStore((state) => state.showDetails);
  const storedDetailMetrics = useMonitorOverlayStore(
    (state) => state.detailMetrics,
  );
  const detailMetrics = selectedDetailMetrics(storedDetailMetrics);
  const cpuPercent = ramKnown
    ? clampPercent(systemInfo.cpu?.usage_percent ?? 0)
    : null;
  const telemetry =
    showDetails && displayedGpu?.available
      ? gpuTelemetryByDevice(displayedGpu.devices, detailMetrics)
      : new Map<GpuDevice, GpuTelemetryRow>();

  const hasGpu =
    (displayedGpu?.available ?? false) &&
    (displayedGpu?.devices.length ?? 0) > 0;
  // Apple unified memory: RAM and "VRAM" are one pool, so two bars contradict each other.
  const unifiedRow =
    hasGpu &&
    devices.length > 0 &&
    unifiedPool &&
    memoryDisplay.sharedDevices.length === 0;
  const discreteVram = hasGpu && devices.length > 0 && !unifiedRow;
  const vram = vramCards(devices, memoryDisplay.usageGpu);
  const cardsUsedKnown = vram.usedGb !== null;
  const cardsUsed = vram.usedGb ?? 0;
  const cardsPercent = clampPercent(
    cardsUsedKnown && vram.totalGb > 0 ? (cardsUsed / vram.totalGb) * 100 : 0,
  );
  // An APU's carve-out shows as VRAM, but its models count in RAM, as in Settings.
  const modelsInVram = discreteVram && holdsModelsInVram(vram.cards);
  const cardLabel =
    vram.cards.length === 1 ? (vram.cards[0]?.name ?? undefined) : undefined;
  const soloCard =
    discreteVram && vram.rows.length === 0 && vram.cards.length === 1
      ? vram.cards[0]
      : undefined;
  const soloTelemetry = soloCard ? telemetry.get(soloCard) : undefined;
  const sectionCards = new Set<GpuDevice>(
    !discreteVram ? [] : soloCard ? [soloCard] : vram.rows.length > 0 ? vram.cards : [],
  );
  const otherTelemetry = [...telemetry]
    .filter(([device]) => !sectionCards.has(device))
    .map(([, row]) => row);

  const showShare = useMonitorOverlayStore((state) => state.showUnslothShare);
  const showBreakdown = useMonitorOverlayStore(
    (state) => state.showModelBreakdown,
  );
  const wantsModels = showShare || showBreakdown;
  const [loadedModels, setLoadedModels] = useState<LoadedModelEntry[]>([]);
  const [npuStatus] = useNpuStatus();
  const npu = ramKnown
    ? npuCard(npuStatus, loadedModels, systemInfo.npu_load_percent)
    : null;
  const processMb =
    systemInfo.memory?.process_tree_used_mb ?? systemInfo.memory?.process_used_mb;
  const split = poolSplit({
    entries: loadedModels,
    showShare,
    showBreakdown,
    modelsInVram,
    inferenceCards: displayedInferenceCards(systemInfo.gpu, systemInfo.inference_gpu),
    processGb: ramKnown && processMb !== undefined ? processMb / 1024 : null,
    ramUsedGb: ramUsed,
    ramTotalGb: ramTotal,
    vramUsedGb: vram.usedGb,
    vramTotalGb: vram.totalGb,
  });
  const ramSegments = split.ram;
  const vramSegments = split.vram;
  const ramAmount = ramKnown
    ? formatGiBUsage(ramUsed, ramTotal)
    : "-- / --";

  const totalVramRow = discreteVram && (vram.showTotal || vramSegments) && (
    <MeterRow
      testId="floating-monitor-vram"
      label={t("settings.resources.liveMonitor.vram")}
      hint={t("settings.resources.liveMonitor.vramHint")}
      readout={formatGiBUsage(vram.usedGb, vram.totalGb)}
      percent={vramSegments ? undefined : cardsUsedKnown ? cardsPercent : null}
      level={usageLevel(cardsPercent)}
      compact={true}
      footer={
        !soloTelemetry &&
        cardLabel && (
          <div className="truncate" title={cardLabel}>
            {cardLabel}
          </div>
        )
      }
    >
      {vramSegments && (
        <MemoryShareBar
          segments={vramSegments}
          noModels={split.noModels}
          legend="list"
        />
      )}
    </MeterRow>
  );
  const cardRows = !discreteVram
    ? []
    : vram.rows.map((row, position) => {
        const card = vram.cards[position];
        const details = card ? telemetry.get(card) : undefined;
        const section = details !== undefined && vram.rows.length <= MAX_CARD_SECTIONS;
        const percent =
          row.usedGb !== null && row.totalGb > 0
            ? clampPercent((row.usedGb / row.totalGb) * 100)
            : null;
        return {
          key: row.key,
          details: section ? details : undefined,
          meter: (
            <MeterRow
              key={row.key}
              testId="floating-monitor-gpu-card"
              label={
                section
                  ? t("settings.resources.liveMonitor.vram")
                  : card?.name
                    ? `${row.label} · ${row.name}`
                    : row.label
              }
              title={section ? undefined : row.title}
              hint={t("settings.resources.liveMonitor.vramHint")}
              readout={formatGiBUsage(row.usedGb, row.totalGb)}
              percent={percent}
              level={usageLevel(percent ?? 0)}
              compact={true}
              footer={!section && details && <TelemetryLine row={details} />}
            />
          ),
        };
      });

  // The container sits on the floating panel layer, above the bottom-right overlay stack. The stack
  // is anchored to that same corner and does not move for this monitor; at its default corner the
  // monitor rests above the Loaded models card instead (useCornerCardFrameStore), and anywhere it
  // overlaps it wins, since this is a window being dragged, resized and closed. Still below the
  // startup screen and tooltips. See lib/z-layers. The API monitor panel shares this layer rather
  // than sitting under it, and whichever of the two the user touched last is the one in front.
  return (
    <div
      ref={setConstraintsElement}
      // Stays mounted while suppressed so the user's position and resize dimensions survive.
      aria-hidden={suppressed || undefined}
      className={cn(
        "pointer-events-none fixed inset-y-4 left-4",
        suppressed && "invisible",
        dockedBesideRunSettings ? undefined : "right-4",
      )}
      style={{
        ...floatingMonitorConstraintStyle({
          zIndex,
          dockedBesideRunSettings,
          settingsWidth,
          uiSpaceScale,
        }),
        ...MONITOR_SCALE_BASE,
      }}
    >
      <motion.div
        {...{ [FIND_PORTAL_ATTRIBUTE]: "" }}
        ref={monitorRef}
        onPointerDownCapture={() => raisePanel("resource-monitor")}
        // The whole card is a grip; controls, resize edges and the grip itself keep their own pointer.
        onPointerDown={(event) => {
          if (
            event.target instanceof Element &&
            event.target.closest(BACKGROUND_DRAG_EXCLUDED)
          ) {
            return;
          }
          // A classic scrollbar sits inside the scroller's box but right of its client area.
          const target = event.target as HTMLElement;
          if (event.nativeEvent.offsetX > target.clientWidth && target.clientWidth > 0) {
            return;
          }
          startDrag(event);
        }}
        onPointerMove={updateDrag}
        onPointerUp={finishDrag}
        onPointerCancel={finishDrag}
        onLostPointerCapture={finishDrag}
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        className={cn(
          // transition-none: reduce motion's 0.01ms duration otherwise turns the drop's transform to
          // left/top handoff into a transition, and the compositor paints a frame at the start spot.
          "settings-surface glass-card bg-background pointer-events-auto modal-pe-live absolute flex max-h-full w-64 transition-none max-w-full cursor-grab select-none active:cursor-grabbing flex-col overflow-hidden rounded-xl border border-border/70 px-4 pt-3 pb-4 font-heading [box-shadow:var(--composer-shadow)] ring-0",
          layout ? "top-0 left-0" : "right-0 bottom-0",
        )}
        data-testid="floating-monitor"
        data-floating-panel=""
        // Takes its own clicks over a macOS browser page (native-view.ts).
        data-native-clickable=""
        // biome-ignore lint/a11y/useSemanticElements: a floating panel landmark on the shared layout hook's div.
        role="region"
        aria-label={t("settings.resources.liveMonitor.title")}
        onKeyDown={(event) => {
          if (event.key !== "Escape" || event.defaultPrevented) return;
          event.preventDefault();
          onClose();
        }}
        style={
          layout
            ? {
                left: layout.left,
                top: layout.top,
                minWidth: Math.min(layout.minWidth, layout.maxWidth),
                minHeight: Math.min(layout.minHeight, layout.maxHeight),
                maxWidth: layout.maxWidth,
                maxHeight: layout.maxHeight,
                width: width ?? undefined,
                ...scaleStyle,
              }
            : { width: width ?? undefined, ...scaleStyle }
        }
      >
        {(wantsModels || npuActive(npuStatus)) && !suppressed && (
          <LazyImportBoundary fallback={null}>
            <Suspense fallback={null}>
              <MonitorLoadedModels onEntries={setLoadedModels} />
            </Suspense>
          </LazyImportBoundary>
        )}
        {RESIZE_HANDLES.map(({ edge, edges, className }) => (
          <div
            key={edge}
            aria-hidden
            data-testid="floating-monitor-resize"
            data-edge={edge}
            title={t("floatingPanels.monitor.resizeHint")}
            onPointerDown={(event) => beginResize(event, edges)}
            onPointerMove={moveResize}
            onPointerUp={endResize}
            onPointerCancel={endResize}
            onLostPointerCapture={endResize}
            onDoubleClick={resetSize}
            className={cn("absolute z-10 touch-none", className)}
          />
        ))}
        <div className="flex items-center gap-1.5 pb-2.5">
          <HugeiconsIcon
            icon={ChipIcon}
            strokeWidth={1.75}
            className="size-[calc(15px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground"
          />
          <span className="min-w-0 truncate text-ui-12p5 font-semibold text-foreground">
            {t("settings.resources.liveMonitor.title")}
          </span>
          {stale && (
            <span
              className="min-w-0 truncate text-ui-11 text-muted-foreground"
              aria-live="polite"
              data-testid="floating-monitor-stale"
            >
              {t("floatingPanels.monitor.reconnecting")}
            </span>
          )}
          <div className="-my-0.5 -mr-1.5 ml-auto flex shrink-0 items-center">
            <div
              data-testid="floating-monitor-drag-handle"
              // biome-ignore lint/a11y/useSemanticElements: a pointer-captured drag grip, not a pressable control.
              role="button"
              tabIndex={0}
              aria-label={t("floatingPanels.monitor.dragHandleLabel")}
              title={t("floatingPanels.monitor.dragHint")}
              onPointerDown={startDrag}
              onPointerMove={updateDrag}
              onPointerUp={finishDrag}
              onPointerCancel={finishDrag}
              onLostPointerCapture={finishDrag}
              onDoubleClick={resetPosition}
              onKeyDown={(event) => void nudge(event)}
              className={cn(
                ICON_BUTTON_CLASS,
                "touch-none cursor-grab text-muted-foreground/60 active:cursor-grabbing",
              )}
            >
              <HugeiconsIcon icon={DragDropVerticalIcon} strokeWidth={1.75} className="size-3.5" />
            </div>
            <button
              type="button"
              className={cn(ICON_BUTTON_CLASS, "text-muted-foreground")}
              onClick={onClose}
              title={t("common.close")}
              aria-label={t("common.close")}
            >
              <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-3.5" />
            </button>
          </div>
        </div>

        <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto">
          <div
            ref={contentRef}
            data-testid="floating-monitor-content"
            className={cn("flex flex-col gap-3 transition-opacity", stale && "opacity-50")}
          >
            <MeterRow
              testId="floating-monitor-cpu"
              label={t("settings.resources.liveMonitor.cpu")}
              hint={t("settings.resources.liveMonitor.cpuHint")}
              readout={cpuPercent === null ? "--" : `${Math.round(cpuPercent)}%`}
              percent={cpuPercent}
            />
            <MeterRow
              testId={unifiedRow ? "floating-monitor-memory" : "floating-monitor-ram"}
              label={
                unifiedRow
                  ? t("settings.resources.liveMonitor.memory")
                  : t("settings.resources.liveMonitor.ram")
              }
              hint={t("settings.resources.liveMonitor.ramHint")}
              readout={ramAmount}
              percent={ramSegments ? undefined : ramKnown ? ramPercent : null}
              level={usageLevel(ramPercent)}
              footer={
                unifiedRow &&
                !ramSegments && (
                  <>
                    <div className="flex justify-between gap-3">
                      <span className="truncate">
                        {t("settings.resources.liveMonitor.gpuInUse")}
                      </span>
                      <span className="shrink-0 tabular-nums">
                        {vramUsageKnown ? formatGiB(vramUsed) : unknownLabel}
                      </span>
                    </div>
                    {memoryDisplay.unifiedAvailableGb !== null && (
                      <div className="flex justify-between gap-3">
                        <span className="truncate">
                          {t("settings.resources.liveMonitor.availableForModels")}
                        </span>
                        <span className="shrink-0 tabular-nums">
                          {formatGiB(memoryDisplay.unifiedAvailableGb)}
                        </span>
                      </div>
                    )}
                  </>
                )
              }
            >
              {ramSegments && (
                <MemoryShareBar
                  segments={ramSegments}
                  noModels={!modelsInVram && split.noModels}
                  legend="list"
                />
              )}
            </MeterRow>
            {swap && (
              <MeterRow
                testId="floating-monitor-swap"
                label={t("settings.resources.liveMonitor.swap")}
                hint={t("settings.resources.liveMonitor.swapHint")}
                readout={formatGiBUsage(swap.usedGb, swap.totalGb)}
                percent={swap.percent}
              />
            )}
            {!soloTelemetry && totalVramRow}
            {cardRows.map((row) => (row.details ? null : row.meter))}
            {soloTelemetry && (
              <MonitorSection
                title={soloTelemetry.name}
                testId="floating-monitor-gpu-details"
              >
                {totalVramRow}
                <TelemetryRows row={soloTelemetry} />
              </MonitorSection>
            )}
            {cardRows.map(
              (row) =>
                row.details && (
                  <MonitorSection
                    key={row.key}
                    title={row.details.name}
                    testId="floating-monitor-gpu-details"
                  >
                    {row.meter}
                    <TelemetryRows row={row.details} />
                  </MonitorSection>
                ),
            )}
            {otherTelemetry.map((row) => (
              <MonitorSection
                key={row.key}
                title={row.name}
                testId="floating-monitor-gpu-details"
              >
                <TelemetryRows row={row} />
              </MonitorSection>
            ))}
            {npu && (
              <MonitorSection title={npu.name}>
                <MeterRow
                  testId="floating-monitor-npu"
                  label={t("settings.resources.liveMonitor.npu")}
                  readout={
                    npu.loadPercent === null ? "" : `${Math.round(npu.loadPercent)}%`
                  }
                  percent={npu.loadPercent ?? undefined}
                  footer={
                    <div className="truncate">
                      {npu.model
                        ? npu.residentGb !== null
                          ? t("settings.resources.liveMonitor.npuModelInRam", {
                              model: npu.model,
                              size: formatGiB(npu.residentGb),
                            })
                          : npu.model
                        : t("settings.resources.liveMonitor.noModelLoaded")}
                    </div>
                  }
                />
              </MonitorSection>
            )}
            {hasGpu && memoryDisplay.sharedDevices.length > 0 && (
              <MonitorSection title={t("settings.resources.gpu.sharedWithSystemRam")}>
                {memoryDisplay.sharedAvailableGb !== null && (
                  <div className="text-ui-12 leading-4 tabular-nums text-foreground">
                    {t("settings.resources.gpu.estimatedAvailable", {
                      value: formatGiB(memoryDisplay.sharedAvailableGb),
                    })}
                  </div>
                )}
              </MonitorSection>
            )}
            {separateInferenceGpu && (
              <MonitorSection title={t("settings.resources.gpu.ggufInference")}>
                <div className="space-y-0.5 text-ui-11 leading-4 text-muted-foreground">
                  <div className="text-ui-12 text-foreground">
                    {t("settings.resources.gpu.llamaCppBuild", {
                      backend: separateInferenceGpu.backend?.toUpperCase() ?? "GPU",
                    })}
                    {!separateInferenceGpu.available &&
                      ` · ${t("settings.resources.gpu.unavailable")}`}
                  </div>
                  {separateInferenceGpu.available && inferenceVramTotal > 0 && (
                    <div className="tabular-nums">
                      {t("settings.resources.gpu.vramUtilization")}:{" "}
                      {formatGiB(inferenceVramTotal)}
                    </div>
                  )}
                  {separateInferenceGpu.available &&
                    inferenceDisplay.sharedDevices.length > 0 && (
                      <div className="tabular-nums">
                        {inferenceDisplay.sharedAvailableGb === null
                          ? t("settings.resources.gpu.sharedWithSystemRam")
                          : t("settings.resources.gpu.estimatedAvailable", {
                              value: formatGiB(inferenceDisplay.sharedAvailableGb),
                            })}
                      </div>
                    )}
                </div>
              </MonitorSection>
            )}
          </div>
        </div>
      </motion.div>
    </div>
  );
}

export function FloatingMonitor() {
  const uiSpaceScale = useUiSpaceScale();
  const { isOpen, setIsOpen } = useMonitorOverlayStore();
  const settingsPanelOpen = useChatRuntimeStore((s) => s.settingsPanelOpen);
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  const isMobile = useIsMobile();
  const { width: committedSettingsWidth } = useChatSettingsWidth();
  const { pinned } = useSidebarPin();
  const { width: committedSidebarWidth } = useSidebarWidth();
  const isChatRoute = pathname === "/chat";

  // Dragging paints `--chat-settings-width` and commits only on pointer up; follow the painted width.
  const [paintedSettingsWidth, setPaintedSettingsWidth] = useState(0);
  useEffect(() => {
    if (!(isOpen && isChatRoute && settingsPanelOpen)) {
      setPaintedSettingsWidth(0);
      return;
    }
    // The docked aside, or the narrow window's fixed-width sheet, whose portal can mount a frame later.
    let observer: ResizeObserver | null = null;
    const attach = () => {
      const panel = document.querySelector('[data-slot="chat-settings-panel"]');
      if (!panel) return false;
      const measure = () => {
        if (panel.isConnected) {
          setPaintedSettingsWidth(panel.getBoundingClientRect().width);
        }
      };
      measure();
      observer = new ResizeObserver(measure);
      observer.observe(panel);
      return true;
    };
    let frame = 0;
    if (!attach()) {
      setPaintedSettingsWidth(0);
      frame = requestAnimationFrame(() => {
        attach();
      });
    }
    return () => {
      cancelAnimationFrame(frame);
      observer?.disconnect();
    };
  }, [isOpen, isChatRoute, settingsPanelOpen, isMobile]);

  // The sidebar paints per frame and commits on release, so track painted width for docking.
  const [paintedSidebarWidth, setPaintedSidebarWidth] = useState(0);
  // The web shell's collapsed icon rail still holds a column when unpinned.
  const [sidebarHoldsRail, setSidebarHoldsRail] = useState(false);
  useEffect(() => {
    const sidebar = isOpen ? document.querySelector('[data-slot="sidebar"]') : null;
    if (!sidebar) {
      setPaintedSidebarWidth(0);
      setSidebarHoldsRail(false);
      return;
    }
    const measure = () => {
      if (sidebar.isConnected) {
        setPaintedSidebarWidth(sidebar.getBoundingClientRect().width);
        setSidebarHoldsRail(
          sidebar.getAttribute("data-collapsible") === "icon",
        );
      }
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(sidebar);
    return () => observer.disconnect();
  }, [isOpen, isMobile]);

  // useIsMobile and the width stores do not notify on every resize, so subscribe directly.
  const viewportWidth = useSyncExternalStore(
    (onChange) => {
      window.addEventListener("resize", onChange);
      return () => window.removeEventListener("resize", onChange);
    },
    () => window.innerWidth,
    () => 0,
  );

  const settingsWidth =
    paintedSettingsWidth > 0 ? paintedSettingsWidth : committedSettingsWidth;
  const pinnedSidebarWidth =
    paintedSidebarWidth > 0 ? paintedSidebarWidth : committedSidebarWidth;
  const unpinnedSidebarWidth = sidebarHoldsRail ? paintedSidebarWidth : 0;
  const sidebarWidth = pinned ? pinnedSidebarWidth : unpinnedSidebarWidth;
  // The panel is resizable, so dock using its measured width; the constant is the floor.
  const [monitorWidth, setMonitorWidth] = useState(FLOATING_MONITOR_WIDTH);
  const { visible, suppressed, dockedBesideRunSettings } =
    getFloatingMonitorLayout({
      isOpen,
      isMobile,
      isChatRoute,
      settingsPanelOpen,
      settingsWidth,
      sidebarWidth,
      viewportWidth,
      monitorWidth,
      uiSpaceScale,
    });
  const refreshMs = useMonitorOverlayStore((state) =>
    monitorRefreshMs(state.refreshMs),
  );
  const systemInfo = useSystemInfo({
    enabled: visible,
    pollMs: refreshMs,
    gpuFollowsPoll: true,
  });
  const [panelKey, setPanelKey] = useState(0);
  const wasOpenRef = useRef(isOpen);

  // Advance the key on close so reopening mid-exit mounts a fresh panel.
  useEffect(() => {
    if (wasOpenRef.current && !isOpen) {
      setPanelKey((current) => current + 1);
    }
    wasOpenRef.current = isOpen;
  }, [isOpen]);

  return (
    <AnimatePresence>
      {(visible || suppressed) && (
        <FloatingMonitorPanel
          key={panelKey}
          // The mobile sheet covers, not closes, the panel, so position and size survive.
          suppressed={suppressed}
          dockedBesideRunSettings={dockedBesideRunSettings}
          settingsWidth={settingsWidth}
          uiSpaceScale={uiSpaceScale}
          onRenderedWidth={setMonitorWidth}
          systemInfo={systemInfo}
          onClose={() => setIsOpen(false)}
        />
      )}
    </AnimatePresence>
  );
}
