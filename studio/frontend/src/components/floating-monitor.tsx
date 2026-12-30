// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { freshPackage } from "@/features/monitor/sensor-energy";
import { LazyImportBoundary } from "@/components/lazy-import-boundary";
import {
  FLOATING_PANEL_POSITION_KEYS,
  type PanelResizeOptions,
  type ResizeEdges,
  resizedWidth,
} from "@/hooks/floating-panel-position";
import { useFloatingPanelLayout } from "@/hooks/use-floating-panel-layout";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { FIND_PORTAL_ATTRIBUTE } from "@/features/find-in-page/lib/find-attributes";

import { useMonitorOverlayStore } from "@/features/settings/stores/monitor-overlay-store";
import { MONITOR_REFRESH_OPTIONS_MS, monitorRefreshMs } from "./monitor-refresh";
import {
  displayedGpu as displayedGpuOf,
  holdsModelsInVram,
  monitorGpus,
  npuActive,
  npuCard,
  shortCardName,
  unusableGpuNames,
  vramCards,
} from "./monitor-cards";
import { DismissDropout, GpuDropoutNote, useGpuDropouts } from "./gpu-dropouts";
import { MeterRow, MemoryShareBar } from "./monitor-memory";
import { displayedInferenceCards, poolSplit } from "./monitor-share";
import type { LoadedModelEntry } from "@/features/loaded-models";
// Direct paths: the monitor barrel pulls in the whole page.
import {
  type MonitorSample,
  modelNow,
  niceCeiling,
  popupNames,
  popupRate,
  samplesInWindow,
} from "@/features/monitor/live-history";
import { TimeSeriesChart } from "@/features/monitor/time-series";
import {
  useLiveMonitorPolling,
  useLiveMonitorStore,
} from "@/features/monitor/use-live-monitor";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useNpuStatus } from "@/features/npu";
import { useCornerCardFrameStore } from "@/features/settings/stores/monitor-frame-store";
import { gpuMemoryDisplay } from "@/hooks/gpu-memory-display";
import { gpuMemoryTotalsGb, resolveGpuVramUsedGb } from "@/hooks/gpu-vram";
import { useChatSettingsWidth } from "@/hooks/use-chat-settings-width";
import { useIsMobile } from "@/hooks/use-mobile";
import { useSidebarPin } from "@/hooks/use-sidebar-pin";
import { useSidebarWidth } from "@/hooks/use-sidebar-width";
import { STALE_AFTER_FAILED_POLLS } from "@/hooks/system-discovery";
import {
  aggregateGpuMemoryTotalGb,
  DEFAULT_SYSTEM,
  getCachedSystemInfo,
  type GpuDevice,
  type SystemInfoResponse,
} from "@/hooks/use-system";
import { SegmentedControl } from "@/components/segmented-control";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import {
  useFloatingPanelOrderStore,
  useFloatingPanelZIndex,
} from "@/lib/floating-panel-order";
import { cn } from "@/lib/utils";
import { flushSync } from "react-dom";
import { useNavigate, useRouterState } from "@tanstack/react-router";
import { AnimatePresence, motion } from "motion/react";
import {
  type CSSProperties,
  lazy,
  type PointerEvent,
  type ReactNode,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";

import {
  cpuPower,
  cpuTemperature,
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
  cornerScale,
  FLOATING_MONITOR_SCALE_MAX,
  FLOATING_MONITOR_SCALE_MIN,
  getFloatingMonitorLayout,
} from "./floating-monitor-layout";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import {
  ActivityIcon,
  ArrowUpRight01Icon,
  Cancel01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { ChevronLeftStandardIcon, ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { FilterHorizontalCircleIcon } from "@/lib/hugeicons-derived";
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

function TemperatureRow({ celsius, cpu = false }: { celsius: number; cpu?: boolean }) {
  const t = useT();
  const unit = useTemperatureUnit();
  return (
    <MeterRow
      testId={cpu ? "floating-monitor-cpu-temperature" : undefined}
      label={t("settings.resources.liveMonitor.temperature")}
      hint={cpu ? "CPU" : t("settings.resources.liveMonitor.temperatureHint")}
      readout={formatTemperature(celsius, unit)}
      percent={celsius}
      level={temperatureLevel(celsius)}
    />
  );
}

const TELEMETRY_LINE_TEXT = {
  ok: undefined,
  warm: "text-amber-600 dark:text-amber-400",
  hot: "text-[#df4530] dark:text-[#ef5b40]",
} as const;

function TelemetryLine({
  row,
  showLoad = true,
}: {
  row: GpuTelemetryRow;
  showLoad?: boolean;
}) {
  const t = useT();
  const temperatureUnit = useTemperatureUnit();
  const parts = [
    showLoad && row.loadPct !== null && {
      key: "load",
      title: t("settings.resources.liveMonitor.gpuLoad"),
      text: `${Math.round(row.loadPct)}%`,
    },
    row.temperatureC !== null && {
      key: "temperature",
      title: t("settings.resources.liveMonitor.temperatureHint"),
      text: formatTemperature(row.temperatureC, temperatureUnit),
      className: TELEMETRY_LINE_TEXT[temperatureLevel(row.temperatureC)],
    },
    row.powerDrawW !== null && {
      key: "power",
      title:
        row.powerLimitW !== null
          ? `${t("settings.resources.liveMonitor.power")}: ${formatPower(row.powerDrawW, row.powerLimitW)}`
          : t("settings.resources.liveMonitor.power"),
      text: formatPower(row.powerDrawW, null),
    },
  ].filter((part) => part !== false);
  return (
    <div className="flex gap-2.5 tabular-nums" data-testid="floating-monitor-gpu-details">
      {parts.map((part) => (
        <span key={part.key} title={part.title} className={part.className}>
          {part.text}
        </span>
      ))}
    </div>
  );
}

function GpuSection({
  name,
  title,
  tag,
  row,
  children,
}: {
  name: string;
  title?: string;
  tag?: ReactNode;
  row?: GpuTelemetryRow;
  children?: ReactNode;
}) {
  const t = useT();
  return (
    <div className="flex flex-col gap-2" data-testid="floating-monitor-gpu">
      <div className="flex items-baseline justify-between gap-3 text-ui-12 leading-4">
        <span
          className="min-w-0 truncate font-semibold text-foreground"
          title={title ?? name}
        >
          {name}
        </span>
        <div className="shrink-0 text-ui-11 text-muted-foreground">
          {row ? <TelemetryLine row={row} showLoad={false} /> : tag}
        </div>
      </div>
      {row && row.loadPct !== null && (
        <MeterRow
          testId="floating-monitor-gpu-load"
          label={t("settings.resources.liveMonitor.gpuLoad")}
          hint={t("settings.resources.liveMonitor.gpuLoadHint")}
          readout={`${Math.round(row.loadPct)}%`}
          percent={row.loadPct}
          quiet={true}
        />
      )}
      {children}
    </div>
  );
}

const SPARKLINE_WINDOW_MS = 60_000;

function ModelSection() {
  const t = useT();
  const api = useLiveMonitorStore((state) => state.api);
  const samples = useLiveMonitorStore((state) => state.samples);
  const now = modelNow(api);
  if (!now) {
    return null;
  }
  const { phase } = now;
  const measured = api?.activity != null;
  const rate = popupRate(now, samples.at(-1), measured);
  const aggregate = measured && now.others.length > 0;
  const names = measured ? popupNames(now, samples.at(-1)) : [now.name];
  const name = aggregate
    ? t("floatingPanels.loadedModels.countMany", { count: now.others.length + 1 })
    : names[0];
  const more = aggregate ? 0 : now.others.length + names.length - 1;
  const status =
    phase.kind === "prefill"
      ? phase.percent === null
        ? t("floatingPanels.monitor.readingPrompt")
        : `${t("floatingPanels.monitor.readingPrompt")} ${Math.round(phase.percent)}%`
      : phase.kind === "loading"
        ? phase.progress === null
          ? t("floatingPanels.monitor.loadingModel")
          : `${t("floatingPanels.monitor.loadingModel")} ${Math.round(phase.progress)}%`
        : phase.kind === "ready"
          ? measured || rate === null
            ? t("floatingPanels.monitor.ready")
            : t("floatingPanels.monitor.lastReply")
          : phase.kind === "generating"
            ? t("floatingPanels.monitor.generating")
            : t("generationStats.working");
  return (
    <div className="flex flex-col gap-1.5" data-testid="floating-monitor-model">
      <div className="flex items-end justify-between gap-3">
        <div className="min-w-0">
          <div
            className="flex min-w-0 items-center gap-1.5 text-ui-12 font-semibold leading-4 text-foreground"
            title={[...names, ...now.others].join("\n")}
          >
            <span className="truncate">{name}</span>
            {more > 0 && (
              <span className="shrink-0 rounded-full bg-muted px-1.5 text-ui-10 font-normal tabular-nums text-muted-foreground">
                +{more}
              </span>
            )}
          </div>
          <div className="truncate text-ui-11 leading-4 text-muted-foreground">{status}</div>
        </div>
        {rate !== null && (
          <div className="flex shrink-0 items-baseline gap-1">
            <span className="text-ui-21 font-semibold leading-none tracking-[-0.02em] tabular-nums text-foreground">
              {rate.toFixed(rate >= 100 ? 0 : 1)}
            </span>
            <span className="text-ui-11 text-muted-foreground">tok/s</span>
          </div>
        )}
      </div>
      <SpeedSparkline samples={samples} />
    </div>
  );
}

function SpeedSparkline({ samples }: { samples: readonly MonitorSample[] }) {
  const t = useT();
  const recent = samplesInWindow(samples, samples.at(-1)?.t ?? 0, SPARKLINE_WINDOW_MS);
  const peak = Math.max(0, ...recent.map((sample) => sample.decode ?? 0));
  if (peak === 0) {
    return null;
  }
  return (
    <TimeSeriesChart
      ariaLabel={t("floatingPanels.monitor.speedChart")}
      className="h-7 w-full"
      times={recent.map((sample) => sample.t)}
      breaks={recent.map((sample) => !!sample.breakBefore || !!sample.gap)}
      series={[
        {
          label: "tok/s",
          color: "var(--control-accent)",
          values: recent.map((sample) => sample.decode),
        },
      ]}
      windowMs={SPARKLINE_WINDOW_MS}
      max={niceCeiling(peak * 1.1, 10)}
    />
  );
}

function OptionRow({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-3 text-ui-12 leading-4 text-foreground">
      <span className="min-w-0">{label}</span>
      {/* The switch's own tap area would make the card scroll sideways. */}
      <Switch
        size="sm"
        className="after:hidden"
        checked={checked}
        onCheckedChange={onChange}
        aria-label={label}
      />
    </label>
  );
}

type MemoryView = "total" | "unsloth" | "models";

function OptionChoice<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: readonly [OptionChoiceItem<T>, OptionChoiceItem<T>, ...OptionChoiceItem<T>[]];
  onChange: (value: T) => void;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <span className="text-ui-12 leading-4 text-foreground">{label}</span>
      <SegmentedControl
        size="compact"
        ariaLabel={label}
        value={value}
        onValueChange={onChange}
        options={options}
        className="[&_label>span:last-child]:px-1 [&_label>span:last-child]:text-ui-12"
      />
    </div>
  );
}

interface OptionChoiceItem<T extends string> {
  value: T;
  label: ReactNode;
}

function MonitorOptions({ onOpenSettings }: { onOpenSettings: () => void }) {
  const t = useT();
  const prefs = useMonitorOverlayStore();
  const memoryView: MemoryView = prefs.showModelBreakdown
    ? "models"
    : prefs.showUnslothShare
      ? "unsloth"
      : "total";
  const refresh = (ms: number) => ({
    value: String(ms),
    label: (
      <>
        <span aria-hidden="true" className="tabular-nums">{ms / 1000}s</span>
        <span className="sr-only">
          {t("settings.resources.liveMonitor.refreshEvery", { seconds: ms / 1000 })}
        </span>
      </>
    ),
  });
  const [first, second, ...rest] = MONITOR_REFRESH_OPTIONS_MS;
  return (
    <div className="flex flex-col gap-3" data-testid="floating-monitor-options">
      <OptionRow
        label={t("floatingPanels.monitor.modelSpeed")}
        checked={prefs.showSpeed}
        onChange={prefs.setShowSpeed}
      />
      <OptionRow
        label={t("floatingPanels.monitor.gpuReadings")}
        checked={prefs.showDetails}
        onChange={prefs.setShowDetails}
      />
      <OptionChoice<MemoryView>
        label={t("settings.resources.liveMonitor.memory")}
        value={memoryView}
        onChange={(view) => {
          prefs.setShowUnslothShare(view !== "total");
          prefs.setShowModelBreakdown(view === "models");
        }}
        options={[
          { value: "total", label: <span className="truncate">{t("floatingPanels.monitor.memoryTotal")}</span> },
          { value: "unsloth", label: <span className="truncate">{t("settings.resources.liveMonitor.unsloth")}</span> },
          { value: "models", label: <span className="truncate">{t("floatingPanels.monitor.memoryByModel")}</span> },
        ]}
      />
      <OptionChoice
        label={t("settings.resources.liveMonitor.refreshRate")}
        value={String(monitorRefreshMs(prefs.refreshMs))}
        onChange={(ms) => prefs.setRefreshMs(Number(ms))}
        options={[refresh(first), refresh(second), ...rest.map(refresh)]}
      />
      <button
        type="button"
        onClick={onOpenSettings}
        className="flex items-center justify-between gap-2 border-t border-border/60 pt-2.5 text-start text-ui-12 leading-4 text-muted-foreground transition-colors hover:text-foreground focus-visible:rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
      >
        <span className="min-w-0">{t("floatingPanels.monitor.moreSettings")}</span>
        <HugeiconsIcon
          icon={ChevronRightStandardIcon}
          strokeWidth={1.75}
          className="size-3.5 shrink-0"
        />
      </button>
    </div>
  );
}

const MAX_CARD_SECTIONS = 2;
const SWAP_WORTH_SHOWING_GB = 1;

const MonitorLoadedModels = lazy(() => import("./monitor-loaded-models"));
// The collector runs independently of the optional monitor details.
const EnergyCard = lazy(() =>
  import("@/features/monitor/electricity-ui").then((m) => ({
    default: m.EnergyCard,
  })),
);

const SECTION_CLASS =
  "flex flex-col gap-3 border-t border-border/60 pt-3 first:border-t-0 first:pt-0";

const BACKGROUND_DRAG_EXCLUDED =
  'button, a, label, input, select, textarea, [role="button"], [data-testid="floating-monitor-resize"]';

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
  onOpenPage: () => void;
  onOpenSettings: () => void;
  settingsWidth: number;
  onRenderedWidth: (width: number) => void;
  suppressed: boolean;
  systemInfo: SystemInfoResponse;
  uiSpaceScale: number;
}
function FloatingMonitorPanel({
  dockedBesideRunSettings,
  onClose,
  onOpenPage,
  onOpenSettings,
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
  const [optionsOpen, setOptionsOpen] = useState(false);
  const optionsButtonRef = useRef<HTMLButtonElement>(null);
  const backButtonRef = useRef<HTMLButtonElement>(null);
  const showOptions = (open: boolean) => {
    // Flushed so the button taking focus is mounted.
    flushSync(() => setOptionsOpen(open));
    (open ? backButtonRef : optionsButtonRef).current?.focus({ preventScroll: true });
  };
  const [scale, setScale] = useState(() => initialScale(uiSpaceScale));
  const scaleRef = useRef(scale);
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

  function beginResize(event: PointerEvent<HTMLElement>, edges: ResizeEdges) {
    const monitor = monitorRef.current;
    gestureRef.current = null;
    if (event.button === 0 && monitor && constraintsElement && edges.x !== 0) {
      const box = monitor.getBoundingClientRect();
      const bounds = constraintsElement.getBoundingClientRect();
      const room = edges.x === -1 ? box.right - bounds.left : bounds.right - box.left;
      const perScale = box.width / scaleRef.current;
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
    const scaled = gestureRef.current !== null;
    gestureRef.current = null;
    if (scrollRef.current) {
      scrollRef.current.style.overflowY = "";
    }
    finishResize(event);
    if (scaled) {
      storeNumber(FLOATING_PANEL_POSITION_KEYS.liveMonitorScale, scaleRef.current);
      // Restore clamps a stored width without Interface scale, so reset to the scaled w-64.
      resetWidth();
    }
  }

  function resetSize() {
    scaleRef.current = 1;
    setScale(1);
    storeNumber(FLOATING_PANEL_POSITION_KEYS.liveMonitorScale, null);
    resetWidth();
  }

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

  const panelLayer = useFloatingPanelZIndex("resource-monitor");
  const editingResources = useSettingsDialogStore(
    (state) => state.open && state.activeTab === "resources",
  );
  // The System dialog is on z-50. Keep the monitor mounted in place behind
  // it so zooming or dragging cannot obscure tariff fields or their actions.
  const zIndex = editingResources ? 49 : panelLayer;
  const raisePanel = useFloatingPanelOrderStore((state) => state.raise);

  useEffect(() => {
    raisePanel("resource-monitor");
  }, [raisePanel]);

  const ramTotal = systemInfo.memory?.total_gb ?? 0;
  const ramAvailable = systemInfo.memory?.available_gb ?? 0;
  const ramUsed = Math.max(0, ramTotal - ramAvailable);
  const ramPercent = clampPercent(systemInfo.memory?.percent_used ?? 0);
  // The placeholder's zeros are not a reading.
  const ramKnown = systemInfo.status === "ready";
  const stale = systemInfo.stale === true;
  const swap = ramKnown
    ? swapUsage(systemInfo.memory?.swap_used_gb, systemInfo.memory?.swap_total_gb)
    : null;
  const showSwap = swap !== null && swap.usedGb >= SWAP_WORTH_SHOWING_GB;

  const displayedGpu = displayedGpuOf(systemInfo);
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
  const unifiedPool = hasSharedPool && memoryTotals.dedicated === 0;
  // null usage is unknown, not 0; host usage may be known when no device's is (#7452).
  const resolvedVramUsed = resolveGpuVramUsedGb(memoryDisplay.usageGpu);
  const vramUsageKnown = resolvedVramUsed !== null;
  const vramUsed = resolvedVramUsed ?? 0;
  const unknownLabel = t("settings.resources.environment.unknown");

  const showDetails = useMonitorOverlayStore((state) => state.showDetails);
  const storedDetailMetrics = useMonitorOverlayStore(
    (state) => state.detailMetrics,
  );
  const detailMetrics = selectedDetailMetrics(storedDetailMetrics);
  const packageReady = ramKnown && showDetails && !stale && freshPackage(systemInfo.cpu?.sample_age_ms);
  const packageW = cpuPower(
    systemInfo.cpu?.power_draw_w,
    packageReady,
    detailMetrics,
  );
  const cpuTemp = cpuTemperature(
    systemInfo.cpu?.temperature_c,
    packageReady,
    detailMetrics,
  );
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
  // Apple unified memory is one pool, so two bars would contradict each other.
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
  // An APU's carve-out shows as VRAM, but its models count in RAM.
  const modelsInVram = discreteVram && holdsModelsInVram(vram.cards);
  const soloCard =
    discreteVram && vram.rows.length === 0 && vram.cards.length === 1
      ? vram.cards[0]
      : undefined;
  const soloTelemetry = soloCard ? telemetry.get(soloCard) : undefined;
  const sectionCards = new Set<GpuDevice>(
    !discreteVram ? [] : soloCard ? [soloCard] : vram.rows.length > 0 ? vram.cards : [],
  );
  const otherTelemetry = [...telemetry].filter(([device]) => !sectionCards.has(device));
  const ggufCards = monitorGpus(systemInfo).filter((gpu) => gpu.ggufOnly);
  const ggufBuildLine =
    separateInferenceGpu &&
    ggufCards.length === 0 &&
    !separateInferenceGpu.devices.every((device) => device.is_displayed_gpu === true);
  const gpuDropouts = useGpuDropouts(systemInfo);
  const unusableGpus = ramKnown ? unusableGpuNames(systemInfo) : [];

  const showSpeed = useMonitorOverlayStore((state) => state.showSpeed);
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

  const sideBySide = !unifiedRow && !ramSegments && !showSwap;

  const totalVramRow = discreteVram && (vram.showTotal || vramSegments) && (
    <MeterRow
      testId="floating-monitor-vram"
      label={t("settings.resources.liveMonitor.vram")}
      hint={t("settings.resources.liveMonitor.vramHint")}
      readout={formatGiBUsage(vram.usedGb, vram.totalGb)}
      percent={vramSegments ? undefined : cardsUsedKnown ? cardsPercent : null}
      quiet={soloCard !== undefined}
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
          name: `${row.label} · ${row.name}`,
          title: row.title,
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
              quiet={section}
              footer={!section && details && <TelemetryLine row={details} />}
            />
          ),
        };
      });

  // Shares the API monitor's z-layer, above the overlay stack and below tooltips and startup.
  return (
    <div
      ref={setConstraintsElement}
      // Stays mounted while suppressed so position and size survive.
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
          // transition-none: else reduce motion's 0.01ms transition paints a frame at the drag's start.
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
          if (optionsOpen) showOptions(false);
          else onClose();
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
        <div className="flex items-center gap-1.5 pb-3">
          {optionsOpen && (
            <button
              ref={backButtonRef}
              type="button"
              className={cn(ICON_BUTTON_CLASS, "-my-0.5 -ms-1.5 -me-0.5 text-muted-foreground")}
              onClick={() => showOptions(false)}
              title={t("floatingPanels.monitor.back")}
              aria-label={t("floatingPanels.monitor.back")}
            >
              <HugeiconsIcon
                icon={ChevronLeftStandardIcon}
                strokeWidth={1.75}
                className="size-4"
              />
            </button>
          )}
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
            className="flex min-w-0 flex-1 touch-none cursor-grab items-center gap-1.5 rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring active:cursor-grabbing"
          >
            {!optionsOpen && (
              <HugeiconsIcon
                icon={ActivityIcon}
                strokeWidth={1.75}
                className="size-[calc(15px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground"
              />
            )}
            <span className="min-w-0 truncate text-ui-12p5 font-semibold text-foreground">
              {optionsOpen
                ? t("floatingPanels.monitor.options")
                : t("settings.resources.liveMonitor.title")}
            </span>
            {stale && !optionsOpen && (
              <span
                className="min-w-0 truncate text-ui-11 text-muted-foreground"
                aria-live="polite"
                data-testid="floating-monitor-stale"
              >
                {t("floatingPanels.monitor.reconnecting")}
              </span>
            )}
          </div>
          <div className="-my-0.5 -mr-1.5 flex shrink-0 items-center">
            {!optionsOpen && (
              <>
                <button
                  type="button"
                  className={cn(ICON_BUTTON_CLASS, "text-muted-foreground")}
                  onClick={onOpenPage}
                  title={t("floatingPanels.monitor.openPage")}
                  aria-label={t("floatingPanels.monitor.openPage")}
                >
                  <HugeiconsIcon icon={ArrowUpRight01Icon} strokeWidth={1.75} className="size-3.5" />
                </button>
                <button
                  ref={optionsButtonRef}
                  type="button"
                  className={cn(ICON_BUTTON_CLASS, "text-muted-foreground")}
                  onClick={() => showOptions(true)}
                  title={t("floatingPanels.monitor.options")}
                  aria-label={t("floatingPanels.monitor.options")}
                >
                  <HugeiconsIcon icon={FilterHorizontalCircleIcon} strokeWidth={1.75} className="size-3.5" />
                </button>
              </>
            )}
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
            className={cn("flex flex-col gap-3 transition-opacity", stale && !optionsOpen && "opacity-50")}
          >
            {optionsOpen ? (
              <MonitorOptions
                onOpenSettings={() => {
                  showOptions(false);
                  onOpenSettings();
                }}
              />
            ) : (
              <>
                {showSpeed && <ModelSection />}
                {discreteVram && (
                  <div className={SECTION_CLASS}>
                    {soloCard ? (
                      <GpuSection
                        name={shortCardName(soloCard.name)}
                        title={soloCard.name}
                        row={soloTelemetry}
                      >
                        {totalVramRow}
                      </GpuSection>
                    ) : (
                      <>
                        {totalVramRow}
                        {cardRows.map((row) =>
                          row.details ? (
                            <GpuSection
                              key={row.key}
                              name={row.name}
                              title={row.title}
                              row={row.details}
                            >
                              {row.meter}
                            </GpuSection>
                          ) : (
                            row.meter
                          ),
                        )}
                      </>
                    )}
                  </div>
                )}
                {otherTelemetry.map(([device, row]) => (
                  <div key={row.key} className={SECTION_CLASS}>
                    <GpuSection name={shortCardName(device.name)} title={row.name} row={row} />
                  </div>
                ))}
                {ggufCards.map(({ key, device, name, vramTotalGb }) => (
                  <div key={key} className={SECTION_CLASS} data-testid="floating-monitor-gguf-card">
                    <GpuSection
                      name={name}
                      title={`${device.name ?? name} · ${t("settings.resources.gpu.ggufInference")}`}
                      tag="GGUF"
                      row={showDetails ? gpuTelemetryByDevice([device], detailMetrics).get(device) : undefined}
                    >
                      {vramTotalGb !== null && (
                        <MeterRow
                          label={t("settings.resources.liveMonitor.vram")}
                          hint={t("settings.resources.liveMonitor.vramHint")}
                          readout={formatGiBUsage(device.vram_used_gb ?? null, vramTotalGb)}
                          percent={
                            device.vram_used_gb == null
                              ? null
                              : clampPercent((device.vram_used_gb / vramTotalGb) * 100)
                          }
                          quiet={true}
                        />
                      )}
                    </GpuSection>
                  </div>
                ))}
                {gpuDropouts.map((drop) => (
                  <div key={drop.pci_id} className={SECTION_CLASS} data-testid="floating-monitor-gpu-dropout">
                    <GpuSection
                      name={shortCardName(drop.name)}
                      title={`${drop.name} · ${drop.pci_id}`}
                      tag={<DismissDropout drop={drop} />}
                    >
                      <div className="text-ui-11 leading-4">
                        <GpuDropoutNote drop={drop} />
                      </div>
                    </GpuSection>
                  </div>
                ))}
                {unusableGpus.map((name, position) => (
                  <div
                    // biome-ignore lint/suspicious/noArrayIndexKey: twin cards share a name.
                    key={position}
                    className={SECTION_CLASS}
                    data-testid="floating-monitor-gpu-unusable"
                  >
                    <GpuSection name={shortCardName(name)} title={name}>
                      <div className="text-ui-11 leading-4 text-muted-foreground">
                        {t("settings.resources.liveMonitor.gpuUnusableDetail")}
                      </div>
                    </GpuSection>
                  </div>
                ))}
                <div
                  className={cn(SECTION_CLASS, sideBySide && "grid grid-cols-2 gap-4")}
                >
                  <MeterRow
                    testId={unifiedRow ? "floating-monitor-memory" : "floating-monitor-ram"}
                    label={
                      unifiedRow
                        ? t("settings.resources.liveMonitor.memory")
                        : t("settings.resources.liveMonitor.ram")
                    }
                    hint={sideBySide ? `${ramAmount}. ${t("settings.resources.liveMonitor.ramHint")}` : t("settings.resources.liveMonitor.ramHint")}
                    readout={sideBySide && ramKnown ? `${Math.round(ramPercent)}%` : ramAmount}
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
                  <MeterRow
                    testId="floating-monitor-cpu"
                    label={t("settings.resources.liveMonitor.cpuLoad")}
                    hint={t("settings.resources.liveMonitor.cpuHint")}
                    readout={cpuPercent === null ? "--" : `${Math.round(cpuPercent)}%`}
                    percent={cpuPercent}
                  />
                  {cpuTemp !== null && <TemperatureRow celsius={cpuTemp} cpu />}
                  {packageW !== null && (
                    <MeterRow
                      testId="floating-monitor-cpu-power"
                      label={t("settings.resources.liveMonitor.power")}
                      readout={formatPower(packageW, null)}
                    />
                  )}
                  {showSwap && swap && (
                    <MeterRow
                      testId="floating-monitor-swap"
                      label={t("settings.resources.liveMonitor.swap")}
                      hint={t("settings.resources.liveMonitor.swapHint")}
                      readout={formatGiBUsage(swap.usedGb, swap.totalGb)}
                      percent={swap.percent}
                    />
                  )}
                </div>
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
                {showDetails && (
                  <LazyImportBoundary fallback={null}>
                    <Suspense fallback={null}>
                      <EnergyCard compact />
                    </Suspense>
                  </LazyImportBoundary>
                )}
                {ggufBuildLine && (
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
              </>
            )}
          </div>
        </div>
      </motion.div>
    </div>
  );
}

function useMonitorSystemInfo(polling: boolean): SystemInfoResponse {
  const system = useLiveMonitorStore((state) => state.system);
  const failures = useLiveMonitorStore((state) => state.systemFailures);
  return useMemo(() => {
    const info = system ?? getCachedSystemInfo();
    if (!info) {
      return { ...DEFAULT_SYSTEM, status: failures > 0 ? "unavailable" : "pending" };
    }
    return polling && failures >= STALE_AFTER_FAILED_POLLS ? { ...info, stale: true } : info;
  }, [system, failures, polling]);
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
  const onMonitorPage = pathname === "/monitor";
  const navigate = useNavigate();
  const [openedHere, setOpenedHere] = useState(false);

  // Dragging commits only on pointer up, so follow the painted width.
  const [paintedSettingsWidth, setPaintedSettingsWidth] = useState(0);
  useEffect(() => {
    if (!(isOpen && isChatRoute && settingsPanelOpen)) {
      setPaintedSettingsWidth(0);
      return;
    }
    // The narrow window's sheet portal can mount a frame later.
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

  const [paintedSidebarWidth, setPaintedSidebarWidth] = useState(0);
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

  // useIsMobile and the width stores do not notify on every resize.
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
  const [monitorWidth, setMonitorWidth] = useState(FLOATING_MONITOR_WIDTH);
  const { visible, suppressed, dockedBesideRunSettings } =
    getFloatingMonitorLayout({
      isOpen,
      isMobile,
      isChatRoute,
      settingsPanelOpen,
      redundant: onMonitorPage && !openedHere,
      settingsWidth,
      sidebarWidth,
      viewportWidth,
      monitorWidth,
      uiSpaceScale,
    });
  const refreshMs = useMonitorOverlayStore((state) =>
    monitorRefreshMs(state.refreshMs),
  );
  useLiveMonitorPolling(refreshMs, !visible);
  const systemInfo = useMonitorSystemInfo(visible);
  const [panelKey, setPanelKey] = useState(0);
  const wasOpenRef = useRef(isOpen);

  // Advance the key on close so reopening mid-exit mounts a fresh panel.
  useEffect(() => {
    if (wasOpenRef.current && !isOpen) {
      setPanelKey((current) => current + 1);
    }
    if (!onMonitorPage) {
      setOpenedHere(false);
    } else if (isOpen && !wasOpenRef.current) {
      setOpenedHere(true);
    }
    wasOpenRef.current = isOpen;
  }, [isOpen, onMonitorPage]);

  return (
    <AnimatePresence>
      {(visible || suppressed) && (
        <FloatingMonitorPanel
          key={panelKey}
          suppressed={suppressed}
          dockedBesideRunSettings={dockedBesideRunSettings}
          settingsWidth={settingsWidth}
          uiSpaceScale={uiSpaceScale}
          onRenderedWidth={setMonitorWidth}
          systemInfo={systemInfo}
          onClose={() => setIsOpen(false)}
          onOpenPage={() => {
            useSettingsDialogStore.getState().closeDialog();
            void navigate({ to: "/monitor" });
          }}
          onOpenSettings={() => useSettingsDialogStore.getState().openDialog("resources", {
              scrollTarget: "resources-floating-window",
            })}
        />
      )}
    </AnimatePresence>
  );
}
