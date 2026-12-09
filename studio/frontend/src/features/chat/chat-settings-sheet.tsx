// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FilterHorizontalCircleIcon } from "@/lib/hugeicons-derived";
import { createPortal } from "react-dom";
import { useInstructionsRequest, useRunSettingsDock } from "./stores/run-settings-dock";
import "@/i18n/en/surfaces";
// eslint-disable-next-line no-restricted-imports -- The characters barrel reaches back into @/features/chat (an import cycle).
import { useThreadScene } from "@/features/characters/chat/use-thread-scene";
// eslint-disable-next-line no-restricted-imports -- The characters barrel reaches back into @/features/chat (an import cycle).
import { consumeCastReveal, useCastReveal } from "@/features/characters/chat/cast-reveal";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { InfoHint } from "@/components/ui/info-hint";
import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import {
  InputGroup,
  InputGroupAddon,
  InputGroupInput,
} from "@/components/ui/input-group";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { usePlatformStore } from "@/config/env";
import {
  NumericValueInput,
  isServedByLlamaCpp,
  presetLoadSettingNames,
  snapSliderToStep,
} from "@/features/model-picker";
import { RetrievalSettingsSection } from "@/features/rag";
import { useLlamaUpdateCheck } from "@/hooks/use-llama-update-check";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { useSliderDraft } from "@/hooks/use-slider-draft";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import {
  CHAT_SETTINGS_WIDTH_MIN,
  clampChatSettingsWidth,
  useChatSettingsWidth,
} from "@/hooks/use-chat-settings-width";
import { useIsCompact } from "@/hooks/use-mobile";
import { translate, useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { openFilePicker } from "@/lib/open-file-picker";
import { steady } from "@/lib/steady";
import { toast } from "@/lib/toast";
import { cornerInsets, watchChatSettingsInset } from "@/lib/toast-offset";
import { cn } from "@/lib/utils";
import {
  ClipboardPasteIcon,
  Copy01Icon,
  Download01Icon,
  Edit03Icon,
  LinkSquare02Icon,
  MoreHorizontalIcon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { type CSSProperties, Fragment, type ReactNode } from "react";
import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { OpenAICodeExecSection } from "./components/openai-code-exec-section";
import { ImportPresetDialog } from "./components/import-preset-dialog";
import {
  SystemPromptEditorDialog,
  type SystemPromptEditorValue,
} from "./components/system-prompt-editor-dialog";
import { PermissionModeDropdown } from "./permission-mode-select";
import { ensureServedWindow } from "./served-window-refresh";
import { servedWindowsVersion, subscribeServedWindows } from "./served-windows";
import { resyncInferenceStatusAfterServerModelChange } from "./hooks/use-chat-model-runtime";
import { useSystemPromptDraft } from "./hooks/use-system-prompt-draft";
import {
  type ExternalProviderConfig,
  getExternalProviderApiKey,
  parseExternalModelId,
  promptCacheTtlAppliesToModel,
  promptCachingAppliesToModel,
  providerModelSupportsStudioTools,
} from "./external-providers";
import {
  BUILTIN_PRESETS,
  BUILTIN_PRESET_NAMES,
  type Preset,
  applyPresetForProvider,
  getBuiltinVariantName,
  getOrderedPresets,
  getPresetSaveState,
  getPresetSource,
  editedSamplingKey,
  isSamePresetConfig,
  MAX_TOKENS_MIN,
  localMaxTokensCeiling,
  toPresetParams,
} from "./presets/preset-policy";
import {
  mergeImportedPresets,
  parseImportedPresets,
  presetExportFilename,
  serializePresetForClipboard,
  serializePresetsForExport,
} from "./presets/preset-io";
import {
  applyPresetLoadConfig,
  capturePresetLoadConfig,
  formatPresetLoadConfigSummary,
  isSamePresetLoadConfig,
} from "./presets/preset-load-config";
import {
  type ProviderCapabilities,
  externalMaxTokensUnboundedAtMax,
  externalServedWindowPending,
  getExternalMaxOutputTokens,
  getExternalMinOutputTokens,
  modelCatalogVersion,
  providerSupportsBuiltinCodeExecution,
  providerSupportsFastMode,
  resolveExternalMaxTokensClamp,
  subscribeModelCatalog,
} from "./provider-capabilities";
import {
  clearInheritedSystemPrompt,
  isLocalModelPath,
  UNLIMITED_TOOL_CALLS,
} from "./stores/chat-runtime-store";
import { inheritedSystemPrompt, useRunSettingsStore as useChatRuntimeStore } from "./stores/compare-settings-store";
import {
  DEFAULT_INFERENCE_PARAMS,
  MAX_SAMPLING_SEED,
  modelReadsSamplingSeed,
  type InferenceParams,
} from "./types/runtime";

import { effectiveMinPMode, isMinPMode } from "./lib/min-p-policy";
import { mlxSpecFallbackMessage } from "./lib/mlx-spec-fallback";
import { resolveQwenThinkingParams } from "./utils/qwen-sampling-table";

// Only character chats show it, so ordinary chats do not load it.
const CharacterChatPanel = lazy(() =>
  import("@/features/characters/chat/character-chat-panel").then((m) => ({ default: m.CharacterChatPanel })),
);

const SamplingFooter = lazy(() => import("./components/sampling-footer"));
const CHAT_SETTINGS_TOP =
  "var(--chat-settings-top, var(--studio-custom-titlebar-height, 0px))";
const CHAT_SETTINGS_DOCKED_WIDTH_VAR = "--studio-chat-settings-docked-width";
const CHAT_SETTINGS_POPOVER_WIDTH = 420;
const CHAT_SETTINGS_POPOVER_MIN = 300;
const CHAT_SETTINGS_POPOVER_MAX = 640;
const CHAT_SETTINGS_POPOVER_KEY = "unsloth_run_settings_popover_width";

function clampPopoverWidth(width: number): number {
  return Math.round(Math.min(CHAT_SETTINGS_POPOVER_MAX, Math.max(CHAT_SETTINGS_POPOVER_MIN, width)));
}

function storedPopoverWidth(): number {
  try {
    const value = Number(window.localStorage.getItem(CHAT_SETTINGS_POPOVER_KEY));
    return value > 0 ? clampPopoverWidth(value) : CHAT_SETTINGS_POPOVER_WIDTH;
  } catch {
    return CHAT_SETTINGS_POPOVER_WIDTH;
  }
}

function rememberPopoverWidth(width: number): void {
  try {
    window.localStorage.setItem(CHAT_SETTINGS_POPOVER_KEY, String(width));
  } catch {
  }
}

export { defaultInferenceParams, type Preset } from "./presets/preset-policy";
export type { InferenceParams } from "./types/runtime";

function canUseStorage(): boolean {
  return typeof window !== "undefined";
}

export const ParamSlider = steady(function ParamSlider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  onDraft,
  format,
  info,
  valueSize,
  disabled,
  inline,
  labelClassName,
  sliderClassName,
  commitWhileDragging = false,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  onDraft?: (value: number | null) => void;
  format?: (value: number) => string | undefined;
  info?: ReactNode;
  valueSize?: number;
  disabled?: boolean;
  inline?: boolean;
  labelClassName?: string;
  sliderClassName?: string;
  commitWhileDragging?: boolean;
}) {
  const commit = (v: number) => onChange(snapSliderToStep(v, step, min, max));
  const { draft, sliderProps: draftProps } = useSliderDraft(
    value,
    commit,
    onDraft,
  );
  const sliderProps = commitWhileDragging
    ? { value: [value], onValueChange: ([v]: number[]) => commit(v) }
    : draftProps;
  const shown = draft ?? value;
  if (inline) {
    return (
      <div className="flex items-center gap-3">
        <div
          className={cn(
            "flex min-w-[calc(104px*var(--ui-space-scale,1))] shrink-0 items-center gap-1.5",
            labelClassName,
          )}
        >
          <span className="text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
            {label}
          </span>
          {info && <InfoHint>{info}</InfoHint>}
        </div>
        <Slider
          min={min}
          max={max}
          step={step}
          {...sliderProps}
          className={cn("min-w-0 flex-1", sliderClassName)}
          disabled={disabled}
        />
        <NumericValueInput
          value={shown}
          min={min}
          max={max}
          step={step}
          onChange={onChange}
          displayValue={format?.(shown)}
          ariaLabel={label}
          size={valueSize ?? 4}
          className="panel-number-input"
          disabled={disabled}
        />
      </div>
    );
  }
  return (
    <div className="space-y-2">
      <div className="flex min-h-8 items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
            {label}
          </span>
          {info && <InfoHint>{info}</InfoHint>}
        </div>
        <NumericValueInput
          value={shown}
          min={min}
          max={max}
          step={step}
          onChange={onChange}
          displayValue={format?.(shown)}
          ariaLabel={label}
          size={valueSize ?? 4}
          className="panel-number-input"
          disabled={disabled}
        />
      </div>
      <Slider
        min={min}
        max={max}
        step={step}
        {...sliderProps}
        disabled={disabled}
      />
    </div>
  );
}, ["onChange", "onDraft"]);

const COLLAPSIBLE_STATE_KEY = "unsloth_chat_collapsible_state";

function loadCollapsibleState(): Record<string, boolean> {
  if (!canUseStorage()) return {};
  try {
    const raw = localStorage.getItem(COLLAPSIBLE_STATE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (
      typeof parsed !== "object" ||
      parsed === null ||
      Array.isArray(parsed)
    ) {
      return {};
    }
    return Object.fromEntries(
      Object.entries(parsed).filter(
        (entry): entry is [string, boolean] => typeof entry[1] === "boolean",
      ),
    );
  } catch (error) {
    console.warn("Failed to load collapsible state from localStorage:", error);
    return {};
  }
}

function saveCollapsibleOpen(label: string, open: boolean) {
  if (!canUseStorage()) return;
  try {
    const state = loadCollapsibleState();
    state[label] = open;
    localStorage.setItem(COLLAPSIBLE_STATE_KEY, JSON.stringify(state));
  } catch {
    // ignore
  }
}

function CollapsibleSection({
  label,
  stateKey = label,
  labelHref,
  headerAction,
  onLabelClick,
  children,
  defaultOpen = false,
  first = false,
  reveal = false,
  onRevealed,
}: {
  label: string;
  /** Saved open state is filed under this, so it survives a language change. */
  stateKey?: string;
  /** Makes the label an external link; link and chevron are siblings, not <a> in <button>. */
  labelHref?: string;
  headerAction?: ReactNode;
  onLabelClick?: () => void;
  children?: ReactNode;
  defaultOpen?: boolean;
  first?: boolean;
  /** Opens the section and scrolls it into view, whatever was saved; onRevealed then clears it. */
  reveal?: boolean;
  onRevealed?: () => void;
}) {
  const t = useT();
  const [open, setOpen] = useState(() => {
    const saved = loadCollapsibleState();
    return Object.hasOwn(saved, stateKey) ? saved[stateKey] : defaultOpen;
  });
  if (reveal && !open) setOpen(true);
  const sectionRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!reveal) return;
    sectionRef.current?.scrollIntoView({ block: "nearest" });
    onRevealed?.();
  }, [reveal, onRevealed]);

  const toggle = () => {
    const next = !open;
    setOpen(next);
    saveCollapsibleOpen(stateKey, next);
  };

  const headerClasses = cn(
    "flex w-full items-center justify-between text-ui-12 font-medium normal-case tracking-[0.04em] text-nav-fg-muted transition-colors focus-visible:outline-none focus-visible:ring-0",
    // pt-2 centers the first label on the sidebar's New chat row.
    first ? "pt-2 pb-5" : "py-5",
  );

  return (
    <div
      ref={sectionRef}
      className={cn(
        !first && "border-t border-[rgb(0_0_0_/_calc(0.13*var(--contrast-edge-gain,1)))] dark:border-[rgb(255_255_255_/_calc(0.09*var(--contrast-edge-gain,1)))]",
      )}
    >
      {labelHref ? (
        <div className={headerClasses}>
          <a
            href={labelHref}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex cursor-pointer items-center gap-1 leading-none transition-colors hover:text-nav-fg"
          >
            <span>{label}</span>
            <HugeiconsIcon icon={LinkSquare02Icon} className="size-3" />
          </a>
          <button
            type="button"
            onClick={toggle}
            aria-label={open ? t("runSettings.collapseSection", { label }) : t("runSettings.expandSection", { label })}
            className="flex shrink-0 cursor-pointer items-center leading-none transition-colors hover:text-nav-fg"
          >
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              className={cn("size-3.5", open ? "rotate-0" : "-rotate-90")}
            />
          </button>
        </div>
      ) : headerAction ? (
        <div className={headerClasses}>
          <button
            type="button"
            onClick={onLabelClick ?? toggle}
            className="flex min-w-0 flex-1 cursor-pointer items-center text-left leading-none transition-colors hover:text-nav-fg"
          >
            <span className="leading-none">{label}</span>
          </button>
          <span className="flex shrink-0 items-center gap-1">
            {headerAction}
            <button
              type="button"
              onClick={toggle}
              aria-label={open ? t("runSettings.collapseSection", { label }) : t("runSettings.expandSection", { label })}
              className="flex shrink-0 cursor-pointer items-center leading-none transition-colors hover:text-nav-fg"
            >
              <HugeiconsIcon
                icon={ChevronDownStandardIcon}
                className={cn("size-3.5", open ? "rotate-0" : "-rotate-90")}
              />
            </button>
          </span>
        </div>
      ) : (
        <button
          type="button"
          onClick={toggle}
          className={cn("cursor-pointer hover:text-nav-fg", headerClasses)}
        >
          <span className="leading-none">{label}</span>
          <span className="flex shrink-0 items-center leading-none">
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              className={cn("size-3.5", open ? "rotate-0" : "-rotate-90")}
            />
          </span>
        </button>
      )}
      {open && <div className="pb-5">{children}</div>}
    </div>
  );
}

interface ChatSettingsPanelProps {
  open: boolean;
  /** Stays the same when a new chat gets its id. */
  chatKey: string;
  onOpenChange?: (open: boolean) => void;
  actionsBefore?: ReactNode;
  actionsAfter?: ReactNode;
  modelConfig?: ReactNode;
  /** Rendered last, collapsed by default. */
  modelInfo?: ReactNode;
  isExternalModel?: boolean;
  providerCapabilities?: ProviderCapabilities | null;
  activeExternalProvider?: ExternalProviderConfig | null;
  onExternalProviderChange?: (provider: ExternalProviderConfig) => void;
  externalProviderType?: string | null;
}

function specFallbackMessage({
  reason,
  drafter,
  isLocalGguf,
  updateAvailable,
}: {
  reason: string;
  drafter: "MTP" | "DSpark" | "DFlash" | "ngram-mod";
  isLocalGguf: boolean;
  updateAvailable: boolean;
}): string {
  switch (reason) {
    case "mla_mtp_disabled":
      return translate("runSettings.specFallback.mlaMtpDisabled");
    case "mtp_partial_offload":
      // Not the default copy: this build supports MTP, and a Manual layer count is the user's choice.
      return translate("runSettings.specFallback.mtpPartialOffload");
    case "drafter_no_vram":
      // Only the drafter is off: the backend substitutes zero-VRAM ngram-mod where available.
      return translate("runSettings.specFallback.drafterNoVram", { drafter });
    case "drafter_moe_spill":
      return translate("runSettings.specFallback.drafterMoeSpill", { drafter });
    case "runtime_error":
      return translate("runSettings.specFallback.runtimeError", { drafter });
    case "drafter_unloadable":
      // The file is present but unloadable as a draft, so neither placement nor network is the remedy.
      return translate("runSettings.specFallback.drafterUnloadable");
    case "drafter_not_found":
      if (drafter === "DSpark") {
        return isLocalGguf
          ? translate("runSettings.specFallback.dsparkNotFoundLocal")
          : translate("runSettings.specFallback.dsparkNotFoundRemote");
      }
      if (drafter === "DFlash") {
        return isLocalGguf
          ? translate("runSettings.specFallback.dflashNotFoundLocal")
          : translate("runSettings.specFallback.dflashNotFoundRemote");
      }
      return isLocalGguf
        ? translate("runSettings.specFallback.mtpNotFoundLocal")
        : translate("runSettings.specFallback.mtpNotFoundRemote");
    default:
      return `${translate("runSettings.specFallback.notInBuild", { drafter })}${
        updateAvailable ? ` ${translate("runSettings.specFallback.updateToEnable")}` : ""
      }`;
  }
}

export function ChatSettingsPanel({
  open,
  chatKey,
  onOpenChange,
  actionsBefore = null,
  actionsAfter = null,
  modelConfig = null,
  modelInfo = null,
  isExternalModel = false,
  providerCapabilities = null,
  activeExternalProvider = null,
  onExternalProviderChange,
  externalProviderType = null,
}: ChatSettingsPanelProps) {
  const asideRef = useRef<HTMLElement>(null);
  const t = useT();
  const params = useChatRuntimeStore((s) => s.params);
  const setParams = useChatRuntimeStore((s) => s.setParams);
  const activeThreadId = useChatRuntimeStore((s) => s.activeThreadId);
  const threadScene = useThreadScene(activeThreadId);
  const characterChat = threadScene !== null;
  const castReveal = useCastReveal((state) => state.pending);
  const {
    width: settingsWidth,
    max: settingsMax,
    scale: settingsScale,
    stored: settingsStored,
    setWidth: setSettingsWidth,
    resetWidth: resetSettingsWidth,
  } = useChatSettingsWidth();
  // Unknown providers use the OpenAI-compat shape, so these flags never undercount.
  const showTemperature =
    !isExternalModel || Boolean(providerCapabilities?.temperature);
  const showTopP = !isExternalModel || Boolean(providerCapabilities?.topP);
  const showTopK = !isExternalModel || Boolean(providerCapabilities?.topK);
  const isVllm = isExternalModel && externalProviderType === "vllm";
  const showMinP = !isExternalModel || Boolean(providerCapabilities?.minP);
  const showRepetitionPenalty =
    !isExternalModel || Boolean(providerCapabilities?.repetitionPenalty);
  const showPresencePenalty =
    !isExternalModel || Boolean(providerCapabilities?.presencePenalty);
  const isCompact = useIsCompact();
  const dockSlot = useRunSettingsDock((state) => state.slot);
  const [popoverWidth, setPopoverWidth] = useState(storedPopoverWidth);
  const uiSpaceScale = useUiSpaceScale();
  const activeGgufVariant = useChatRuntimeStore((s) => s.activeGgufVariant);
  const loadedIsGguf = useChatRuntimeStore((s) => s.loadedIsGguf);
  const activeNativePathToken = useChatRuntimeStore(
    (s) => s.activeNativePathToken,
  );
  useEffect(() => {
    const aside = asideRef.current;
    const scroller = aside?.querySelector<HTMLElement>(".run-settings-scroll");
    if (!open || isCompact || !dockSlot || !aside || !scroller) return;
    const measure = () =>
      aside.style.setProperty("--run-settings-scrollbar", `${scroller.offsetWidth - scroller.clientWidth}px`);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(scroller);
    if (scroller.firstElementChild) observer.observe(scroller.firstElementChild);
    return () => {
      observer.disconnect();
      aside.style.removeProperty("--run-settings-scrollbar");
    };
  }, [open, isCompact, dockSlot]);
  useEffect(() => {
    if (!open || isCompact || !dockSlot) return;
    const outside = (event: PointerEvent) => {
      const target = event.target as Element | null;
      if (!target || asideRef.current?.contains(target)) return;
      if (target.closest("[data-run-settings-toggle], [data-radix-popper-content-wrapper], [role=dialog]")) return;
      onOpenChange?.(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented) onOpenChange?.(false);
    };
    document.addEventListener("pointerdown", outside, true);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside, true);
      document.removeEventListener("keydown", escape);
    };
  }, [open, isCompact, dockSlot, onOpenChange]);
  useEffect(() => {
    if (!open || isCompact || dockSlot) return;
    return watchChatSettingsInset(
      cornerInsets,
      asideRef.current,
      settingsWidth * settingsScale,
      uiSpaceScale,
    );
  }, [open, isCompact, dockSlot, settingsWidth, settingsScale, uiSpaceScale]);
  useEffect(() => {
    const panel = asideRef.current;
    if (!open || isCompact || dockSlot || !panel) return;
    // On the strip, not <html>: an inherited root var restyles the thread every drag frame.
    let frame: HTMLElement | null = null;
    const apply = () => {
      const next = document.querySelector<HTMLElement>(
        '[data-slot="sidebar-container"][data-windows-glass-frame]',
      );
      if (frame && frame !== next) {
        frame.style.removeProperty(CHAT_SETTINGS_DOCKED_WIDTH_VAR);
        frame.removeAttribute("data-run-settings-docked");
      }
      frame = next;
      frame?.setAttribute("data-run-settings-docked", "");
      // Unrounded: offsetWidth leaves a sub-pixel seam.
      frame?.style.setProperty(
        CHAT_SETTINGS_DOCKED_WIDTH_VAR,
        `${panel.getBoundingClientRect().width}px`,
      );
    };
    apply();
    const observer = new ResizeObserver(apply);
    observer.observe(panel);
    const pinObserver = new MutationObserver(apply);
    pinObserver.observe(document.documentElement, {
      attributeFilter: ["data-sidebar-glass-frame"],
    });
    return () => {
      observer.disconnect();
      pinObserver.disconnect();
      frame?.style.removeProperty(CHAT_SETTINGS_DOCKED_WIDTH_VAR);
      frame?.removeAttribute("data-run-settings-docked");
    };
  }, [open, isCompact, dockSlot]);
  const currentCheckpoint = params.checkpoint;
  const activeModelIsLocal = useChatRuntimeStore(
    (s) => s.activeModelIsLocal,
  );
  const loadedContextLength = useChatRuntimeStore((s) => s.loadedContextLength);
  const isGguf = isServedByLlamaCpp({
    loadedIsGguf,
    activeGgufVariant,
    activeNativePathToken,
    checkpoint: currentCheckpoint,
  });
  const activeModel = useChatRuntimeStore(
    (s) => s.models.find((m) => m.id === currentCheckpoint) ?? null,
  );
  const loadedEngine = useChatRuntimeStore((s) => s.loadedEngine);
  // Same call the request body makes, so the panel cannot offer a seed the body drops.
  const showSeed = modelReadsSamplingSeed(activeModel, loadedEngine);
  const platformDeviceType = usePlatformStore((s) => s.deviceType);
  // Unified memory, not just Darwin: an Intel Mac spills to system RAM like a PC.
  const isUnifiedMemory = usePlatformStore((s) => s.appleSilicon);
  const platformChatOnlyReason = usePlatformStore((s) => s.chatOnlyReason);
  const platformMlxInference = usePlatformStore((s) => s.mlxInference);
  const loadSettingNames = presetLoadSettingNames(
    isGguf,
    platformDeviceType,
    platformChatOnlyReason,
    platformMlxInference,
  );
  // The backend's own classification: the native token survives a switch to a remote GGUF, and
  // org/name.gguf is a repo id, not a file.
  const isLocalGguf =
    isGguf && (activeModelIsLocal || isLocalModelPath(currentCheckpoint ?? ""));
  const maxContextLength = useChatRuntimeStore(
    (s) => s.maxContextLength,
  );
  const customContextLength = useChatRuntimeStore((s) => s.customContextLength);
  const kvCacheDtype = useChatRuntimeStore((s) => s.kvCacheDtype);
  const mlxKvQuant = useChatRuntimeStore((s) => s.mlxKvQuant);
  const gpuMemoryMode = useChatRuntimeStore((s) => s.gpuMemoryMode);
  const gpuLayers = useChatRuntimeStore((s) => s.gpuLayers);
  const nCpuMoe = useChatRuntimeStore((s) => s.nCpuMoe);
  const tensorParallel = useChatRuntimeStore((s) => s.tensorParallel);
  const disableVision = useChatRuntimeStore((s) => s.disableVision);
  const specDraftNMax = useChatRuntimeStore((s) => s.specDraftNMax);
  const nParallel = useChatRuntimeStore((s) => s.nParallel);
  const reasoningBudget = useChatRuntimeStore((s) =>
    s.reasoningBudget === s.loadedReasoningBudget
      ? (s.loadedReasoningBudgetRequested ?? s.reasoningBudget)
      : s.reasoningBudget,
  );
  const reasoningBudgetMessage = useChatRuntimeStore(
    (s) =>
      s.reasoningBudgetMessage === s.loadedReasoningBudgetMessage
        ? (s.loadedReasoningBudgetMessageRequested ?? s.reasoningBudgetMessage)
        : s.reasoningBudgetMessage,
  );
  const nBatch = useChatRuntimeStore((s) => s.nBatch);
  const nUbatch = useChatRuntimeStore((s) => s.nUbatch);
  const speculativeType = useChatRuntimeStore((s) => s.speculativeType);
  const specFallbackReason = useChatRuntimeStore((s) => s.specFallbackReason);
  const specDrafterKind = useChatRuntimeStore((s) => s.specDrafterKind);
  const loadedSpeculativeType = useChatRuntimeStore(
    (s) => s.loadedSpeculativeType,
  );
  // The loaded kind, not the pending control: the notice explains a fallback that already happened.
  const speculativeDrafterLabel: "MTP" | "DSpark" | "DFlash" | "ngram-mod" =
    // Before the drafter kind: ngram-mod opens none, so spec_drafter_kind still holds MTP's.
    loadedSpeculativeType === "ngram"
      ? "ngram-mod"
      : (specDrafterKind ?? speculativeType) === "dspark"
        ? "DSpark"
        : (specDrafterKind ?? speculativeType) === "dflash"
          ? "DFlash"
          : "MTP";
  const mtpUpdatable =
    specFallbackReason === "binary_no_mtp" ||
    specFallbackReason === "binary_outdated";
  const {
    status: llamaUpdateStatus,
    applying: llamaUpdating,
    apply: applyLlamaUpdate,
  } = useLlamaUpdateCheck({
    enabled: mtpUpdatable,
    onReloadRequired: resyncInferenceStatusAfterServerModelChange,
  });
  const handleMtpUpdate = useCallback(async () => {
    const result = await applyLlamaUpdate();
    if (result.ok) {
      const reloadHint = result.reloadRequired
        ? /reloaded/i.test(result.message ?? "")
          ? ` ${translate("runSettings.llama.modelReloaded")}`
          : ` ${translate("runSettings.llama.reloadToEnable", { drafter: speculativeDrafterLabel })}`
        : "";
      toast.success(
        `${translate("runSettings.llama.updated", {
          tag: result.tag ?? translate("runSettings.llama.latestBuild"),
        })}${reloadHint}`,
      );
    } else {
      toast.error(
        translate("runSettings.llama.updateFailed", {
          error: result.error ?? translate("runSettings.llama.unknownError"),
        }),
      );
    }
  }, [applyLlamaUpdate, speculativeDrafterLabel]);
  const loadedEffectiveContext = customContextLength ?? loadedContextLength;
  const showSpecFallback =
    !isExternalModel &&
    isGguf &&
    specFallbackReason != null &&
    (speculativeType === "auto" ||
      speculativeType === "mtp" ||
      speculativeType === "mtp+ngram" ||
      speculativeType === "dspark" ||
      speculativeType === "dflash" ||
      // ngram-mod runs no drafter, so only the binary stand-down reaches it.
      speculativeType === "ngram");
  const loadedIsMlx = useChatRuntimeStore((s) => s.loadedIsMlx);
  const mlxSpecFallback =
    !isExternalModel && loadedIsMlx && specFallbackReason != null
      ? mlxSpecFallbackMessage(specFallbackReason, specDrafterKind)
      : null;
  const showContextVramWarning =
    !isExternalModel &&
    isGguf &&
    maxContextLength != null &&
    loadedEffectiveContext != null &&
    loadedEffectiveContext > maxContextLength;
  const showLoadedDiagnostics =
    showSpecFallback || mlxSpecFallback != null || showContextVramWarning;
  const hasModelContent = showLoadedDiagnostics;
  const setActivePresetSource = useChatRuntimeStore(
    (s) => s.setActivePresetSource,
  );
  const activePresetSource = useChatRuntimeStore((s) => s.activePresetSource);
  const customPresets = useChatRuntimeStore((s) => s.customPresets);
  const setCustomPresets = useChatRuntimeStore((s) => s.setCustomPresets);
  const activePreset = useChatRuntimeStore((s) => s.activePreset);
  const setActivePreset = useChatRuntimeStore((s) => s.setActivePreset);
  const settingsHydrated = useChatRuntimeStore((s) => s.settingsHydrated);
  const threadScopedSettingsPending = useChatRuntimeStore(
    (s) => s.threadScopedSettingsPending,
  );

  const baseContext = loadedContextLength;
  const [presetNameInput, setPresetNameInput] = useState(activePreset);
  const [systemPromptEditorOpen, setSystemPromptEditorOpen] = useState(false);
  const [importPresetOpen, setImportPresetOpen] = useState(false);
  const systemPromptInherited = useChatRuntimeStore(
    (s) =>
      systemPromptEditorOpen &&
      !s.threadScopedSettingsPending &&
      inheritedSystemPrompt() !== undefined,
  );
  // Held here, not in the dialog: the Sheet/aside switch at the compact breakpoint remounts it.
  const systemPromptDraft = useSystemPromptDraft(chatKey);
  // Raw draft until blur: clamping mid-entry would rewrite the box.
  const [seedDraft, setSeedDraft] = useState<string | null>(null);
  // Save's mousedown blurs before React re-renders, so onClick needs this pre-blur commit value.
  const committedSeed = useMemo<number | null>(() => {
    if (seedDraft === null) return params.seed ?? null;
    const digits = seedDraft.replace(/^0+(?=\d)/, "");
    if (digits === "") return null;
    return digits.length > 10
      ? MAX_SAMPLING_SEED
      : Math.min(Number(digits), MAX_SAMPLING_SEED);
  }, [params.seed, seedDraft]);
  const paramsWithCommittedSeed = useMemo(
    () =>
      committedSeed === (params.seed ?? null)
        ? params
        : { ...params, seed: committedSeed },
    [committedSeed, params],
  );
  // Removing a focused element fires no blur, so drop the draft here.
  useEffect(() => {
    setSeedDraft(null);
  }, [currentCheckpoint, showSeed]);
  const systemPromptBoxRef = useRef<HTMLTextAreaElement>(null);
  const promptObserverRef = useRef<ResizeObserver | null>(null);
  const measurePromptRef = useRef<() => void>(() => {});
  // Callback ref: the textarea remounts when the section reopens.
  const attachPromptBox = useCallback((node: HTMLTextAreaElement | null) => {
    systemPromptBoxRef.current = node;
    promptObserverRef.current?.disconnect();
    promptObserverRef.current = null;
    if (!node || typeof ResizeObserver === "undefined") return;
    // A drag resizes via a custom property without re-rendering.
    const observer = new ResizeObserver(() => measurePromptRef.current());
    observer.observe(node);
    // The height is inline, so watch the frame: opening a panel changes the wrap width.
    if (node.parentElement) observer.observe(node.parentElement);
    promptObserverRef.current = observer;
    measurePromptRef.current();
  }, []);
  const [activePresetBaseline, setActivePresetBaseline] = useState(params);
  const presets = useMemo(() => {
    return getOrderedPresets(customPresets);
  }, [customPresets]);
  const activePresetDefinition = useMemo(
    () => presets.find((preset) => preset.name === activePreset) ?? null,
    [activePreset, presets],
  );
  const activeCustomPreset = useMemo(
    () => customPresets.find((preset) => preset.name === activePreset) ?? null,
    [activePreset, customPresets],
  );
  const activeBuiltinPreset = useMemo(
    () =>
      BUILTIN_PRESETS.find((preset) => preset.name === activePreset) ?? null,
    [activePreset],
  );
  const hasUnsavedPresetChanges = useMemo(() => {
      if (activePresetDefinition == null) {
        return false;
      }
      const samplingChanged =
        activePresetDefinition.name === "Default"
          ? activePresetSource === "modified" ||
            committedSeed !== (params.seed ?? null)
          : !isSamePresetConfig(
              activePresetDefinition.params,
              paramsWithCommittedSeed,
            );
      const currentLoadConfig = capturePresetLoadConfig();
      const loadChanged = !isSamePresetLoadConfig(
        activePresetDefinition.loadConfig,
        currentLoadConfig,
      );
      return samplingChanged || loadChanged;
  }, [
    activePresetDefinition,
    activePresetSource,
    params,
    committedSeed,
    paramsWithCommittedSeed,
    customContextLength,
    loadedContextLength,
    kvCacheDtype,
    mlxKvQuant,
    gpuMemoryMode,
    gpuLayers,
    nCpuMoe,
    tensorParallel,
    disableVision,
    speculativeType,
    specDraftNMax,
    nParallel,
    reasoningBudget,
    reasoningBudgetMessage,
    nBatch,
    nUbatch,
    params.maxSeqLength,
  ]);
  const activePresetLoadSummary = useMemo(
    () => formatPresetLoadConfigSummary(activePresetDefinition?.loadConfig),
    [activePresetDefinition],
  );
  const currentLoadSummary = useMemo(
    () => formatPresetLoadConfigSummary(capturePresetLoadConfig()),
    [
      customContextLength,
      loadedContextLength,
      kvCacheDtype,
      mlxKvQuant,
      gpuMemoryMode,
      gpuLayers,
      nCpuMoe,
      tensorParallel,
      disableVision,
      speculativeType,
      specDraftNMax,
      nParallel,
      reasoningBudget,
      reasoningBudgetMessage,
      nBatch,
      nUbatch,
      params.maxSeqLength,
    ],
  );
  const presetSaveState = useMemo(
    () =>
      getPresetSaveState({
        rawName: presetNameInput,
        activePreset,
        presets,
        hasUnsavedPresetChanges,
      }),
    [activePreset, hasUnsavedPresetChanges, presetNameInput, presets],
  );
  const currentSystemPrompt = params.systemPrompt ?? "";
  const currentSystemVariables = params.systemVariables ?? "";
  const externalSelection = currentCheckpoint
    ? parseExternalModelId(currentCheckpoint)
    : null;
  // Budget, duration and dedupe are knobs of Unsloth's own tool loop, which external turns run
  // only when the provider supports Unsloth tools (`=== true`, the same test the request uses).
  const showStudioToolLoopControls =
    !isExternalModel ||
    providerModelSupportsStudioTools(
      externalProviderType,
      externalSelection?.modelId,
    ) === true;

  const showPromptCacheTtlControl = Boolean(
    activeExternalProvider &&
      promptCacheTtlAppliesToModel(
        activeExternalProvider.providerType,
        externalSelection?.modelId,
      ),
  );
  const showPromptCachingControl =
    activeExternalProvider != null &&
    promptCachingAppliesToModel(
      activeExternalProvider.providerType,
      externalSelection?.modelId,
    );
  const promptCachingEnabled =
    activeExternalProvider?.enablePromptCaching !== false;
  // The OpenRouter cap comes from the live catalog, which can land after this panel renders.
  useSyncExternalStore(subscribeModelCatalog, modelCatalogVersion);
  useSyncExternalStore(subscribeServedWindows, servedWindowsVersion);
  // The panel stays mounted, so re-read on open.
  useEffect(() => {
    if (open && isExternalModel) ensureServedWindow(activeExternalProvider);
  }, [activeExternalProvider, isExternalModel, open]);
  const maxTokensMax = isExternalModel
    ? getExternalMaxOutputTokens(
        externalProviderType,
        externalSelection?.modelId,
        activeExternalProvider?.maxOutputTokens,
        activeExternalProvider,
      )
    : localMaxTokensCeiling(baseContext, params.maxSeqLength);
  const maxTokensUnboundedAtMax =
    isExternalModel &&
    externalMaxTokensUnboundedAtMax(
      externalProviderType,
      externalSelection?.modelId,
      activeExternalProvider?.maxOutputTokens,
    );
  const showOpenAICodeExecSection =
    activeExternalProvider != null &&
    providerSupportsBuiltinCodeExecution(
      activeExternalProvider.providerType,
      externalSelection?.modelId,
      activeExternalProvider.baseUrl,
    ) &&
    activeExternalProvider.providerType === "openai";
  const showFastModeControl =
    activeExternalProvider?.providerType === "anthropic" &&
    providerSupportsFastMode(
      activeExternalProvider.providerType,
      externalSelection?.modelId,
    );
  const openAiApiKeyForSection =
    activeExternalProvider && !activeExternalProvider.hasApiKey
      ? getExternalProviderApiKey(activeExternalProvider.id) || null
      : null;

  function set<K extends keyof InferenceParams>(key: K) {
    return (v: InferenceParams[K]) => {
      const nextParams = {
        ...useChatRuntimeStore.getState().params,
        [key]: v,
        ...(key === "minP" ? { minPMode: "custom" as const } : {}),
      };
      const nextSource = isSamePresetConfig(activePresetBaseline, nextParams)
        ? getPresetSource(activePreset)
        : "modified";
      setActivePresetSource(nextSource, editedSamplingKey(key));
      setParams(nextParams, {
        minPChoiceEdited: key === "minP" || key === "minPMode",
      });
    };
  }

  const setSeed = set("seed");

  useEffect(() => {
    const clampedMaxTokens = resolveExternalMaxTokensClamp({
      settingsHydrated,
      hasActiveExternalProvider: activeExternalProvider != null,
      isExternalModel,
      maxTokens: params.maxTokens,
      maxTokensMax,
      windowPending:
        isExternalModel &&
        externalServedWindowPending(
          externalProviderType,
          externalSelection?.modelId,
          activeExternalProvider?.maxOutputTokens,
          activeExternalProvider,
        ),
    });
    if (clampedMaxTokens == null) {
      return;
    }
    const nextParams = { ...params, maxTokens: clampedMaxTokens };
    const nextSource = isSamePresetConfig(activePresetBaseline, nextParams)
      ? getPresetSource(activePreset)
      : "modified";
    setActivePresetSource(nextSource);
    setParams(nextParams);
  }, [
    activeExternalProvider,
    activePreset,
    activePresetBaseline,
    externalProviderType,
    externalSelection?.modelId,
    isExternalModel,
    maxTokensMax,
    setParams,
    params,
    settingsHydrated,
    setActivePresetSource,
  ]);

  function applyPresetParamsWithinCurrentLimits(
    preset: Preset,
  ): InferenceParams {
    const nextParams = applyPresetForProvider(params, preset, isVllm ? "vllm" : null);
    // Without a provider maxTokensMax is the fallback, so applying here would lower it for good.
    if (!isExternalModel || activeExternalProvider == null) return nextParams;
    return {
      ...nextParams,
      maxTokens: Math.min(nextParams.maxTokens, maxTokensMax),
    };
  }

  function applyPreset(name: string) {
    if (!settingsHydrated) {
      return;
    }
    const p = presets.find((pr) => pr.name === name);
    if (p) {
      setParams(applyPresetParamsWithinCurrentLimits(p), {
        minPChoiceEdited: true,
        fromPreset: true,
        pinsSampling: getPresetSource(name) === "custom",
      });
      if (p.loadConfig) {
        applyPresetLoadConfig(p.loadConfig);
      }
      setActivePreset(name);
      setActivePresetSource(getPresetSource(name));
      if (p.loadConfig && params.checkpoint) {
        toast.info(translate("runSettings.preset.reloadToApply"));
      }
    }
  }

  function savePresetWithName(rawName: string) {
    if (!settingsHydrated) {
      return;
    }
    const trimmed = rawName.trim();
    if (!trimmed) {
      toast.error(translate("runSettings.preset.enterName"));
      return;
    }
    const usedNames = new Set([
      ...BUILTIN_PRESET_NAMES,
      ...customPresets.map((preset) => preset.name),
    ]);
    const saveName = BUILTIN_PRESET_NAMES.has(trimmed)
      ? getBuiltinVariantName(trimmed, usedNames)
      : trimmed;
    const next = customPresets.filter((p) => p.name !== saveName);
    const loadConfig = capturePresetLoadConfig();
    // Live, as set() does: a number box this click blurred is not in this render's `params` yet.
    const live = useChatRuntimeStore.getState().params;
    const saved = seedDraft === null ? live : { ...live, seed: committedSeed };
    const merged = [
      ...next,
      {
        name: saveName,
        params: toPresetParams(saved),
        ...(loadConfig ? { loadConfig } : {}),
      },
    ];
    setCustomPresets(merged);
    // As a pick does: drop the hand edits filed under the loaded model, or Default replays them.
    setParams(saved, { fromPreset: true, pinsSampling: true });
    setActivePreset(saveName);
    setActivePresetSource("custom");
    setPresetNameInput(saveName);
  }

  function deletePreset(name: string) {
    if (!settingsHydrated) {
      return;
    }
    const hasCustomPreset = customPresets.some(
      (preset) => preset.name === name,
    );
    if (!hasCustomPreset) {
      return;
    }
    const fallbackPreset =
      BUILTIN_PRESETS.find((preset) => preset.name === "Default") ?? null;
    const next = customPresets.filter((preset) => preset.name !== name);
    setCustomPresets(next);
    if (activePreset === name) {
      if (fallbackPreset) {
        setParams(
          applyPresetParamsWithinCurrentLimits(fallbackPreset),
          { minPChoiceEdited: true, fromPreset: true },
        );
        if (fallbackPreset.loadConfig) {
          applyPresetLoadConfig(fallbackPreset.loadConfig);
        }
        setActivePreset(fallbackPreset.name);
        setActivePresetSource("builtin-default");
      }
    }
  }

  function buildExportableCurrentPreset(): Preset {
    const loadConfig = capturePresetLoadConfig();
    const live = useChatRuntimeStore.getState().params;
    const saved = seedDraft === null ? live : { ...live, seed: committedSeed };
    const name = presetNameInput.trim() || activePreset || "Preset";
    return {
      name,
      params: toPresetParams(saved),
      ...(loadConfig ? { loadConfig } : {}),
    };
  }

  async function handleCopyCurrentPreset() {
    if (!settingsHydrated) return;
    const current = buildExportableCurrentPreset();
    const copied = await copyToClipboard(serializePresetForClipboard(current));
    if (copied) {
      toast.success(`Copied preset "${current.name}"`);
    } else {
      toast.error("Couldn't copy preset to clipboard");
    }
  }

  async function handleExportCurrentPreset() {
    if (!settingsHydrated) return;
    const current = buildExportableCurrentPreset();
    try {
      await downloadFile(
        serializePresetForClipboard(current),
        presetExportFilename(current.name),
        "application/json",
      );
      toast.success(`Exported preset "${current.name}"`);
    } catch (error) {
      if (isDownloadCancelled(error)) return;
      toast.error("Failed to export preset", {
        description: error instanceof Error ? error.message : undefined,
      });
    }
  }

  async function handleExportAllPresets() {
    if (!settingsHydrated || customPresets.length === 0) return;
    try {
      await downloadFile(
        serializePresetsForExport(customPresets),
        presetExportFilename(),
        "application/json",
      );
      toast.success(
        `Exported ${customPresets.length} custom ${customPresets.length === 1 ? "preset" : "presets"}`,
      );
    } catch (error) {
      if (isDownloadCancelled(error)) return;
      toast.error("Failed to export presets", {
        description: error instanceof Error ? error.message : undefined,
      });
    }
  }

  function importPresetList(imported: Preset[]) {
    if (!settingsHydrated || imported.length === 0) return;
    const { merged, added } = mergeImportedPresets(customPresets, imported);
    if (added.length === 0) return;
    setCustomPresets(merged);
    const first = added[0]!;
    setParams(applyPresetParamsWithinCurrentLimits(first), {
      minPChoiceEdited: true,
      fromPreset: true,
      pinsSampling: true,
    });
    if (first.loadConfig) {
      applyPresetLoadConfig(first.loadConfig);
    }
    setActivePreset(first.name);
    setActivePresetSource("custom");
    setPresetNameInput(first.name);
    toast.success(
      added.length === 1
        ? `Imported preset "${first.name}"`
        : `Imported ${added.length} presets (applied "${first.name}")`,
    );
    if (first.loadConfig && params.checkpoint) {
      toast.info("Reload the model to apply load settings from this preset.");
    }
  }

  function handleImportPresetFile() {
    if (!settingsHydrated) return;
    openFilePicker(".json,application/json", (files) => {
      const file = files[0];
      if (!file) return;
      void file
        .text()
        .then((text) => {
          const parsed = parseImportedPresets(text);
          if (!parsed.ok) {
            toast.error("Couldn't import preset file", {
              description: parsed.error,
            });
            return;
          }
          importPresetList(parsed.presets);
        })
        .catch((error) => {
          toast.error("Couldn't read preset file", {
            description: error instanceof Error ? error.message : undefined,
          });
        });
    });
  }

  const editorContext = useRef({ epoch: 0, checkpoint: "", prompt: "" });

  function openSystemPromptEditor() {
    systemPromptDraft.open();
    const state = useChatRuntimeStore.getState();
    editorContext.current = {
      epoch: state.activeThreadEpoch,
      checkpoint: state.params.checkpoint,
      prompt: currentSystemPrompt,
    };
    setSystemPromptEditorOpen(true);
  }

  const instructionsAsked = useInstructionsRequest((state) => state.asked);
  // biome-ignore lint/correctness/useExhaustiveDependencies: only a request opens it
  useEffect(() => {
    if (!instructionsAsked) return;
    useInstructionsRequest.setState({ asked: false });
    if (isCompact) onOpenChange?.(true);
    openSystemPromptEditor();
  }, [instructionsAsked]);

  async function saveSystemPromptEditor(value: SystemPromptEditorValue, clearDefault = false) {
    const context = editorContext.current;
    function currentParams() {
      const state = useChatRuntimeStore.getState();
      if (state.activeThreadEpoch !== context.epoch || state.params.checkpoint !== context.checkpoint ||
          (state.params.systemPrompt ?? "") !== context.prompt) {
        throw new Error(translate("runSettings.systemPrompt.changed"));
      }
      return state.params;
    }
    if (clearDefault) {
      currentParams();
      await clearInheritedSystemPrompt(context.prompt);
    }
    const nextParams = { ...currentParams(), ...value };
    const nextSource = isSamePresetConfig(activePresetBaseline, nextParams)
      ? getPresetSource(activePreset)
      : "modified";
    setActivePresetSource(nextSource);
    setParams(nextParams);
  }

  useEffect(() => {
    if (activePresetSource !== "modified") {
      setActivePresetBaseline(params);
    }
  }, [activePresetSource, params]);

  useEffect(() => {
    if (!settingsHydrated) {
      return;
    }
    if (presets.some((preset) => preset.name === activePreset)) {
      const expectedSource = getPresetSource(activePreset);
      if (
        activePresetSource !== "modified" &&
        activePresetSource !== expectedSource
      ) {
        setActivePresetSource(expectedSource);
      }
      return;
    }
    setActivePreset("Default");
    setActivePresetSource("builtin-default");
  }, [
    activePreset,
    activePresetSource,
    presets,
    setActivePreset,
    setActivePresetSource,
    settingsHydrated,
  ]);

  useEffect(() => {
    setPresetNameInput(activePreset);
  }, [activePreset]);

  useEffect(() => {
    if (!open) {
      setSystemPromptEditorOpen(false);
    }
  }, [open]);

  useEffect(() => {
    measurePromptRef.current = () => {
      const el = systemPromptBoxRef.current;
      if (!el || el.clientWidth === 0) {
        return;
      }
      // Not `field-sizing: content`: WebKit (Desktop, Safari) lacks it.
      el.style.height = "auto";
      const full = el.scrollHeight;
      const cap = Number.parseFloat(getComputedStyle(el).maxHeight);
      el.style.height = `${Number.isFinite(cap) ? Math.min(full, cap) : full}px`;
    };
    measurePromptRef.current();
  }, [currentSystemPrompt, open]);

  useEffect(() => () => promptObserverRef.current?.disconnect(), []);

  const {
    attach: attachSettingsScroll,
    onScroll: onSettingsScroll,
    className: settingsFadeClass,
  } = useScrollFades();

  const settingsContent = (
    <>
      <div className="hint-on-hover flex h-full min-h-0 flex-col">
      {/* Header outside the scroll area so the scrollbar never shifts the close button. */}
      <div className={cn("flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-start gap-2 pl-[calc(18px*var(--ui-space-scale,1))] pr-[var(--studio-top-bar-end)] pt-[var(--studio-chat-header-padding-top,11px)]", dockSlot
        ? "bg-transparent !pl-[calc(26px*var(--ui-space-scale,1))] !pr-[calc(26px*var(--ui-space-scale,1))] !pt-[calc(14px*var(--ui-space-scale,1))]"
        : "bg-panel-surface")}>
        <span className="flex h-[calc(30px*var(--ui-space-scale,1))] min-w-0 flex-1 items-center text-ui-16 font-semibold tracking-[0em] dark:tracking-[0.015em] text-nav-fg">
          <span className="truncate">{t("runSettings.title")}</span>
        </span>
        {isCompact || dockSlot ? null : (
          <div className="flex items-center gap-1 *:shrink-0">
            {actionsBefore}
            <Tooltip key={open ? "open" : "closed"}>
              <TooltipPrimitive.Trigger asChild={true}>
                <button
                  type="button"
                  onClick={() => onOpenChange?.(false)}
                  aria-pressed={true}
                  className="flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-full bg-nav-surface-hover text-foreground transition-colors hover:text-black dark:hover:text-white focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  aria-label={t("runSettings.close")}
                >
                  <HugeiconsIcon
                    icon={FilterHorizontalCircleIcon}
                    strokeWidth={1.75}
                    className="size-icon"
                  />
                </button>
              </TooltipPrimitive.Trigger>
              <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
                {t("runSettings.close")}
              </TooltipContent>
            </Tooltip>
            {actionsAfter}
          </div>
        )}
      </div>

      <div
        ref={attachSettingsScroll}
        onScroll={onSettingsScroll}
        className={cn(
          "run-settings-scroll panel-scroll-fade relative min-h-0 flex-1 overflow-y-auto",
          settingsFadeClass,
        )}
      >
      <div
        className={cn(
          "px-[calc(18px*var(--ui-space-scale,1))] pt-3",
                dockSlot &&
            "!pl-[calc(26px*var(--ui-space-scale,1))] !pr-[max(0px,calc(26px*var(--ui-space-scale,1)-var(--run-settings-scrollbar,0px)))] pb-4",
        )}
      >
        {characterChat && activeThreadId ? (
          <CollapsibleSection label={t("characters.panel.title")} defaultOpen={true} first={true} reveal={castReveal} onRevealed={consumeCastReveal}>
            <Suspense fallback={null}>
              <CharacterChatPanel key={activeThreadId} threadId={activeThreadId} />
            </Suspense>
          </CollapsibleSection>
        ) : null}
        {(hasModelContent || modelConfig) && (
              <CollapsibleSection label={t("runSettings.sections.model")} stateKey="Model" defaultOpen={true} first={!characterChat}>
            <div className="flex flex-col gap-5">
              {modelConfig}
              {showSpecFallback && (
                <div className="rounded-lg bg-amber-500/[0.08] px-3 py-2 text-ui-12 leading-[1.4] text-nav-fg/80">
                  <p>
                    {specFallbackMessage({
                      reason: specFallbackReason,
                      drafter: speculativeDrafterLabel,
                      isLocalGguf,
                      updateAvailable: Boolean(llamaUpdateStatus?.llama.update_available),
                    })}
                  </p>
                  {mtpUpdatable && llamaUpdateStatus?.llama.update_available && (
                    <Button
                      size="sm"
                      className="corner-squircle mt-2 text-ui-12"
                      onClick={handleMtpUpdate}
                      disabled={llamaUpdating}
                      data-test-id="mtp-update-button"
                    >
                      {llamaUpdating ? t("runSettings.llama.updating") : t("runSettings.llama.update")}
                    </Button>
                  )}
                </div>
              )}
              {mlxSpecFallback && (
                <div className="rounded-lg bg-amber-500/[0.08] px-3 py-2 text-ui-12 leading-[1.4] text-nav-fg/80">
                  <p>{mlxSpecFallback}</p>
                </div>
              )}
              {showContextVramWarning && (
                <p className="text-ui-11 text-amber-500">
                  {t(
                    isUnifiedMemory
                      ? "runSettings.context.aboveFreeMemory"
                      : "runSettings.context.aboveVram",
                    { count: maxContextLength?.toLocaleString() },
                  )}
                </p>
              )}
            </div>
          </CollapsibleSection>
        )}

        <CollapsibleSection
          label={t("runSettings.sections.preset")} stateKey="Preset"
          headerAction={
            <InfoHint>
              {t("runSettings.preset.hint", { names: loadSettingNames })}
              {currentLoadSummary ? (
                <>
                  {" "}
                  {t("runSettings.preset.activeNow", { summary: currentLoadSummary })}
                </>
              ) : null}
              {activePresetLoadSummary &&
              activePresetLoadSummary !== currentLoadSummary ? (
                <>
                  {" "}
                  {t("runSettings.preset.savedInPreset", { summary: activePresetLoadSummary })}
                </>
              ) : null}
            </InfoHint>
          }
          defaultOpen={true}
          first={!hasModelContent && !modelConfig}
        >
          <div className="flex flex-col gap-2">
            <DropdownMenu>
                  <DropdownMenuTrigger asChild={true}>
                <div
                  className="w-full min-w-0 cursor-pointer outline-none focus-visible:outline-none"
                  aria-label={t("runSettings.preset.openList")}
                >
                  <InputGroup className="panel-input-group">
                    <InputGroupInput
                      id="inference-preset-name"
                      value={presetNameInput}
                      onChange={(e) => setPresetNameInput(e.target.value)}
                      onPointerDown={(e) => e.stopPropagation()}
                      onClick={(e) => e.stopPropagation()}
                      onKeyDown={(e) => {
                        if (
                          e.key === "Enter" &&
                          settingsHydrated &&
                          presetSaveState.canSubmit
                        ) {
                          e.preventDefault();
                          savePresetWithName(presetNameInput);
                        }
                        e.stopPropagation();
                      }}
                      placeholder={t("runSettings.preset.namePlaceholder")}
                      maxLength={80}
                      autoComplete="off"
                      className={cn(
                        "!h-9 min-h-0 min-w-0 self-stretch !pl-3.5 !pr-2 py-0 text-ui-13 font-medium leading-9 text-nav-fg md:text-ui-13",
                        presetSaveState.isSaveReady &&
                          "placeholder:text-foreground/50",
                      )}
                      aria-label={t("runSettings.preset.nameLabel")}
                    />
                    <InputGroupAddon
                      align="inline-end"
                      className="min-h-0 shrink-0 gap-0 self-stretch border-0 py-0 pl-0 !pr-1 has-[>button]:mr-0 !cursor-pointer"
                    >
                      <span
                        className="!h-7 min-h-7 !w-7 min-w-7 shrink-0 self-center inline-flex items-center justify-center rounded-full border-0 px-0 text-[#a0a097] dark:text-nav-fg pointer-events-none"
                        aria-hidden="true"
                      >
                        <HugeiconsIcon
                          icon={ChevronDownStandardIcon}
                          className="size-3.5"
                          strokeWidth={2}
                        />
                      </span>
                    </InputGroupAddon>
                  </InputGroup>
                </div>
              </DropdownMenuTrigger>
              <DropdownMenuContent
                align="start"
                sideOffset={0}
                className="menu-soft-surface ring-0 border-0 rounded-lg p-1"
              >
                {presets.map((p, index) => (
                  <Fragment key={p.name}>
                    <DropdownMenuItem
                      disabled={!settingsHydrated}
                      onSelect={(event) => {
                        if (!settingsHydrated) {
                          event.preventDefault();
                          return;
                        }
                        applyPreset(p.name);
                      }}
                      className="flex min-h-9 items-center px-3 py-0 text-ui-13 font-medium leading-[1.4] tracking-nav"
                    >
                      {p.name}
                    </DropdownMenuItem>
                    {index === BUILTIN_PRESETS.length - 1 &&
                      presets.length > BUILTIN_PRESETS.length && (
                        <DropdownMenuSeparator className="mx-3 my-1.5 h-px bg-[rgb(0_0_0_/_calc(0.08*var(--contrast-wash-gain,1)))] dark:bg-[rgb(255_255_255_/_calc(0.08*var(--contrast-wash-gain,1)))]" />
                      )}
                  </Fragment>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
            <div className="flex flex-wrap items-center gap-2">
              <Button
                type="button"
                onClick={() => savePresetWithName(presetNameInput)}
                disabled={!(settingsHydrated && presetSaveState.canSubmit)}
                variant={presetSaveState.isSaveReady ? "default" : "outline"}
                size="sm"
                title={t(presetSaveState.titleKey, { name: presetSaveState.titleName ?? "" })}
                aria-label={t(presetSaveState.titleKey, { name: presetSaveState.titleName ?? "" })}
              >
                {presetSaveState.buttonLabel === "Saved" ? t("runSettings.preset.saved") : t("common.save")}
              </Button>
              <Button
                type="button"
                onClick={() => deletePreset(activePreset)}
                disabled={!(settingsHydrated && activeCustomPreset)}
                variant="ghost"
                size="sm"
                className="text-muted-foreground hover:text-destructive"
                title={
                  activeCustomPreset
                    ? activeBuiltinPreset
                      ? t("runSettings.preset.resetBuiltin")
                      : t("runSettings.preset.deleteSelected")
                    : t("runSettings.preset.nothingToDelete")
                }
              >
                {t("common.delete")}
              </Button>
              <DropdownMenu>
                <DropdownMenuTrigger asChild={true}>
                  <Button
                    type="button"
                    disabled={!settingsHydrated}
                    variant="ghost"
                    size="icon-sm"
                    className="ml-auto text-muted-foreground"
                    title="Copy, import, or export presets"
                    aria-label="Preset copy, import, and export"
                  >
                    <HugeiconsIcon
                      icon={MoreHorizontalIcon}
                      className="size-4"
                      strokeWidth={1.75}
                    />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent
                  align="end"
                  className="menu-soft-surface ring-0 border-0 rounded-lg p-1"
                >
                  <DropdownMenuItem
                    disabled={!settingsHydrated}
                    onSelect={() => void handleCopyCurrentPreset()}
                    className="gap-2 text-ui-13 font-medium"
                  >
                    <HugeiconsIcon icon={Copy01Icon} className="size-4" strokeWidth={1.75} />
                    Copy preset JSON
                  </DropdownMenuItem>
                  <DropdownMenuItem
                    disabled={!settingsHydrated}
                    onSelect={() => void handleExportCurrentPreset()}
                    className="gap-2 text-ui-13 font-medium"
                  >
                    <HugeiconsIcon icon={Download01Icon} className="size-4" strokeWidth={1.75} />
                    Export current preset
                  </DropdownMenuItem>
                  <DropdownMenuItem
                    disabled={!settingsHydrated || customPresets.length === 0}
                    onSelect={() => void handleExportAllPresets()}
                    className="gap-2 text-ui-13 font-medium"
                  >
                    <HugeiconsIcon icon={Download01Icon} className="size-4" strokeWidth={1.75} />
                    Export all custom presets
                  </DropdownMenuItem>
                  <DropdownMenuSeparator className="mx-2 my-1 h-px bg-[rgb(0_0_0_/_calc(0.08*var(--contrast-wash-gain,1)))] dark:bg-[rgb(255_255_255_/_calc(0.08*var(--contrast-wash-gain,1)))]" />
                  <DropdownMenuItem
                    disabled={!settingsHydrated}
                    onSelect={() => handleImportPresetFile()}
                    className="gap-2 text-ui-13 font-medium"
                  >
                    <HugeiconsIcon icon={Upload01Icon} className="size-4" strokeWidth={1.75} />
                    Import from file…
                  </DropdownMenuItem>
                  <DropdownMenuItem
                    disabled={!settingsHydrated}
                    onSelect={() => setImportPresetOpen(true)}
                    className="gap-2 text-ui-13 font-medium"
                  >
                    <HugeiconsIcon icon={ClipboardPasteIcon} className="size-4" strokeWidth={1.75} />
                    Paste preset JSON…
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            </div>
          </div>
        </CollapsibleSection>

        {showPromptCachingControl && activeExternalProvider ? (
          <CollapsibleSection label={t("runSettings.sections.provider")} stateKey="Provider" defaultOpen={true}>
            <div className="flex min-h-8 items-center justify-between gap-3">
              <div className="flex min-w-0 items-center gap-1.5">
                <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
                  {t("runSettings.provider.promptCaching")}
                </span>
                <InfoHint>
                    {t("runSettings.provider.promptCachingHint")}
                </InfoHint>
              </div>
              <Switch
                className="shrink-0"
                checked={promptCachingEnabled}
                onCheckedChange={(checked) => {
                  onExternalProviderChange?.({
                    ...activeExternalProvider,
                    enablePromptCaching: checked,
                  });
                }}
                aria-label={t("runSettings.provider.enablePromptCaching")}
              />
            </div>
            {showPromptCacheTtlControl && promptCachingEnabled ? (
              <div className="flex min-h-8 items-center justify-between gap-3 pt-5">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
                    {t("runSettings.provider.cacheTtl")}
                  </span>
                  <InfoHint>
                    {t("runSettings.provider.cacheTtlHint")}
                  </InfoHint>
                </div>
                <Select
                  value={activeExternalProvider.promptCacheTtl ?? "5m"}
                  onValueChange={(value) => {
                    if (value !== "5m" && value !== "1h") return;
                    onExternalProviderChange?.({
                      ...activeExternalProvider,
                      promptCacheTtl: value,
                    });
                  }}
                >
                  <SelectTrigger
                    size="sm"
                    icon={ChevronDownStandardIcon}
                    iconClassName="size-3.5"
                    className="panel-select-trigger shrink-0"
                    aria-label={t("runSettings.provider.cacheTtlLabel")}
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="5m">{t("runSettings.provider.fiveMinutes")}</SelectItem>
                    <SelectItem value="1h">{t("runSettings.provider.oneHour")}</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            ) : null}
            {showFastModeControl ? (
              <div className="flex min-h-8 items-center justify-between gap-3 pt-5">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
                    {t("runSettings.provider.fastMode")}
                  </span>
                  <InfoHint>
                    {t("runSettings.provider.fastModeHint")}
                  </InfoHint>
                </div>
                <Switch
                  className="shrink-0"
                  checked={Boolean(params.fastMode)}
                  onCheckedChange={set("fastMode")}
                  aria-label={t("runSettings.provider.fastMode")}
                />
              </div>
            ) : null}
          </CollapsibleSection>
        ) : null}

        {showOpenAICodeExecSection && activeExternalProvider ? (
          <CollapsibleSection label={t("runSettings.sections.codeExecution")} stateKey="Code Execution" defaultOpen={false}>
            <OpenAICodeExecSection
              provider={activeExternalProvider}
              apiKey={openAiApiKeyForSection}
              activeThreadId={activeThreadId}
              onProviderChange={(p) => onExternalProviderChange?.(p)}
            />
          </CollapsibleSection>
        ) : null}

        <CollapsibleSection
          label={t("runSettings.sections.systemPrompt")} stateKey="System Prompt"
          defaultOpen={true}
          onLabelClick={openSystemPromptEditor}
          headerAction={
            <Tooltip>
                  <TooltipPrimitive.Trigger asChild={true}>
                <button
                  type="button"
                  onClick={openSystemPromptEditor}
                  // 28px target laid out at the chevron's 14px.
                  className="nav-icon-btn -my-1.75 text-nav-icon-idle hover:bg-panel-surface-hover hover:text-black dark:hover:text-white"
                  aria-label={t("runSettings.systemPrompt.edit")}
                >
                  <HugeiconsIcon
                    icon={Edit03Icon}
                    strokeWidth={1.75}
                    className="size-3"
                  />
                </button>
              </TooltipPrimitive.Trigger>
              <TooltipContent
                side="top"
                sideOffset={6}
                className="tooltip-compact"
              >
                {t("runSettings.systemPrompt.editTooltip")}
              </TooltipContent>
            </Tooltip>
          }
        >
          {threadScene ? (
            <p className="text-ui-12 leading-snug text-nav-fg-muted" data-testid="character-chat-system-prompt-note">
              {t(
                threadScene.soloAssistant
                  ? "runSettings.systemPrompt.assistantChat"
                  : "runSettings.systemPrompt.characterChat",
              )}
            </p>
          ) : (
          <div
            className="panel-text-surface w-full overflow-hidden !rounded-lg"
          >
            <textarea
              ref={attachPromptBox}
              value={currentSystemPrompt}
              onChange={(e) => {
                set("systemPrompt")(e.target.value);
                systemPromptDraft.typedBeside();
              }}
              rows={2}
              placeholder={t("runSettings.systemPrompt.placeholder")}
              aria-label={t("runSettings.systemPrompt.label")}
              className={"system-prompt-box block min-h-[calc(3.25em+1.25rem)] max-h-[calc(9.75em+1.25rem)] w-full resize-none overflow-y-auto bg-transparent px-3.5 py-2.5 text-left text-ui-13 font-medium leading-relaxed text-nav-fg outline-none placeholder:text-muted-foreground"}
            />
          </div>
          )}
        </CollapsibleSection>

        <CollapsibleSection label={t("runSettings.sections.sampling")} stateKey="Sampling" defaultOpen={true}>
          <div className="flex flex-col gap-5">
            {showTemperature ? (
              <ParamSlider
                label={t("runSettings.sampling.temperature")}
                value={params.temperature}
                min={0}
                max={2}
                step={0.01}
                onChange={set("temperature")}
                info={t("runSettings.sampling.temperatureInfo")}
              />
            ) : null}
            {showTopP ? (
              <ParamSlider
                label={t("runSettings.sampling.topP")}
                value={params.topP}
                min={0}
                max={1}
                step={0.01}
                onChange={set("topP")}
                format={(v) => (v === 1 ? t("runSettings.off") : undefined)}
                info={t("runSettings.sampling.topPInfo")}
              />
            ) : null}
            {showTopK ? (
              <ParamSlider
                label={t("runSettings.sampling.topK")}
                value={params.topK}
                min={0}
                max={100}
                step={1}
                onChange={set("topK")}
                format={(v) => (v === 0 ? t("runSettings.off") : undefined)}
                info={t("runSettings.sampling.topKInfo")}
              />
            ) : null}
            {showMinP ? (
              <div className="space-y-5">
                {isVllm ? (
                  <div className="space-y-1">
                    <Select
                      value={effectiveMinPMode(params)}
                      onValueChange={(value) => {
                        if (isMinPMode(value)) set("minPMode")(value);
                      }}
                    >
                      <SelectTrigger aria-label={t("runSettings.sampling.minPMode")} className="w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="server-default">
                          {t("runSettings.sampling.serverDefault")}
                        </SelectItem>
                        <SelectItem value="custom">{t("runSettings.sampling.custom")}</SelectItem>
                      </SelectContent>
                    </Select>
                    {effectiveMinPMode(params) === "server-default" ? (
                      <p className="text-ui-11 text-muted-foreground">
                        {t("runSettings.sampling.serverDefaultHint")}
                      </p>
                    ) : null}
                  </div>
                ) : null}
                <ParamSlider
                  label={t("runSettings.sampling.minP")}
                  value={params.minP}
                  disabled={
                    isVllm && effectiveMinPMode(params) === "server-default"
                  }
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={set("minP")}
                  info={t("runSettings.sampling.minPInfo")}
                />
              </div>
            ) : null}
            {showRepetitionPenalty ? (
              <ParamSlider
                label={t("runSettings.sampling.repetitionPenalty")}
                value={params.repetitionPenalty}
                min={1}
                max={2}
                step={0.01}
                onChange={set("repetitionPenalty")}
                format={(v) => (v === 1 ? t("runSettings.off") : undefined)}
                info={t("runSettings.sampling.repetitionPenaltyInfo")}
              />
            ) : null}
            {showPresencePenalty ? (
              <ParamSlider
                label={t("runSettings.sampling.presencePenalty")}
                value={params.presencePenalty}
                min={0}
                max={2}
                step={0.01}
                onChange={set("presencePenalty")}
                format={(v) => (v === 0 ? t("runSettings.off") : undefined)}
                info={t("runSettings.sampling.presencePenaltyInfo")}
              />
            ) : null}
            {externalProviderType !== "github_copilot" &&
            externalProviderType !== "claude_agent" ? (
              <ParamSlider
                label={t("runSettings.sampling.maxTokens")}
                value={params.maxTokens}
                min={
                  isExternalModel
                    ? getExternalMinOutputTokens(externalProviderType)
                    : MAX_TOKENS_MIN
                }
                max={maxTokensMax}
                step={64}
                onChange={set("maxTokens")}
                format={(v) =>
                  (!isExternalModel || maxTokensUnboundedAtMax) &&
                  v >= maxTokensMax
                    ? t("runSettings.max")
                    : undefined
                }
                info={t("runSettings.sampling.maxTokensInfo")}
              />
            ) : (
              <p className="text-xs text-muted-foreground">{t("runSettings.sampling.copilotLength")}</p>
            )}
            {showSeed ? (
              <div className="flex min-h-8 items-center justify-between gap-3">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
                    {t("runSettings.sampling.seed")}
                  </span>
                  <InfoHint>
                    {t("runSettings.sampling.seedInfo")}
                  </InfoHint>
                </div>
                <input
                  id="inference-seed"
                  // A TEXT input: type="number" reports an unreadable entry as "", clearing the pin.
                  type="text"
                  inputMode="numeric"
                  autoComplete="off"
                  spellCheck={false}
                  value={
                    seedDraft ?? (params.seed == null ? "" : String(params.seed))
                  }
                  onChange={(e) =>
                    setSeedDraft(e.target.value.replace(/\D/g, ""))
                  }
                  onBlur={() => {
                    if (seedDraft === null) return;
                    setSeedDraft(null);
                    setSeed(committedSeed);
                  }}
                  onKeyDown={(e) => {
                    // Blur is the only commit, so Enter has to reach it.
                    if (e.key === "Enter") e.currentTarget.blur();
                  }}
                  placeholder={t("runSettings.sampling.seedPlaceholder")}
                  aria-label={t("runSettings.sampling.seed")}
                  className="panel-field h-8 w-[calc(84px*var(--ui-space-scale,1))] shrink-0"
                />
              </div>
            ) : null}
            {!isExternalModel && currentCheckpoint ? (
              <Suspense fallback={null}>
                <SamplingFooter
                  store={useChatRuntimeStore}
                  notify={toast}
                  Checkbox={Checkbox}
                  defaults={DEFAULT_INFERENCE_PARAMS}
                  qwenThinking={resolveQwenThinkingParams}
                />
              </Suspense>
            ) : null}
          </div>
        </CollapsibleSection>

            {showStudioToolLoopControls ? (
          <CollapsibleSection label={t("runSettings.sections.tools")} stateKey="Tools">
            <div className="flex flex-col gap-5">
              {isExternalModel ? null : (
                <>
                  <AutoHealToolCallsToggle />
                  <NudgeToolCallsToggle />
                </>
              )}
              <DeduplicateToolCallsToggle />
              {isExternalModel ? null : (
                <>
                  <ConfirmToolCallsToggle />
                  <BypassPermissionsToggle />
                </>
              )}
              <MaxToolCallsSlider />
              <ToolCallTimeoutSlider />
            </div>
          </CollapsibleSection>
            ) : null}

            {isExternalModel ? null : (
          <CollapsibleSection label={t("runSettings.sections.retrieval")} stateKey="Retrieval">
            <RetrievalSettingsSection />
          </CollapsibleSection>
            )}

        {modelInfo && (
          <CollapsibleSection label={t("runSettings.sections.information")} stateKey="Information">{modelInfo}</CollapsibleSection>
        )}

      </div>
      </div>
      </div>
      <SystemPromptEditorDialog
        open={systemPromptEditorOpen}
        onOpenChange={setSystemPromptEditorOpen}
        systemPrompt={currentSystemPrompt}
        systemVariables={currentSystemVariables}
        onSave={saveSystemPromptEditor}
        clearLabel={t("runSettings.systemPrompt.clear")}
        canClearDefault={systemPromptInherited}
        saveDisabled={!settingsHydrated || threadScopedSettingsPending}
        draft={systemPromptDraft.draft}
        onDraftChange={systemPromptDraft.keep}
        title={t("runSettings.systemPrompt.editorTitle")}
        description={t("runSettings.systemPrompt.editorDescription")}
        helperText={t("runSettings.systemPrompt.editorHelper")}
      />
      <ImportPresetDialog
        open={open && importPresetOpen}
        onOpenChange={setImportPresetOpen}
        onImport={importPresetList}
      />
    </>
  );

  if (isCompact) {
    return (
      <Sheet open={open} onOpenChange={onOpenChange}>
        <SheetContent side="right" data-chat-settings-sheet="" className="w-[min(calc(18rem*var(--ui-space-scale,1)),100vw)] max-sm:data-[side=right]:w-[min(calc(24rem*var(--ui-space-scale,1)),90vw)] p-0 font-heading *:data-[slot=sheet-close]:top-2.5">
          <SheetHeader className="sr-only">
            <SheetTitle>{t("runSettings.title")}</SheetTitle>
            <SheetDescription>{t("runSettings.description")}</SheetDescription>
          </SheetHeader>
          {/* The docked panel's slot, so the sheet gets its glass. */}
          <div data-tour="chat-settings" data-slot="chat-settings-panel" className="relative flex h-full flex-col">
            {settingsContent}
          </div>
        </SheetContent>
      </Sheet>
    );
  }

  const aside = (
    <aside
      ref={asideRef}
      data-tour="chat-settings"
      data-slot="chat-settings-panel"
      data-chat-settings-layout={dockSlot ? "popover" : "docked"}
      inert={!open}
      className={cn(
        "relative z-50 shrink-0 font-heading",
        open ? "w-(--chat-settings-width)" : "w-0 overflow-hidden",
        dockSlot
          ? open && "unsloth-plus-menu pointer-events-auto max-w-full bg-popover text-popover-foreground !p-0"
          : "bg-panel-surface text-panel-surface-fg",
      )}
      style={
        {
          "--chat-settings-width": `${settingsWidth * settingsScale}px`,
          ...(dockSlot
            ? { "--chat-settings-width": `${popoverWidth * settingsScale}px` }
            : {}),
          height: dockSlot ? "100%" : `calc(100% - ${CHAT_SETTINGS_TOP})`,
          marginTop: dockSlot ? 0 : CHAT_SETTINGS_TOP,
        } as CSSProperties
      }
    >
      {open && dockSlot ? (
        <PanelResizeHandle
          edge="left"
          open={open}
          width={popoverWidth}
          stored={popoverWidth}
          min={CHAT_SETTINGS_POPOVER_MIN}
          max={CHAT_SETTINGS_POPOVER_MAX}
          scale={settingsScale}
          clamp={clampPopoverWidth}
          setWidth={(width) => {
            setPopoverWidth(width);
            rememberPopoverWidth(width);
          }}
          resetWidth={() => {
            setPopoverWidth(CHAT_SETTINGS_POPOVER_WIDTH);
            rememberPopoverWidth(CHAT_SETTINGS_POPOVER_WIDTH);
          }}
          onToggle={() => onOpenChange?.(false)}
          target={() => asideRef.current}
          cssVar="--chat-settings-width"
          measure={() => (asideRef.current?.getBoundingClientRect().width ?? 0) / settingsScale}
          label={t("shell.aria.resizeRunSettings")}
          toggleLabel={t("shell.aria.openRunSettings")}
          collapseHint={t("shell.resize.collapse")}
          expandHint={t("shell.resize.expand")}
          dragHint={t("shell.resize.drag")}
          dataSlot="run-settings-popover-resize"
          className="top-[calc(18px*var(--ui-space-scale,1))] bottom-[calc(18px*var(--ui-space-scale,1))]"
        />
      ) : null}
      {open && !dockSlot ? (
      <PanelResizeHandle
        edge="left"
        open={open}
        width={settingsWidth}
        stored={settingsStored}
        min={CHAT_SETTINGS_WIDTH_MIN}
        max={settingsMax}
        scale={settingsScale}
        clamp={clampChatSettingsWidth}
        setWidth={setSettingsWidth}
        resetWidth={resetSettingsWidth}
        onToggle={() => onOpenChange?.(!open)}
        target={() => asideRef.current}
        cssVar="--chat-settings-width"
        measure={() => (asideRef.current?.getBoundingClientRect().width ?? 0) / settingsScale}
        label={t("shell.aria.resizeRunSettings")}
        toggleLabel={t("shell.aria.openRunSettings")}
        collapseHint={t("shell.resize.collapse")}
        expandHint={t("shell.resize.expand")}
        dragHint={t("shell.resize.drag")}
        dataSlot="chat-settings-resize-handle"
      />
      ) : null}
      <div
        data-chat-settings-content=""
        className={cn(
          "h-full w-full overflow-hidden",
          open && !dockSlot && "border-l border-panel-edge",
          // The aside can't clip, or the resize handle on its edge would be cut off.
          dockSlot && "rounded-[inherit]",
        )}
      >
        {settingsContent}
      </div>
    </aside>
  );
  return dockSlot ? createPortal(aside, dockSlot) : aside;
}

function MaxToolCallsSlider() {
  const t = useT();
  const maxToolCalls = useChatRuntimeStore((s) => s.maxToolCallsPerMessage);
  const setMaxToolCalls = useChatRuntimeStore(
    (s) => s.setMaxToolCallsPerMessage,
  );

  // Slider range 0-51; 51 maps to UNLIMITED_TOOL_CALLS ("Max")
  const sliderValue =
    maxToolCalls >= UNLIMITED_TOOL_CALLS ? 51 : Math.min(maxToolCalls, 50);

  return (
    <ParamSlider
      label={t("runSettings.tools.maxCalls")}
      value={sliderValue}
      min={0}
      max={51}
      step={1}
      onChange={(v) => setMaxToolCalls(v >= 51 ? UNLIMITED_TOOL_CALLS : v)}
      format={(v) => (v >= 51 ? t("runSettings.max") : v === 0 ? t("runSettings.off") : undefined)}
      info={t("runSettings.tools.maxCallsInfo")}
    />
  );
}

function ToolCallTimeoutSlider() {
  const t = useT();
  const timeout = useChatRuntimeStore((s) => s.toolCallTimeout);
  const setTimeout_ = useChatRuntimeStore((s) => s.setToolCallTimeout);

  // Slider 1-31; 31 maps to 9999 ("Max")
  const sliderValue = timeout >= 9999 ? 31 : Math.min(Math.max(timeout, 1), 30);

  return (
    <ParamSlider
      label={t("runSettings.tools.maxDuration")}
      value={sliderValue}
      min={1}
      max={31}
      step={1}
      onChange={(v) => setTimeout_(v >= 31 ? 9999 : v)}
      format={(v) =>
        v >= 31 ? t("runSettings.max") : v === 1 ? t("runSettings.tools.oneMinute") : t("runSettings.tools.minutes", { count: v })
      }
      valueSize={10}
      info={t("runSettings.tools.maxDurationInfo")}
    />
  );
}

function AutoHealToolCallsToggle() {
  const t = useT();
  const autoHealToolCalls = useChatRuntimeStore((s) => s.autoHealToolCalls);
  const setAutoHealToolCalls = useChatRuntimeStore(
    (s) => s.setAutoHealToolCalls,
  );

  return (
    <div className="flex min-h-8 items-center justify-between gap-3">
      <div className="flex min-w-0 items-center gap-1.5">
        <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
          {t("runSettings.tools.autoHeal")}
        </span>
        <InfoHint>
          {t("runSettings.tools.autoHealInfo")}
        </InfoHint>
      </div>
      <Switch
        className="shrink-0"
        checked={autoHealToolCalls}
        onCheckedChange={setAutoHealToolCalls}
      />
    </div>
  );
}

function NudgeToolCallsToggle() {
  const t = useT();
  const nudgeToolCalls = useChatRuntimeStore((s) => s.nudgeToolCalls);
  const setNudgeToolCalls = useChatRuntimeStore((s) => s.setNudgeToolCalls);

  return (
    <div className="flex min-h-8 items-center justify-between gap-3">
      <div className="flex min-w-0 items-center gap-1.5">
        <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
          {t("runSettings.tools.nudge")}
        </span>
        <InfoHint>
          {t("runSettings.tools.nudgeInfo")}
        </InfoHint>
      </div>
      <Switch
        className="shrink-0"
        checked={nudgeToolCalls}
        onCheckedChange={setNudgeToolCalls}
      />
    </div>
  );
}

function DeduplicateToolCallsToggle() {
  const t = useT();
  const deduplicateToolCalls = useChatRuntimeStore(
    (s) => s.deduplicateToolCalls,
  );
  const setDeduplicateToolCalls = useChatRuntimeStore(
    (s) => s.setDeduplicateToolCalls,
  );

  return (
    <div className="flex min-h-8 items-center justify-between gap-3">
      <div className="flex min-w-0 items-center gap-1.5">
        <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
          {t("runSettings.tools.deduplicate")}
        </span>
        <InfoHint>
          {t("runSettings.tools.deduplicateInfo")}
        </InfoHint>
      </div>
      <Switch
        className="shrink-0"
        checked={deduplicateToolCalls}
        onCheckedChange={setDeduplicateToolCalls}
      />
    </div>
  );
}

function ConfirmToolCallsToggle() {
  const t = useT();
  const setConfirmToolCalls = useChatRuntimeStore((s) => s.setConfirmToolCalls);
  const setPermissionMode = useChatRuntimeStore((s) => s.setPermissionMode);
  const permissionMode = useChatRuntimeStore((s) => s.permissionMode);

  return (
    <div
      className={cn(
        "flex min-h-8 justify-between gap-3",
        permissionMode === "full" ? "items-start" : "items-center",
      )}
    >
      <div className="flex min-w-0 flex-col gap-0.5">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
            {t("runSettings.tools.confirm")}
          </span>
          <InfoHint>
            {t("runSettings.tools.confirmInfo")}
          </InfoHint>
        </div>
        {permissionMode === "full" ? (
          <span className="text-ui-11 text-muted-foreground">
            {t("runSettings.tools.overriddenByFullAccess")}
          </span>
        ) : null}
      </div>
      <Switch
        // Cap top of the 13px title at leading 1.25 (Inter: 0.26em).
        className={cn(
          "shrink-0",
          permissionMode === "full" && "mt-[calc(var(--text-ui-13)*0.26)]",
        )}
        checked={permissionMode === "ask"}
        onCheckedChange={(checked) => {
          if (checked) {
            setConfirmToolCalls(true);
          } else {
            // Same as picking "Run automatically".
            setPermissionMode("off");
          }
        }}
        disabled={permissionMode === "full"}
      />
    </div>
  );
}

function BypassPermissionsToggle() {
  const t = useT();
  const permissionMode = useChatRuntimeStore((s) => s.permissionMode);

  return (
    <div className="flex flex-col gap-2">
      <div className="flex min-w-0 items-center gap-1.5">
        <span className="whitespace-nowrap text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
          {t("runSettings.tools.permissions")}
        </span>
        <InfoHint>
          {t("runSettings.tools.permissionsInfo")}
        </InfoHint>
      </div>
      <PermissionModeDropdown triggerClassName="h-9 w-full justify-between rounded-full border-0 bg-[var(--panel-input-surface)] px-3.5 text-ui-13 font-medium text-nav-fg shadow-none hover:bg-[var(--panel-input-surface)]" />
      {permissionMode === "full" ? (
        <span className="text-ui-11 text-muted-foreground">
          {t("runSettings.tools.fullAccessNote")}
        </span>
      ) : null}
    </div>
  );
}
