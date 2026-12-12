// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- The characters barrel reaches back into @/features/chat (an import cycle).
import { useIsCharacterChat } from "@/features/characters/chat/use-thread-scene";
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
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { openFilePicker } from "@/lib/open-file-picker";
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
  PanelRightIcon,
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
  type SystemPromptEditorDraft,
  type SystemPromptEditorValue,
} from "./components/system-prompt-editor-dialog";
import { PermissionModeDropdown } from "./permission-mode-select";
import { ensureServedWindow } from "./served-window-refresh";
import { servedWindowsVersion, subscribeServedWindows } from "./served-windows";
import { resyncInferenceStatusAfterServerModelChange } from "./hooks/use-chat-model-runtime";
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
  inheritedSystemPrompt,
  isLocalModelPath,
  UNLIMITED_TOOL_CALLS,
  useChatRuntimeStore,
} from "./stores/chat-runtime-store";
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

export { defaultInferenceParams, type Preset } from "./presets/preset-policy";
export type { InferenceParams } from "./types/runtime";

function canUseStorage(): boolean {
  return typeof window !== "undefined";
}

export function ParamSlider({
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
        <div className="flex min-w-[calc(104px*var(--ui-space-scale,1))] shrink-0 items-center gap-1.5">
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
          className="min-w-0 flex-1"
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
}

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
  const [open, setOpen] = useState(() => {
    const saved = loadCollapsibleState();
    return Object.hasOwn(saved, label) ? saved[label] : defaultOpen;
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
    saveCollapsibleOpen(label, next);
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
            aria-label={open ? `Collapse ${label}` : `Expand ${label}`}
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
              aria-label={open ? `Collapse ${label}` : `Expand ${label}`}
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
  onOpenChange?: (open: boolean) => void;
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
      return "MTP is disabled by default for this model architecture because it currently runs slower than standard decoding. Choose MTP in the model picker to force it.";
    case "mtp_partial_offload":
      // Not the default copy: this build supports MTP, and a Manual layer count is the user's choice.
      return "With MTP on, part of this model would have to run on the CPU, where MTP's extra state costs more than the drafting wins back, so Auto turned it off for this load. Give the GPU room for every layer to get it back, or choose MTP in Settings to force it.";
    case "drafter_no_vram":
      // Only the drafter is off: the backend substitutes zero-VRAM ngram-mod where available.
      return `This model fits in VRAM but its ${drafter} drafter does not, so Auto kept your context window and turned ${drafter} off for this load. Choose ${drafter} in Settings to force it, at a smaller context.`;
    case "drafter_moe_spill":
      return `Part of this model's experts already run from system RAM, and the ${drafter} drafter's VRAM would move more of them there, which makes decoding slower than without it. Auto turned ${drafter} off for this load. Choose ${drafter} in Settings to force it.`;
    case "runtime_error":
      return `${drafter} could not start for this model, so it is running without speculative decoding. Lowering the context length or Parallel Slots can give it room.`;
    case "drafter_unloadable":
      // The file is present but unloadable as a draft, so neither placement nor network is the remedy.
      return "This model's MTP drafter file cannot be loaded as a draft model, so it is running without MTP. The sidecar beside the model is a head-only file that llama.cpp cannot open on its own. Replace it with a self-contained mtp-*.gguf, then reload the model.";
    case "drafter_not_found":
      if (drafter === "DSpark") {
        return isLocalGguf
          ? "No matching DSpark sidecar was found. Place its dspark-*.gguf beside the model or in its dspark folder, then reload the model."
          : "The DSpark sidecar could not be downloaded, so this model is running without speculative decoding. Check network or Hugging Face access, then reload it.";
      }
      if (drafter === "DFlash") {
        return isLocalGguf
          ? "No matching DFlash sidecar was found. Place its dflash-*.gguf beside the model, then reload the model."
          : "The DFlash sidecar could not be downloaded, so this model is running without speculative decoding. Check network or Hugging Face access, then reload it.";
      }
      return isLocalGguf
        ? "This local model supports MTP, but no matching drafter file was found. Place its mtp-*.gguf beside the model or in its MTP folder, then reload the model."
        : "This model supports MTP, but its drafter file could not be downloaded, so MTP is off and it falls back to n-gram speculative decoding where the llama.cpp build supports it. Check your network connection or Hugging Face access, then reload the model to retry the drafter.";
    default:
      return `${drafter} is not available in the installed llama.cpp build, so this model is running without it.${
        updateAvailable ? " Update llama.cpp to enable it." : ""
      }`;
  }
}

export function ChatSettingsPanel({
  open,
  onOpenChange,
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
  const characterChat = useIsCharacterChat(activeThreadId);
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
  const uiSpaceScale = useUiSpaceScale();
  const activeGgufVariant = useChatRuntimeStore((s) => s.activeGgufVariant);
  const loadedIsGguf = useChatRuntimeStore((s) => s.loadedIsGguf);
  const activeNativePathToken = useChatRuntimeStore(
    (s) => s.activeNativePathToken,
  );
  useEffect(() => {
    if (!open || isCompact) return;
    return watchChatSettingsInset(
      cornerInsets,
      asideRef.current,
      settingsWidth * settingsScale,
      uiSpaceScale,
    );
  }, [open, isCompact, settingsWidth, settingsScale, uiSpaceScale]);
  useEffect(() => {
    const panel = asideRef.current;
    if (!open || isCompact || !panel) return;
    // On the strip, not <html>: an inherited root var restyles the thread every drag frame.
    let frame: HTMLElement | null = null;
    const apply = () => {
      const next = document.querySelector<HTMLElement>(
        '[data-slot="sidebar-container"][data-windows-glass-frame]',
      );
      if (frame && frame !== next) {
        frame.style.removeProperty(CHAT_SETTINGS_DOCKED_WIDTH_VAR);
      }
      frame = next;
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
    };
  }, [open, isCompact]);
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
          ? " Your model was reloaded."
          : ` Reload your model to enable ${speculativeDrafterLabel}.`
        : "";
      toast.success(
        `llama.cpp updated to ${result.tag ?? "the latest build"}.${reloadHint}`,
      );
    } else {
      toast.error(`Update failed: ${result.error ?? "unknown error"}`);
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
  const [systemPromptEditorDraft, setSystemPromptEditorDraft] =
    useState<SystemPromptEditorDraft | null>(null);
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
  const [systemPromptOverflows, setSystemPromptOverflows] = useState(false);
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
    activeExternalProvider != null &&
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
        toast.info("Reload the model to apply load settings from this preset.");
      }
    }
  }

  function savePresetWithName(rawName: string) {
    if (!settingsHydrated) {
      return;
    }
    const trimmed = rawName.trim();
    if (!trimmed) {
      toast.error("Enter a preset name");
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
    setSystemPromptEditorDraft(null);
    const state = useChatRuntimeStore.getState();
    editorContext.current = {
      epoch: state.activeThreadEpoch,
      checkpoint: state.params.checkpoint,
      prompt: currentSystemPrompt,
    };
    setSystemPromptEditorOpen(true);
  }

  async function saveSystemPromptEditor(value: SystemPromptEditorValue, clearDefault = false) {
    const context = editorContext.current;
    function currentParams() {
      const state = useChatRuntimeStore.getState();
      if (state.activeThreadEpoch !== context.epoch || state.params.checkpoint !== context.checkpoint ||
          (state.params.systemPrompt ?? "") !== context.prompt) {
        throw new Error("The chat or prompt changed. Reopen the editor before saving.");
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
      setSystemPromptOverflows(
        currentSystemPrompt.length > 0 &&
          el != null &&
          el.clientHeight > 0 &&
          el.scrollHeight > el.clientHeight + 1,
      );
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
      <div className="flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-start gap-2 bg-panel-surface pl-[calc(18px*var(--ui-space-scale,1))] pr-[calc(18px*var(--ui-space-scale,1))] pt-[var(--studio-chat-header-padding-top,11px)]">
        {isCompact ? (
          <span className="flex h-[var(--studio-chat-control-height,34px)] flex-1 items-center text-ui-16 font-semibold tracking-[0em] dark:tracking-[0.015em] text-nav-fg">
            Run settings
          </span>
        ) : (
          <>
            <span className="flex h-[var(--studio-chat-control-height,34px)] flex-1 items-center text-ui-16 font-semibold tracking-[0em] dark:tracking-[0.015em] text-nav-fg">
              Run settings
            </span>
            <Tooltip key={open ? "open" : "closed"}>
                <TooltipPrimitive.Trigger asChild={true}>
                <button
                  type="button"
                  onClick={() => onOpenChange?.(false)}
                  className="mt-[calc((var(--studio-chat-control-height,33px)-30px*var(--ui-space-scale,1))/2)] flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-[10px] text-nav-icon-idle dark:text-nav-fg-muted transition-colors hover:bg-nav-surface-hover hover:text-black dark:hover:text-white focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  aria-label="Close run settings"
                >
                  <HugeiconsIcon
                    icon={PanelRightIcon}
                    strokeWidth={1.75}
                    className="size-icon"
                  />
                </button>
              </TooltipPrimitive.Trigger>
              <TooltipContent
                side="bottom"
                sideOffset={6}
                className="tooltip-compact"
              >
                Close run settings
              </TooltipContent>
            </Tooltip>
          </>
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
      <div className="px-[calc(18px*var(--ui-space-scale,1))] pt-3">
        {characterChat && activeThreadId ? (
          <CollapsibleSection label={t("characters.panel.title")} defaultOpen={true} first={true} reveal={castReveal} onRevealed={consumeCastReveal}>
            <Suspense fallback={null}>
              <CharacterChatPanel key={activeThreadId} threadId={activeThreadId} />
            </Suspense>
          </CollapsibleSection>
        ) : null}
        {(hasModelContent || modelConfig) && (
              <CollapsibleSection label="Model" defaultOpen={true} first={!characterChat}>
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
                      {llamaUpdating ? "Updating..." : "Update llama.cpp"}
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
                  {isUnifiedMemory ? (
                    <>
                      Context window is above Unsloth&apos;s free-memory estimate
                      ({maxContextLength?.toLocaleString()} tokens). It may
                      still load, but macOS may have to compress or swap other
                      apps and generation may slow down. Lower the context,
                      leave it on Auto, or set the KV cache to q8_0.
                    </>
                  ) : (
                    <>
                      Context window exceeds the estimated VRAM capacity (
                      {maxContextLength?.toLocaleString()} tokens). The
                      model may use system RAM.
                    </>
                  )}
                </p>
              )}
            </div>
          </CollapsibleSection>
        )}

        <CollapsibleSection
          label="Preset"
          headerAction={
            <InfoHint>
              Saving a preset also stores current load settings (
              {loadSettingNames}).
              {currentLoadSummary ? (
                <>
                  {" "}
                  Active now: {currentLoadSummary}.
                </>
              ) : null}
              {activePresetLoadSummary &&
              activePresetLoadSummary !== currentLoadSummary ? (
                <>
                  {" "}
                  Saved in preset: {activePresetLoadSummary}.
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
                  aria-label="Open preset list"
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
                      placeholder="Preset name"
                      maxLength={80}
                      autoComplete="off"
                      className={cn(
                        "!h-9 min-h-0 min-w-0 self-stretch !pl-3.5 !pr-2 py-0 text-ui-13 font-medium leading-9 text-nav-fg md:text-ui-13",
                        presetSaveState.isSaveReady &&
                          "placeholder:text-foreground/50",
                      )}
                      aria-label="Inference preset name"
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
                title={presetSaveState.title}
                aria-label={presetSaveState.title}
              >
                {presetSaveState.buttonLabel}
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
                      ? "Reset selected preset to built-in defaults"
                      : "Delete selected preset"
                    : "No saved override to delete"
                }
              >
                Delete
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
          <CollapsibleSection label="Provider" defaultOpen={true}>
            <div className="flex min-h-8 items-center justify-between gap-3">
              <div className="flex min-w-0 items-center gap-1.5">
                <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
                  Prompt caching
                </span>
                <InfoHint>
                      Reuse compatible prompt prefixes for lower latency and
                      cost.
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
                aria-label="Enable prompt caching"
              />
            </div>
            {showPromptCacheTtlControl && promptCachingEnabled ? (
              <div className="flex min-h-8 items-center justify-between gap-3 pt-5">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
                    Cache TTL
                  </span>
                  <InfoHint>
                    Anthropic exposes a 5 minute and a 1 hour ephemeral
                        cache pool. The 1 hour pool costs 2x base input on write
                        vs 1.25x for 5 minute, but reads stay 0.1x for both, so
                        a single read landing more than 5 minutes after the
                        write pays off the premium.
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
                    aria-label="Prompt cache TTL"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="5m">5 minutes</SelectItem>
                    <SelectItem value="1h">1 hour</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            ) : null}
            {showFastModeControl ? (
              <div className="flex min-h-8 items-center justify-between gap-3 pt-5">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
                    Fast mode
                  </span>
                  <InfoHint>
                    Research preview. Up to 2.5x higher output tokens per
                    second on Claude Opus 5 and 4.8 at 2x standard Opus
                    pricing.
                    Switching between fast and standard invalidates the
                    prompt cache and is incompatible with the Priority
                    service tier.
                  </InfoHint>
                </div>
                <Switch
                  className="shrink-0"
                  checked={Boolean(params.fastMode)}
                  onCheckedChange={set("fastMode")}
                  aria-label="Fast mode"
                />
              </div>
            ) : null}
          </CollapsibleSection>
        ) : null}

        {showOpenAICodeExecSection && activeExternalProvider ? (
          <CollapsibleSection label="Code Execution" defaultOpen={false}>
            <OpenAICodeExecSection
              provider={activeExternalProvider}
              apiKey={openAiApiKeyForSection}
              activeThreadId={activeThreadId}
              onProviderChange={(p) => onExternalProviderChange?.(p)}
            />
          </CollapsibleSection>
        ) : null}

        <CollapsibleSection
          label="System Prompt"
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
                  aria-label="Edit system prompt"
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
                Edit prompt
              </TooltipContent>
            </Tooltip>
          }
        >
          <div
            className={cn(
              "panel-text-surface h-20 w-full overflow-hidden corner-squircle",
              systemPromptOverflows && "cursor-pointer",
            )}
          >
            <textarea
              ref={attachPromptBox}
              value={currentSystemPrompt}
              onChange={(e) => set("systemPrompt")(e.target.value)}
              onMouseDown={(e) => {
                if (
                  systemPromptOverflows &&
                  document.activeElement !== e.currentTarget
                ) {
                  e.preventDefault();
                  openSystemPromptEditor();
                }
              }}
              placeholder="Example: You are a helpful assistant..."
              aria-label="System prompt"
              className={cn(
                "block size-full resize-none bg-transparent px-3.5 py-2.5 text-left text-ui-13 font-medium leading-relaxed text-nav-fg outline-none placeholder:text-muted-foreground",
                systemPromptOverflows && "cursor-pointer",
              )}
            />
          </div>
        </CollapsibleSection>

        <CollapsibleSection label="Sampling" defaultOpen={true}>
          <div className="flex flex-col gap-5">
            {showTemperature ? (
              <ParamSlider
                label="Temperature"
                value={params.temperature}
                min={0}
                max={2}
                step={0.01}
                onChange={set("temperature")}
                info="Controls randomness. Lower values make output focused and deterministic; higher values increase variety and creativity."
              />
            ) : null}
            {showTopP ? (
              <ParamSlider
                label="Top P"
                value={params.topP}
                min={0}
                max={1}
                step={0.01}
                onChange={set("topP")}
                format={(v) => (v === 1 ? "Off" : undefined)}
                info="Nucleus sampling. Restricts choices to the smallest set of tokens whose cumulative probability reaches this threshold. 1.0 = off."
              />
            ) : null}
            {showTopK ? (
              <ParamSlider
                label="Top K"
                value={params.topK}
                min={0}
                max={100}
                step={1}
                onChange={set("topK")}
                format={(v) => (v === 0 ? "Off" : undefined)}
                info="Limits sampling to the K most likely tokens at each step. 0 = off."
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
                      <SelectTrigger aria-label="Min P mode" className="w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="server-default">
                          Server default
                        </SelectItem>
                        <SelectItem value="custom">Custom</SelectItem>
                      </SelectContent>
                    </Select>
                    {effectiveMinPMode(params) === "server-default" ? (
                      <p className="text-ui-11 text-muted-foreground">
                        Uses the server’s sampling settings.
                      </p>
                    ) : null}
                  </div>
                ) : null}
                <ParamSlider
                  label="Min P"
                  value={params.minP}
                  disabled={
                    isVllm && effectiveMinPMode(params) === "server-default"
                  }
                  min={0}
                  max={1}
                  step={0.01}
                  onChange={set("minP")}
                  info="Drops tokens whose probability is below this fraction of the top token's probability. Filters unlikely candidates."
                />
              </div>
            ) : null}
            {showRepetitionPenalty ? (
              <ParamSlider
                label="Repetition Penalty"
                value={params.repetitionPenalty}
                min={1}
                max={2}
                step={0.01}
                onChange={set("repetitionPenalty")}
                format={(v) => (v === 1 ? "Off" : undefined)}
                info="Down-weights tokens that have already appeared, reducing repetition. 1.0 = off; higher values penalize more strongly."
              />
            ) : null}
            {showPresencePenalty ? (
              <ParamSlider
                label="Presence Penalty"
                value={params.presencePenalty}
                min={0}
                max={2}
                step={0.01}
                onChange={set("presencePenalty")}
                format={(v) => (v === 0 ? "Off" : undefined)}
                info="Penalizes any token that has already appeared at least once, encouraging the model to introduce new topics. 0 = off."
              />
            ) : null}
            {externalProviderType !== "github_copilot" ? (
              <ParamSlider
                label="Max Tokens"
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
                    ? "Max"
                    : undefined
                }
                info="Maximum number of tokens to generate per response. Generation stops at this limit or when the model emits an end-of-sequence token."
              />
            ) : (
              <p className="text-xs text-muted-foreground">Copilot manages response length.</p>
            )}
            {showSeed ? (
              <div className="flex min-h-8 items-center justify-between gap-3">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
                    Seed
                  </span>
                  <InfoHint>
                    Pins the sampling draw so the same prompt and settings can
                    reproduce the same reply. Leave blank to draw a fresh seed
                    each request. It only fixes the draw, so the other sampling
                    settings have to stay put as well; at Temperature 0 decoding
                    is already greedy and a seed changes nothing. Matching a
                    reply also needs the model loaded with Parallel Slots at 1
                    and Speculative Decoding off, since both change how tokens
                    are batched and that moves the result.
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
                  placeholder="Random"
                  aria-label="Seed"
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
          <CollapsibleSection label="Tools">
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
          <CollapsibleSection label="Retrieval">
            <RetrievalSettingsSection />
          </CollapsibleSection>
            )}

        {modelInfo && (
          <CollapsibleSection label="Information">{modelInfo}</CollapsibleSection>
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
        clearLabel="Clear"
        canClearDefault={systemPromptInherited}
        saveDisabled={!settingsHydrated || threadScopedSettingsPending}
        draft={systemPromptEditorDraft}
        onDraftChange={setSystemPromptEditorDraft}
        title="Edit System Prompt"
        description="This prompt is part of the current configuration and saves with the preset."
        helperText="Changes take effect when you save. Insert variables with {{ env }}."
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
        <SheetContent side="right" data-chat-settings-sheet="" className="w-[min(calc(18rem*var(--ui-space-scale,1)),100vw)] p-0 font-heading">
          <SheetHeader className="sr-only">
            <SheetTitle>Run settings</SheetTitle>
            <SheetDescription>Chat inference settings</SheetDescription>
          </SheetHeader>
          {/* The docked panel's slot, so the sheet gets its glass. */}
          <div data-tour="chat-settings" data-slot="chat-settings-panel" className="relative flex h-full flex-col">
            {settingsContent}
          </div>
        </SheetContent>
      </Sheet>
    );
  }

  return (
    <aside
      ref={asideRef}
      data-tour="chat-settings"
      data-slot="chat-settings-panel"
      inert={!open}
      className={cn(
        "relative z-50 shrink-0 bg-panel-surface text-panel-surface-fg font-heading",
        open ? "w-(--chat-settings-width)" : "w-0 overflow-hidden",
      )}
      style={
        {
          "--chat-settings-width": `${settingsWidth * settingsScale}px`,
          height: `calc(100% - ${CHAT_SETTINGS_TOP})`,
          marginTop: CHAT_SETTINGS_TOP,
        } as CSSProperties
      }
    >
      {open ? (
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
          open && "border-l border-panel-edge",
        )}
      >
        {settingsContent}
      </div>
    </aside>
  );
}

function MaxToolCallsSlider() {
  const maxToolCalls = useChatRuntimeStore((s) => s.maxToolCallsPerMessage);
  const setMaxToolCalls = useChatRuntimeStore(
    (s) => s.setMaxToolCallsPerMessage,
  );

  // Slider range 0-51; 51 maps to UNLIMITED_TOOL_CALLS ("Max")
  const sliderValue =
    maxToolCalls >= UNLIMITED_TOOL_CALLS ? 51 : Math.min(maxToolCalls, 50);

  return (
    <ParamSlider
      label="Max Tool Calls Per Message"
      value={sliderValue}
      min={0}
      max={51}
      step={1}
      onChange={(v) => setMaxToolCalls(v >= 51 ? UNLIMITED_TOOL_CALLS : v)}
      format={(v) => (v >= 51 ? "Max" : v === 0 ? "Off" : undefined)}
      info="Cap on tool/function calls the model may invoke within a single response. 0 disables tool use; Max removes the cap. Turning on MCP sets it to Max."
    />
  );
}

function ToolCallTimeoutSlider() {
  const timeout = useChatRuntimeStore((s) => s.toolCallTimeout);
  const setTimeout_ = useChatRuntimeStore((s) => s.setToolCallTimeout);

  // Slider 1-31; 31 maps to 9999 ("Max")
  const sliderValue = timeout >= 9999 ? 31 : Math.min(Math.max(timeout, 1), 30);

  return (
    <ParamSlider
      label="Max Tool Call Duration"
      value={sliderValue}
      min={1}
      max={31}
      step={1}
      onChange={(v) => setTimeout_(v >= 31 ? 9999 : v)}
      format={(v) =>
        v >= 31 ? "Max" : v === 1 ? "1 minute" : `${v} minutes`
      }
      valueSize={10}
      info="Per-call wall-clock limit. Python and Terminal calls still running when it elapses move to the background and keep running, and the model can check on or stop them. Other tools are stopped. Max waits for every call to finish."
    />
  );
}

function AutoHealToolCallsToggle() {
  const autoHealToolCalls = useChatRuntimeStore((s) => s.autoHealToolCalls);
  const setAutoHealToolCalls = useChatRuntimeStore(
    (s) => s.setAutoHealToolCalls,
  );

  return (
    <div className="flex min-h-8 items-center justify-between gap-3">
      <div className="flex min-w-0 items-center gap-1.5">
        <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
          Auto-Healing Tool Calls
        </span>
        <InfoHint>
          Unsloth auto-fixes broken tool calls so inference output is never
          broken.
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
  const nudgeToolCalls = useChatRuntimeStore((s) => s.nudgeToolCalls);
  const setNudgeToolCalls = useChatRuntimeStore((s) => s.setNudgeToolCalls);

  return (
    <div className="flex min-h-8 items-center justify-between gap-3">
      <div className="flex min-w-0 items-center gap-1.5">
        <span className="min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
          Nudge Tool Calls
        </span>
        <InfoHint>
          When a tool call cannot be repaired, re-ask the model once so the
          intended tool still runs. API requests stay opt-in.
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
          Deduplicate Tool Calls
        </span>
        <InfoHint>
          Skips a tool call identical to one that already succeeded in this
          response and tells the model it was a duplicate. Turn off to let a
          repeated call run again.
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
            Confirm tool calls
          </span>
          <InfoHint>
            When on, every local Unsloth tool call pauses for your approval
            before it runs (the "Ask for approval" level). When off, tool calls
            run without prompts inside the sandbox (the "Run automatically"
            level); on a computer without a working OS sandbox, risky Python
            and Terminal calls still ask.
            Provider-hosted tools are not gated here.
          </InfoHint>
        </div>
        {permissionMode === "full" ? (
          <span className="text-ui-11 text-muted-foreground">
            Overridden by Full access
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
  const permissionMode = useChatRuntimeStore((s) => s.permissionMode);

  return (
    <div className="flex flex-col gap-2">
      <div className="flex min-w-0 items-center gap-1.5">
        <span className="whitespace-nowrap text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg">
          Tool permissions
        </span>
        <InfoHint>
          Choose how Unsloth approves tool calls before they run. Full access
          disables confirmations and the code sandbox.
        </InfoHint>
      </div>
      <PermissionModeDropdown triggerClassName="h-9 w-full justify-between rounded-full border-0 bg-[var(--panel-input-surface)] px-3.5 text-ui-13 font-medium text-nav-fg shadow-none hover:bg-[var(--panel-input-surface)]" />
      {permissionMode === "full" ? (
        <span className="text-ui-11 text-muted-foreground">
          Tool calls run with no confirmation and no sandbox.
        </span>
      ) : null}
    </div>
  );
}
