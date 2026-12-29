// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { ClearCornerCards } from "@/components/clear-corner-cards";
import { TooltipProvider } from "@/components/ui/tooltip";
import { ApiProviderLogo } from "@/features/chat/api-provider-logo";

import type { HubCapabilityFilter } from "@/features/hub";
import type { HfTaskFilter } from "@/features/hub/hooks/use-hub-model-search";
// eslint-disable-next-line no-restricted-imports -- The settings barrel imports this feature back.
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import {
  isNpuModelId,
  NPU_MODEL_PREFIX,
  npuDisplayNameNow,
  useNpuDisplayName,
  useNpuStatus,
} from "@/features/npu";
import type { MediaListCards } from "@/hooks/use-media-load-cards";
import { isMobileViewport, useIsMobile } from "@/hooks/use-mobile";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { getHubWebEndpoint } from "@/lib/hf-endpoint";
import { openLink } from "@/lib/open-link";
import { snapInlinePadding } from "@/lib/snap-padding";
import { cn } from "@/lib/utils";
import {
  CheckmarkCircle02Icon,
  CloudIcon,
  Download01Icon,
  RemoveCircleIcon,
  SparklesIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
  type RefObject,
  useEffect,
  useMemo,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import {
  modelConfigTarget,
} from "../model-config/model-config-handoff";
import { modelConfigInstanceKey } from "../model-config/config-signature";
import {
  modelDisplayName,
} from "../model-config/model-identity";
import {
  resolveInitialConfig,
} from "../model-config/per-model-config";
import { ModelConfigPage } from "./model-config-page";
import {
  missingExternalModel,
} from "./model-selector/missing-external-model";
import type { CommunityModelPolicy } from "./model-selector/audio-picker-policy";
import {
  artifactForRepoId,
  type CatalogGroup,
} from "./model-selector/model-catalog";
import {
  HubModelPicker,
  hasDownloadedModels,
  type ModelPickerRowFilter,
} from "./model-selector/pickers";
import {
  type HubSection,
  resolveHubSection,
} from "./model-selector/hub-section";
import { PillTabs } from "./model-selector/pill-tabs";
import { withLoadedPrecision } from "./model-selector/loaded-precision-trigger";
import type {
  ExternalModelOption,
  ModelDownloadFootprintResolver,
  ModelOption,
  ModelPickTarget,
  ModelSelectorChangeMeta,
} from "./model-selector/types";

export type {
  DeletedModelRef,
  ExternalModelOption,
  LoraModelOption,
  ModelOption,
  ModelSelectorChangeMeta,
} from "./model-selector/types";
export type { ExternalConnectionRef } from "./model-selector/missing-external-model";
export type { ModelPickerRowFilter } from "./model-selector/pickers";

interface ModelSelectorProps {
  models: ModelOption[];
  additionalOnDeviceModels?: ModelOption[];
  loadedModelIdOverride?: string;
  /** Paired with `loadedModelIdOverride`; null means none. */
  loadedGgufVariantOverride?: string | null;
  loadedPrecisionOverride?: string | null;
  externalModels?: ExternalModelOption[];
  value?: string;
  /** Omitted means a selection is a load. */
  loaded?: boolean;
  activeGgufVariant?: string | null;
  onValueChange?: (value: string, meta: ModelSelectorChangeMeta) => void;
  resolveDownloadFootprint?: ModelDownloadFootprintResolver;
  onEject?: (modelId?: string) => void;
  variant?: "outline" | "ghost" | "muted";
  className?: string;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  triggerDataTour?: string;
  task?: HfTaskFilter;
  catalog?: CatalogGroup[];
  /** Also lists non-unsloth `task` models; only for runtimes loading any publisher. */
  communityModelPolicy?: CommunityModelPolicy;
  opaqueKind?: "diffusers_pipeline" | "diffusers_modular_pipeline";
  mediaCards?: MediaListCards;
  rowFilter?: ModelPickerRowFilter;
  rowNote?: (id: string) => ReactNode;
  leadIds?: readonly string[];
  cpuLoad?: boolean;
  moreModels?: {
    label: string;
    models: (ModelOption & { sizeBytes?: number | null })[];
  };
  /** Search Hub button's opening Hub filter; also shows the button on curated task pickers. */
  hubCapability?: HubCapabilityFilter;
  hubRepo?: string;
  placeholder?: string;
  triggerLabel?: string;
  align?: "start" | "end";
  embedded?: boolean;
}

// Inside the text box so the gap truncates away with the text.
const GAP_BEFORE = "before:inline-block before:w-2 before:content-['']";

function ModelSelectorTrigger({
  currentModel,
  isLoaded,
  variant = "outline",
  className,
  dataTour,
  onEject,
  placeholder = "Select model",
  onPointerDown,
}: {
  currentModel?: ModelOption;
  isLoaded: boolean;
  variant?: "outline" | "ghost" | "muted";
  className?: string;
  dataTour?: string;
  onEject?: () => void;
  placeholder?: string;
  onPointerDown?: (event: PointerEvent<HTMLButtonElement>) => void;
}) {
  const triggerTitle = currentModel?.name ?? placeholder;
  const subtitle = currentModel?.description;
  return (
    <PopoverTrigger asChild={true}>
      <button
        type="button"
        data-tour={dataTour}
        onPointerDown={onPointerDown}
        className={cn(
          "unsloth-model-selector-trigger group/trigger flex min-w-0 items-center gap-2 transition-colors",
          variant === "outline" &&
            "rounded-full border border-border hover:bg-accent has-[[data-eject-hit]:hover]:!bg-transparent",
          variant === "ghost" &&
            "rounded-[10px] hover:bg-nav-surface-hover has-[[data-eject-hit]:hover]:!bg-transparent",
          variant === "muted" &&
            "rounded-full bg-muted hover:bg-muted has-[[data-eject-hit]:hover]:!bg-muted",
          "h-9 pl-4 pr-2 text-sm",
          className,
        )}
      >
        {isLoaded &&
          (onEject ? (
            // Mouse-only span shortcut; keyboard and SR users use the "Eject model" button.
            <span
              aria-hidden={true}
              title="Eject model"
              data-eject-hit={true}
              onPointerDown={(event) => event.stopPropagation()}
              onClick={(event) => {
                event.stopPropagation();
                onEject();
              }}
              className="-m-1 flex size-5 shrink-0 cursor-pointer items-center justify-center rounded-full transition-colors hover:bg-[rgb(0_0_0_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] [@media(hover:none)]:pointer-events-none"
            >
              <HugeiconsIcon
                icon={CheckmarkCircle02Icon}
                strokeWidth={1.75}
                className="size-3.5 text-emerald-500 group-hover/trigger:hidden"
              />
              <HugeiconsIcon
                icon={RemoveCircleIcon}
                strokeWidth={1.75}
                className="hidden size-3.5 text-red-500 group-hover/trigger:block"
              />
            </span>
          ) : (
            <span className="size-2 shrink-0 rounded-full bg-emerald-500" />
          ))}
        {currentModel?.icon ? (
          <span className="flex shrink-0 items-center">
            {currentModel.icon}
          </span>
        ) : null}
        <span className="flex min-w-0 flex-1 items-baseline">
          <span className="flex min-w-0 items-baseline">
            <span className="flex max-w-full shrink-0 items-baseline whitespace-nowrap font-heading text-ui-16 font-medium leading-tight text-black dark:text-foreground">
              <span title={triggerTitle} className="min-w-0 truncate">{triggerTitle}</span>
            </span>
            {subtitle && (
              <span
                className={cn(
                  "min-w-0 shrink-[1000] truncate text-xs leading-tight text-muted-foreground",
                  GAP_BEFORE,
                )}
              >
                {subtitle}
              </span>
            )}
          </span>
          {currentModel?.descriptionSuffix && (
            <span
              className={cn(
                "min-w-0 shrink-[1000000] truncate whitespace-nowrap text-xs leading-tight text-muted-foreground",
                !subtitle && GAP_BEFORE,
              )}
            >
              {/* Own span: a flex item drops the leading space of its text. */}
              {subtitle ? <span className="whitespace-pre"> - </span> : null}
              {currentModel.descriptionSuffix}
            </span>
          )}
        </span>
        <span
          data-empty={currentModel ? undefined : ""}
          className="-ml-1 flex size-4 shrink-0 items-center justify-center"
        >
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            strokeWidth={1.75}
            className="size-3.5 text-muted-foreground"
          />
        </span>
      </button>
    </PopoverTrigger>
  );
}

const HUB_SECTION_KEY = "unsloth_model_selector_section";
function loadLastHubSection(): HubSection | null {
  try {
    const raw = localStorage.getItem(HUB_SECTION_KEY);
    return raw === "downloaded" || raw === "recommended" ? raw : null;
  } catch {
    return null;
  }
}
function saveLastHubSection(section: HubSection): void {
  if (section !== "downloaded" && section !== "recommended") return;
  try {
    localStorage.setItem(HUB_SECTION_KEY, section);
  } catch {
    // Ignore unavailable storage.
  }
}
function defaultHubSection(hasAdditionalOnDeviceModels = false): HubSection {
  return (
    loadLastHubSection() ??
    (hasDownloadedModels() || hasAdditionalOnDeviceModels
      ? "downloaded"
      : "recommended")
  );
}

const HUB_SECTION_TABS: { value: string; label: string; icon?: ReactNode }[] = [
  {
    value: "recommended",
    label: "Recommended",
    icon: <HugeiconsIcon icon={SparklesIcon} className="size-3.5 shrink-0" />,
  },
  {
    value: "downloaded",
    label: "On Device",
    icon: <HugeiconsIcon icon={Download01Icon} className="size-3.5 shrink-0" />,
  },
];

function ModelSelectorContent({
  open,
  openedByTouch,
  models,
  additionalOnDeviceModels,
  loadedModelIdOverride,
  loadedGgufVariantOverride,
  externalModels,
  value,
  loaded,
  onSelect,
  resolveDownloadFootprint,
  onEject,
  onBrowseHub,
  browseHubHint,
  onConfigureConnection,
  task,
  catalog,
  communityModelPolicy,
  opaqueKind,
  mediaCards,
  rowFilter,
  rowNote,
  leadIds,
  cpuLoad,
  moreModels,
  align = "start",
  embedded = false,
}: {
  embedded?: boolean;
  open: boolean;
  openedByTouch?: RefObject<boolean>;
  models: ModelOption[];
  additionalOnDeviceModels?: ModelOption[];
  loadedModelIdOverride?: string;
  loadedGgufVariantOverride?: string | null;
  externalModels: ExternalModelOption[];
  value?: string;
  loaded?: boolean;
  onSelect: (id: string, meta: ModelSelectorChangeMeta) => void;
  resolveDownloadFootprint?: ModelDownloadFootprintResolver;
  onEject?: (modelId?: string) => void;
  onBrowseHub?: () => void;
  browseHubHint?: string;
  onConfigureConnection?: (providerId: string) => void;
  task?: HfTaskFilter;
  catalog?: CatalogGroup[];
  communityModelPolicy?: CommunityModelPolicy;
  opaqueKind?: "diffusers_pipeline" | "diffusers_modular_pipeline";
  mediaCards?: MediaListCards;
  rowFilter?: ModelPickerRowFilter;
  rowNote?: (id: string) => ReactNode;
  leadIds?: readonly string[];
  cpuLoad?: boolean;
  moreModels?: {
    label: string;
    models: (ModelOption & { sizeBytes?: number | null })[];
  };
  align?: "start" | "end";
}) {
  const t = useT();
  const smallScreen = useIsMobile();
  const hasSelection = Boolean(value);
  const hasExternal = externalModels.length > 0;
  const [npuStatus, setNpuStatus] = useNpuStatus(open && !task);
  const npu =
    !task && npuStatus?.supported === true
      ? { status: npuStatus, onStatusChange: setNpuStatus }
      : undefined;
  const hubSectionTabs = useMemo(
    () =>
      hasExternal
        ? [
            ...HUB_SECTION_TABS,
            {
              value: "connected",
              label: "Connected",
              icon: (
                <HugeiconsIcon icon={CloudIcon} className="size-3.5 shrink-0" />
              ),
            },
          ]
        : HUB_SECTION_TABS,
    [hasExternal],

  );
  const wantsConnectedDefault = Boolean(
    value && externalModels.some((model) => model.id === value),
  );
  const hasAdditionalOnDeviceModels =
    (additionalOnDeviceModels?.length ?? 0) > 0;
  const [hubSection, setHubSection] = useState<HubSection>(() =>
    wantsConnectedDefault
      ? "connected"
      : defaultHubSection(hasAdditionalOnDeviceModels),
  );
  const [sectionChosenThisOpen, setSectionChosenThisOpen] = useState(false);
  const [hasDeviceModels, setHasDeviceModels] = useState<boolean | null>(null);
  // Inventory is per task: other tasks' downloads must not open a remembered On Device tab empty.
  const effectiveHubSection = resolveHubSection({
    section: hubSection,
    hasExternal,
    hasDeviceModels,
    sectionChosenThisOpen,
  });

  const [configTarget, setConfigTarget] = useState<ModelPickTarget | null>(
    null,
  );

  // Cleared during render: in an effect, a quick reopen dropped the adopted target.
  const [renderedOpen, setRenderedOpen] = useState(open);
  if (renderedOpen !== open) {
    setRenderedOpen(open);
    if (!open) {
      setSectionChosenThisOpen(false);
      setConfigTarget(null);
    }
  }

  const wasOpen = useRef(open);
  useEffect(() => {
    if (open && !wasOpen.current) {
      setHubSection(
        wantsConnectedDefault
          ? "connected"
          : defaultHubSection(hasAdditionalOnDeviceModels),
      );
    }
    wasOpen.current = open;
  }, [open, wantsConnectedDefault, hasAdditionalOnDeviceModels]);

  function focusActiveModelOption(root: HTMLElement): boolean {
    const option =
      root.querySelector<HTMLElement>(
        '[role="tabpanel"]:not([hidden]) [data-model-picker-active-option="true"]',
      ) ??
      root.querySelector<HTMLElement>(
        '[data-model-picker-active-option="true"]',
      ) ??
      root.querySelector<HTMLElement>(
        '[role="tabpanel"]:not([hidden]) [data-model-picker-option]',
      ) ??
      root.querySelector<HTMLElement>("[data-model-picker-option]");
    if (!option) {
      return false;
    }
    option.focus();
    return true;
  }

  function handlePickerEntryKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    if (event.key !== "ArrowDown") {
      return;
    }

    const target = event.target;
    if (!(target instanceof HTMLElement)) {
      return;
    }
    const isPickerSearchInput = target.matches(
      "[data-model-picker-search-input]",
    );
    const isTabTrigger = Boolean(target.closest('[role="tab"]'));
    if (!isPickerSearchInput && !isTabTrigger) {
      return;
    }

    if (focusActiveModelOption(event.currentTarget)) {
      event.preventDefault();
    }
  }

  const openConfigPage = (id: string, meta: ModelSelectorChangeMeta) => {
    const displayName = isNpuModelId(id)
      ? (npuDisplayNameNow(id) ?? id.slice(NPU_MODEL_PREFIX.length))
      : undefined;
    setConfigTarget(modelConfigTarget(id, meta, displayName));
  };
  const visibleConfigTarget = open ? configTarget : null;
  const handlePick = (id: string, meta: ModelSelectorChangeMeta) => {
    if (meta.source === "external") {
      onSelect(id, meta);
      return;
    }
    const resolved = resolveInitialConfig(id, meta.ggufVariant);
    onSelect(id, {
      ...meta,
      ...(resolved.remembered ? { config: resolved.config } : {}),
    });
  };

  // Padding snaps once at mount; opened on Run settings it stays zero after Back, so re-snap.
  const surfaceRef = useRef<HTMLDivElement>(null);
  const showingConfig = visibleConfigTarget !== null;
  const lastShowingConfig = useRef(showingConfig);
  useLayoutEffect(() => {
    if (lastShowingConfig.current === showingConfig) {
      return;
    }
    lastShowingConfig.current = showingConfig;
    const surface = surfaceRef.current;
    if (!surface) {
      return;
    }
    surface.style.removeProperty("padding-left");
    surface.style.removeProperty("padding-right");
    snapInlinePadding(surface);
  }, [showingConfig]);

  const panel = (
    <TooltipProvider
      delayDuration={0}
      skipDelayDuration={0}
      disableHoverableContent={true}
    >
      {visibleConfigTarget ? (
        <div className="min-h-0 w-full overflow-y-auto pt-4.5 pr-[calc(var(--spacing)*5+min(var(--overlay-scrollbar-gutter,0px),var(--spacing)*2))] pb-4.5 pl-7 [scrollbar-gutter:stable]">
          <ModelConfigPage
            key={modelConfigInstanceKey(
              visibleConfigTarget.configId ?? visibleConfigTarget.id,
              visibleConfigTarget.ggufVariant,
              null,
            )}
            target={visibleConfigTarget}
            onBack={() => setConfigTarget(null)}
            onRun={(config, isDiffusion) =>
              onSelect(
                visibleConfigTarget.configId ?? visibleConfigTarget.id,
                {
                  ...visibleConfigTarget.meta,
                  config,
                  isDiffusion,
                  forceReload: true,
                },
              )
            }
            loadedConfig={null}
            loadedContextLength={null}
            initialConfig={null}
          />
        </div>
      ) : (
        <>
          <HubModelPicker
            open={open}
            models={models}
            additionalOnDeviceModels={additionalOnDeviceModels}
            loadedModelIdOverride={loadedModelIdOverride}
            loadedGgufVariantOverride={loadedGgufVariantOverride}
            externalModels={externalModels}
            value={value}
            valueLoaded={loaded}
            onSelect={handlePick}
            resolveDownloadFootprint={resolveDownloadFootprint}
            onBrowseHub={onBrowseHub}
            browseHubHint={browseHubHint}
            onConfigureConnection={onConfigureConnection}
            onConfigure={openConfigPage}
            onEject={hasSelection && onEject ? onEject : undefined}
            task={task}
            catalog={catalog}
            communityModelPolicy={communityModelPolicy}
            opaqueKind={opaqueKind}
            mediaCards={mediaCards}
            rowFilter={rowFilter}
            rowNote={rowNote}
            leadIds={leadIds}
            cpuLoad={cpuLoad}
            moreModels={moreModels}
            npu={npu}
            onDeviceInventoryChange={setHasDeviceModels}
            section={effectiveHubSection}
            sectionToggle={
              <PillTabs
                // The panel reserves --picker-tab-pad per pill: keep both in step.
                className="[&_[role=tab]]:px-[calc(0.75rem*var(--ui-space-scale,1)_+_var(--picker-tab-pad)/2)]"
                ariaLabel={t("picker.hubSectionAriaLabel")}
                tabs={hubSectionTabs}
                value={effectiveHubSection}
                onValueChange={(next) => {
                  const section = next as HubSection;
                  setSectionChosenThisOpen(true);
                  setHubSection(section);
                  saveLastHubSection(section);
                }}
                fit={true}
              />
            }
          />
        </>
      )}
    </TooltipProvider>
  );
  if (embedded) {
    return (
      <div
        data-external={hasExternal || undefined}
        onKeyDown={handlePickerEntryKeyDown}
        className={cn(
          "flex min-w-0 max-w-[calc(100vw-1rem)] flex-col",
          visibleConfigTarget
            ? "max-h-[var(--radix-popover-content-available-height)] w-[min(468px,calc(100vw-1rem))] overflow-hidden"
            : hasExternal
              ? "w-[min(var(--picker-panel-w-external),calc(100vw-1rem))] pt-2 pl-4 pr-4"
              : "w-[min(var(--picker-panel-w),calc(100vw-1rem))] pt-2 pl-4 pr-2",
        )}
      >
        {panel}
      </div>
    );
  }
  return (
    <PopoverContent
      align={align}
      alignOffset={align === "start" ? 10 : 0}
      dropdownGlow="picker"
      collisionPadding={smallScreen ? 8 : undefined}
      ref={surfaceRef}
      data-external={hasExternal || undefined}
      aria-label={
        visibleConfigTarget
          ? `Run settings for ${visibleConfigTarget.displayName}`
          : undefined
      }
      onKeyDown={handlePickerEntryKeyDown}
      onOpenAutoFocus={(event) => {
        if (openedByTouch?.current) {
          openedByTouch.current = false;
          event.preventDefault();
        }
      }}
      className={cn(
        "unsloth-model-selector-menu menu-soft-surface ring-0 max-w-[calc(100vw-1rem)] min-w-0 gap-0",
        visibleConfigTarget
          ? // Clips, never scrolls: an always-on scrollbar would square the corners.
            // !px-0 stops the list view's inline padding holding the scrollbar off the edge.
            cn(
              "max-h-[var(--radix-popover-content-available-height)] overflow-hidden p-0 !px-0",
              hasExternal
                ? "w-[min(var(--picker-panel-w-external),calc(100vw-1rem))]"
                : "w-[min(var(--picker-panel-w),calc(100vw-1rem))]",
            )
          : cn(
              "overflow-hidden pt-4 pb-0 pl-4",
              hasExternal
                ? "w-[min(var(--picker-panel-w-external),calc(100vw-1rem))] pr-4"
                : "w-[min(var(--picker-panel-w),calc(100vw-1rem))] pr-2",
            ),
      )}
    >
      {mediaCards && <ClearCornerCards of="[data-slot=popover-content]" />}
      {panel}
    </PopoverContent>
  );
}

export function ModelSelector({
  models,
  additionalOnDeviceModels = [],
  loadedModelIdOverride,
  loadedGgufVariantOverride,
  loadedPrecisionOverride,
  externalModels = [],
  value,
  activeGgufVariant,
  onValueChange,
  resolveDownloadFootprint,
  onEject,
  variant = "outline",
  className,
  open: controlledOpen,
  onOpenChange,
  triggerDataTour,
  task,
  catalog,
  communityModelPolicy = "none",
  opaqueKind,
  mediaCards,
  rowFilter,
  rowNote,
  leadIds,
  cpuLoad,
  moreModels,
  hubCapability,
  hubRepo,
  placeholder,
  triggerLabel,
  align,
  loaded,
  embedded = false,
}: ModelSelectorProps) {
  const [uncontrolledOpen, setUncontrolledOpen] = useState(false);
  const open = controlledOpen ?? uncontrolledOpen;
  const setOpen = onOpenChange ?? setUncontrolledOpen;
  const openedByTouch = useRef(false);
  const navigate = useNavigate();
  const t = useT();
  const [uncontrolled, setUncontrolled] = useState("");

  const selected = value ?? uncontrolled;
  // An image or video load can evict the chat model while the pick survives.
  const isLoaded = selected !== "" && (loaded ?? true);

  const optionById = useMemo(() => {
    const all = new Map<string, ModelOption>();
    for (const model of moreModels?.models ?? []) {
      all.set(model.id, model);
    }
    for (const model of models) {
      all.set(model.id, model);
    }
    for (const externalModel of externalModels) {
      all.set(externalModel.id, {
        ...externalModel,
        description: externalModel.providerName,
        icon: (
          <ApiProviderLogo
            providerType={externalModel.providerType}
            providerId={externalModel.providerId}
            className="size-4"
            title={externalModel.providerName}
          />
        ),
      });
    }
    return all;
  }, [externalModels, models, moreModels]);

  const triggerGgufVariant =
    loadedGgufVariantOverride !== undefined
      ? selected &&
        loadedModelIdOverride &&
        selected.toLowerCase() === loadedModelIdOverride.toLowerCase()
        ? loadedGgufVariantOverride
        : null
      : activeGgufVariant;
  const npuName = useNpuDisplayName(selected);
  const currentModel = useMemo(() => {
    if (!selected) return undefined;
    if (npuName) {
      return { ...(optionById.get(selected) ?? { id: selected }), name: npuName };
    }
    // A cached vendor copy loads for its unsloth mirror; name it by the mirror's option.
    const mirrorId =
      catalog && artifactForRepoId(selected, catalog)?.artifact.repoId;
    const found =
      optionById.get(selected) ??
      (mirrorId ? optionById.get(mirrorId) : undefined);
    const missingExternal = found
      ? null
      : missingExternalModel(selected, externalModels);
    // A cached GGUF's checkpoint is a snapshot path; the leaf matches the later catalog row.
    const fallbackName = missingExternal?.modelName ?? modelDisplayName(selected);
    const showsLoaded =
      Boolean(loadedModelIdOverride) && selected.toLowerCase() === loadedModelIdOverride?.toLowerCase();
    if (loadedPrecisionOverride && showsLoaded) {
      return withLoadedPrecision(
        found ?? { id: selected, name: fallbackName },
        loadedPrecisionOverride,
      );
    }
    if (triggerGgufVariant) {
      const desc = `GGUF · ${triggerGgufVariant}`;
      return found
        ? { ...found, description: undefined, descriptionSuffix: desc }
        : { id: selected, name: fallbackName, descriptionSuffix: desc };
    }
    if (missingExternal) {
      const disabled = missingExternal.state === "disabled";
      return {
        id: selected,
        name: fallbackName,
        description: missingExternal.providerName
          ? t(
              disabled
                ? "picker.modelDisabledByProvider"
                : "picker.modelDroppedByProvider",
              { provider: missingExternal.providerName },
            )
          : t(disabled ? "picker.modelDisabled" : "picker.modelDropped"),
      };
    }
    return found ?? { id: selected, name: fallbackName };
  }, [
    selected,
    npuName,
    optionById,
    catalog,
    triggerGgufVariant,
    loadedModelIdOverride,
    loadedPrecisionOverride,
    externalModels,
    t,
  ]);

  function handleSelect(id: string, meta: ModelSelectorChangeMeta) {
    if (onValueChange) {
      onValueChange(id, meta);
    } else {
      setUncontrolled(id);
    }
    setOpen(false);
  }

  function handleEject(modelId?: string) {
    onEject?.(modelId);
    if (!modelId) setOpen(false);
  }

  function handleBrowseHub() {
    setOpen(false);
    if (hubRepo) {
      openLink(`${getHubWebEndpoint()}/${hubRepo}`);
      return;
    }
    void navigate({
      to: "/hub",
      search: {
        tab: "discover",
        capability: hubCapability,
        audioTask:
          hubCapability === "audio" && task ? [task].flat() : undefined,
      },
    });
  }

  function handleConfigureConnection(providerId: string) {
    setOpen(false);
    useSettingsDialogStore.getState().openConnectionSettings(providerId);
  }

  const content = (
    <ModelSelectorContent
      embedded={embedded}
      open={embedded || open}
      openedByTouch={openedByTouch}
      models={models}
      additionalOnDeviceModels={additionalOnDeviceModels}
      loadedModelIdOverride={loadedModelIdOverride}
      loadedGgufVariantOverride={loadedGgufVariantOverride}
      externalModels={externalModels}
      value={selected}
      loaded={loaded}
      onSelect={handleSelect}
      resolveDownloadFootprint={resolveDownloadFootprint}
      onEject={onEject ? handleEject : undefined}
      browseHubHint={hubRepo ? `Open ${hubRepo} in a new tab` : undefined}
      onBrowseHub={
        task && communityModelPolicy === "none" && !hubCapability
          ? undefined
          : handleBrowseHub
      }
      onConfigureConnection={handleConfigureConnection}
      task={task}
      catalog={catalog}
      communityModelPolicy={communityModelPolicy}
      opaqueKind={opaqueKind}
      mediaCards={mediaCards}
      rowFilter={rowFilter}
      rowNote={rowNote}
      leadIds={leadIds}
      cpuLoad={cpuLoad}
      moreModels={moreModels}
      align={align}
    />
  );
  if (embedded) return content;
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <ModelSelectorTrigger
        currentModel={triggerLabel ? undefined : currentModel}
        isLoaded={isLoaded && (!triggerLabel || triggerLabel !== placeholder)}
        variant={variant}
        className={className}
        dataTour={triggerDataTour}
        onEject={onEject ? () => handleEject() : undefined}
        placeholder={triggerLabel ?? placeholder}
        onPointerDown={(event) => {
          openedByTouch.current =
            !open && event.pointerType === "touch" && isMobileViewport();
        }}
      />
      {content}
    </Popover>
  );
}

ModelSelector.Trigger = ModelSelectorTrigger;
ModelSelector.Content = ModelSelectorContent;
