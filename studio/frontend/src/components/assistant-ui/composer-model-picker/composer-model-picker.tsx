// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ModelMemoryBarFor } from "@/components/model-memory-bar";
import { Button } from "@/components/ui/button";
import {
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
} from "@/components/ui/dropdown-menu";
import { NonModalDropdownMenu } from "@/components/ui/non-modal-dropdown-menu";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { ShortcutKbd } from "@/components/ui/shortcut-kbd";
import { usePlatformStore } from "@/config/env";
import { audioPickSearch } from "@/features/audio/route-search";
import { useIsAccountOwner } from "@/features/auth";
import {
  type CachedGgufRepo,
  type CachedModelRepo,
  type ChatModelSummary,
  type GgufVariantDetail,
  deleteFineTunedModel,
  revealFineTunedModel,
  useChatActive,
} from "@/features/chat";
import { ApiProviderLogo } from "@/features/chat/api-provider-logo";
import {
  isExternalModelId,
  newConnectionRequest,
  parseExternalModelId,
} from "@/features/chat/external-providers";
import { DROP_CUE_CLASS } from "@/features/chat/hooks/use-sidebar-drag";
import {
  modelCatalogVersion,
  subscribeModelCatalog,
} from "@/features/chat/model-catalog";
import { providerLogoPath } from "@/features/chat/provider-logo-path";
import { ensureServedModelControls } from "@/features/chat/served-model-catalog";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import {
  type Capability,
  CapabilityGlyph,
  DELETABLE_LOCAL_SOURCES,
  HubFailureHint,
  TrainIcon,
  TransportConflictDialog,
  type CachedCopyInfo,
  deleteCachedModel,
  deleteLocalModel,
  detectHubCapabilities,
  downloadManager,
  formatBytes,
  formatParamCount,
  classifyUnslothSupport,
  hfApiToken,
  isHiddenModelId,
  jobKeyOf,
  checkCheckpointUpdate,
  INVENTORY_FRESHNESS_WINDOW_MS,
  listGgufVariants,
  listLocalGgufVariants,
  matchesRecommendedBrowse,
  resolveOwnerProviderLogo,
  revealLocalModel,
  useDeviceInventoryStore,
  useDownloadManagerStore,
  useHfTokenStore,
  useHubInfiniteScroll,
  useHubModelSearch,
  servedCheckpoint,
  useOnlineStatus,
  UpdateConfirmDialog,
} from "@/features/hub";
import { selectActiveJob } from "@/features/hub/download-manager";
import {
  getGgufVariantsCacheVersion,
  subscribeGgufVariantsCache,
} from "@/features/hub/inventory/gguf-variants-cache-events";
import {
  useAvatarImageRetry,
  useAvatarImageUrl,
} from "@/features/hub/catalog/owner-avatar";
import {
  checkpointQuantFormat,
  hasMlxCardTag,
  isMlxId,
  localRowIsMlx,
} from "@/features/hub/lib/format-filters";
import {
  hfCacheRepoId,
  isStandaloneGgufPath,
} from "@/features/hub/lib/model-identity";
import { isHuggingFaceOffline } from "@/features/hub/lib/network";
import {
  AUDIO_CATALOG,
  ConnectedModelInfoDialog,
  ConnectedModelSettingsDialog,
  ggufQuantChipLabel,
  type LoraModelOption,
  type ModelConfigFocus,
  ModelConfigPage,
  ModelLoadSettingsAction,
  type ModelOption,
  type ModelPickTarget,
  ModelRowMenu,
  type ModelSelectorChangeMeta,
  type PickerFitStatus,
  fitVerdict,
  artifactForRepoId,
  audioPickIsRoutable,
  audioPipelineTagFor,
  chatGgufFit,
  curatedAudioInventoryTask,
  describeVariantListingError,
  exportVariantLabels,
  ggufVariantPickerLabel,
  isMediaCatalogRepo,
  isOverBudget,
  isRecommendableFormat,
  isServedByMlx,
  loadStampId,
  loadedAt,
  loraOptionLabel,
  macMlxSttRowIsRunnable,
  mediaPageForTask,
  missingExternalModel,
  modelConfigInstanceKey,
  modelConfigTarget,
  modelConfigTargetIsResident,
  modelDisplayName,
  nativeAudioCheckpointIsLoadable,
  paramsFromId,
  pickerOrderedGgufVariants,
  pinCoversId,
  pinDropAnchor,
  searchRowFitsDevice,
  taskForMediaPick,
  useChatPickerInventory,
  useModelLoadTimes,
  usePinnedConnectedModelsStore,
  usePinnedModelsStore,
  usePinnedRowDrag,
  useCheckpointEngineInstalled,
} from "@/features/model-picker";
import {
  isChatGgufTask,
  reconcileGgufPinsAfterDelete,
} from "@/features/model-picker/components/model-selector/reconcile-gguf-pins";
import { connectedModelMarks } from "@/features/model-picker/components/model-selector/connected-model-meta";
import { repinExportedGgufAfterDelete } from "@/features/model-picker/components/model-selector/repin-exported-gguf";
import {
  attachedLoraAdapters,
  loraAdapterLabel,
} from "@/features/model-picker/model-config/lora-adapter-args";
import { isCapableCheckpointQuant } from "@/features/model-picker/components/model-selector/recommended-fit";
import {
  NPU_CATALOG_TAG,
  NPU_TAG_TEXT,
  type NpuModel,
  NpuSetupNotice,
  npuDeleteDescription,
  npuDownloadLabel,
  npuRowTooltip,
  npuSizeLabel,
  refreshNpuModels,
  useNpuCatalog,
  useNpuStatus,
} from "@/features/npu";
import {
  interfaceScaleToZoom,
  useInterfaceScaleStore,
} from "@/features/settings/stores/interface-scale-store";
import { useShortcutLabel } from "@/features/settings/hooks/use-shortcut";
import { useModelPickerSizeStore } from "@/features/settings/stores/model-picker-size-store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useDebouncedValue } from "@/hooks/use-debounced-value";
import { useGpuInfo, useInferenceGpuInfo } from "@/hooks/use-gpu-info";
import { useIsMobile } from "@/hooks/use-mobile";
import { useVramBudgetFraction } from "@/hooks/use-vram-budget-fraction";
import {
  ChevronDownStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { type TranslationKey, translate, useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { Copy01Icon } from "@/lib/copy-icon";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { richText } from "@/lib/rich-text";
import { diffusionRouteSearch } from "@/lib/diffusion-route-search";
import { Folder02Icon, FolderExportIcon } from "@/lib/folder-icons";
import { classifyVariantFitOnCard } from "@/lib/gguf-fit";
import { extractParamLabel } from "@/lib/model-size";
import { scheduleIdleTask } from "@/lib/schedule-idle-task";
import { RefreshGlyph } from "@/lib/refresh-icon";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  BotIcon,
  CancelCircleIcon,
  CloudIcon,
  DashboardCircleIcon,
  Download01Icon,
  FilterMailIcon,
  Flag01Icon,
  FlashIcon,
  InformationCircleIcon,
  Navigation05Icon,
  RemoveCircleIcon,
  Search01Icon,
  Settings01Icon,
  StarIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { ArrowDownIcon, ArrowUpIcon } from "lucide-react";
import {
  type CSSProperties,
  Fragment,
  type InputHTMLAttributes,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type ReactNode,
  type Ref,
  memo,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import {
  WHOLE_CHECKPOINT,
  applyPickerUpdates,
  createPickerUpdates,
  pickerRowUpdates,
  storedUpdates,
} from "./picker-updates";
import { useAnimatedListHeight } from "./animated-height";
import { useComposerModelPickerSource } from "./context";
import { useCustomFolders } from "./custom-folders";
import { useHubRepoSizes } from "./hub-repo-size";
import { EffortSlider } from "./effort-slider";
import { ListScrollbar } from "./list-scrollbar";
import {
  CONNECTED_MODALITY_LABEL,
  CONNECTED_SORT_LABEL,
  CONNECTED_TAB,
  type ConnectedModality,
  type ConnectedSort,
  DEFAULT_PROVIDERS,
  DEVICE_SORT_DESC,
  DEVICE_SORT_LABEL,
  DEVICE_SORT_ORDER,
  DEVICE_TAB,
  type DeviceSort,
  FAVORITES_TAB,
  FORMAT_FILTER_LABEL,
  type FormatFilter,
  type FormatTone,
  type ListSection,
  PICKER_EDGE,
  PICKER_GAP,
  pickerDropOffset,
  pickerMinHeight,
  pickerWidth,
  pickerZoomOut,
  type LoadedCopy,
  type PickerRow,
  RECOMMENDED_TAB,
  SECTION_LABEL,
  canUpdateGgufVariant,
  chooseQuant,
  dedupeRows,
  discoverListsCheckpoints,
  discoverUsesFallback,
  downloadedQuants,
  ejectTargetId,
  filterRows,
  findChosenRow,
  hubSizeIds,
  isChatTask,
  isTestFixtureRepo,
  localSection,
  matchesFormat,
  mergeChanged,
  orderBySection,
  pickerAlignOffset,
  pickerSide,
  expandQuantFavorites,
  favoritePinKey,
  quantUpdateCachePath,
  readBounded,
  repoSection,
  sectionsHaveRows,
  sortConnectedRows,
  sortDeviceRows,
} from "./picker-model";
import { npuMarkOwner, npuNoticeShown, npuPickerRows } from "./npu-rows";
import { useComposerReasoning } from "./use-composer-reasoning";

interface Row extends PickerRow {
  loadedId?: string;
  makerName?: string;
  gguf?: CachedGgufRepo;
  cached?: CachedModelRepo;
  lora?: LoraModelOption;
  hub?: ModelOption;
  npu?: NpuModel;
  loadedQuant?: string | null;
  loadedCopies?: LoadedCopy[];
  partial?: boolean;
  resumable?: boolean;
  favoriteQuant?: string;
  inventoryKey?: string;
  variant?: string;
}

function rowName(row: Row): string {
  return row.variant ? `${row.label} · ${row.variant}` : row.label;
}

function cachedMeta(row: Row): ModelSelectorChangeMeta {
  return {
    source: "hub",
    isLora: false,
    loadId: row.partial ? undefined : (row.cached?.load_id ?? undefined),
    isDownloaded: !row.partial,
    isGguf: false,
    pipelineTag: row.cached?.task ?? null,
  };
}

const EXT_PREFIX = "ext:";
const FP8_NVFP4 = new Set(["fp8", "nvfp4"]);
const QUANT_READ_WORKERS = 6;
const QUANT_READ_CHUNK = 64;
const MAKER_PREFIX = "maker:";
const MAKER_TAB_MIN_MODELS = 3;
const EXPANDED_KEY = "unsloth_composer_picker_expanded";
const TAB_KEY = "unsloth_composer_picker_tab";
const TAB_ORDER_KEY = "unsloth_composer_picker_tab_order";

function readTabOrder(): string[] {
  try {
    const raw = JSON.parse(localStorage.getItem(TAB_ORDER_KEY) ?? "[]");
    return Array.isArray(raw) ? raw.filter((v) => typeof v === "string") : [];
  } catch {
    return [];
  }
}

function readExpanded(): boolean {
  try {
    return localStorage.getItem(EXPANDED_KEY) !== "false";
  } catch {
    return true;
  }
}

function writeExpanded(expanded: boolean): void {
  try {
    localStorage.setItem(EXPANDED_KEY, String(expanded));
  } catch {
    // Storage blocked.
  }
}

const BACKGROUND_SCAN_START_MS = 4000;
const pickerUpdates = createPickerUpdates();
// Cache invalidations can precede the picker's lazy import.
for (const key of pickerUpdates.getSnapshot().answers.keys()) {
  const repoId = key.slice("gguf:".length);
  if (getGgufVariantsCacheVersion(repoId) !== "0:0") {
    pickerUpdates.invalidate(repoId);
  }
}
subscribeGgufVariantsCache(pickerUpdates.invalidate);

const QUANTS_OPEN_KEY = "unsloth_composer_picker_quants_open";
const QUANTS_OPEN_MAX = 200;

function readQuantsOpen(): ReadonlyMap<string, boolean> {
  try {
    const raw = JSON.parse(localStorage.getItem(QUANTS_OPEN_KEY) ?? "{}");
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      return new Map();
    }
    return new Map(
      Object.entries(raw).filter(
        (entry): entry is [string, boolean] => typeof entry[1] === "boolean",
      ),
    );
  } catch {
    return new Map();
  }
}

function writeQuantsOpen(map: ReadonlyMap<string, boolean>): void {
  try {
    const entries = [...map].slice(-QUANTS_OPEN_MAX);
    localStorage.setItem(
      QUANTS_OPEN_KEY,
      JSON.stringify(Object.fromEntries(entries)),
    );
  } catch {
    // Storage blocked.
  }
}

function readTab(): string | null {
  try {
    return localStorage.getItem(TAB_KEY);
  } catch {
    return null;
  }
}

function writeTab(tab: string): void {
  try {
    localStorage.setItem(TAB_KEY, tab);
  } catch {
    // Storage blocked.
  }
}

const HUB_ID = /^([\w.-]+)\/([\w.-]+)$/;
const LOOKS_GGUF = /gguf/i;
// Local paths: an `mlx` folder anywhere on the path counts, besides the shared leaf-name rule.
const MLX_PATH_SEGMENT = /(^|[-_/])mlx([-_/]|$)/i;

function loraFormat(lora: LoraModelOption): FormatTone {
  if (
    lora.isDirectGguf ||
    lora.isGguf ||
    lora.ggufBase ||
    lora.exportType === "gguf" ||
    LOOKS_GGUF.test(lora.id)
  ) {
    return "gguf";
  }
  if (lora.source !== "local" && lora.exportType !== "merged") {
    return "adapter";
  }
  return MLX_PATH_SEGMENT.test(lora.id) ||
    localRowIsMlx({ id: lora.id, display_name: lora.name, source: lora.localSource })
    ? "mlx"
    : "checkpoint";
}

function loraDetail(lora: LoraModelOption): string {
  if (lora.source === "local") {
    return lora.baseModel || "Local";
  }
  if (lora.source === "exported") {
    return "Exported";
  }
  return lora.exportType === "merged" ? "Fine-tuned" : "LoRA";
}

function loraNeedsQuant(lora: LoraModelOption): boolean {
  return (
    !lora.isDirectGguf &&
    !lora.ggufBase &&
    (lora.isGguf === true ||
      lora.exportType === "gguf" ||
      LOOKS_GGUF.test(`${lora.id} ${lora.name}`))
  );
}

function loraMeta(lora: LoraModelOption): ModelSelectorChangeMeta {
  const isLocal = lora.source === "local";
  const isLora =
    !isLocal &&
    !lora.ggufBase &&
    lora.exportType !== "merged" &&
    lora.exportType !== "gguf";
  return {
    source: isLocal
      ? "local"
      : lora.source === "exported"
        ? "exported"
        : "lora",
    isLora,
    isDownloaded: true,
    ...(lora.isStrataPle && { isStrataPle: true }),
    isGguf: lora.isDirectGguf === true || Boolean(lora.ggufBase),
    ...(lora.audioType
      ? {
          pipelineTag: audioPipelineTagFor(lora.audioType, true, isLora),
          audioType: lora.audioType,
        }
      : {}),
  };
}

const LOCAL_PATH = /^(?:[a-zA-Z]:[\\/]|[\\/]|~)/;

/** A resident with no on-disk row; a path load picks as local. */
function residentMeta(row: Row): ModelSelectorChangeMeta {
  return {
    source: LOCAL_PATH.test(row.id) ? "local" : "hub",
    isLora: false,
    isDownloaded: true,
    isGguf: row.format !== "mlx" && Boolean(row.loadedQuant),
    ...(row.loadedQuant ? { ggufVariant: row.loadedQuant } : {}),
  };
}

function quantBytes(variant: GgufVariantDetail): number {
  const bytes = variant.download_size_bytes;
  return typeof bytes === "number" && bytes > 0 ? bytes : variant.size_bytes;
}

function rowSource(row: Row): ModelSelectorChangeMeta["source"] {
  if (row.kind !== "localGguf") {
    return "hub";
  }
  return row.lora?.source === "exported" ? "exported" : "local";
}

function ggufMeta(
  row: Row,
  variant: GgufVariantDetail,
  onDisk: boolean,
  isGguf = true,
  hasVision: boolean | undefined = row.gguf?.has_vision,
): ModelSelectorChangeMeta {
  return {
    source: rowSource(row),
    isLora: false,
    loadId: onDisk ? (row.gguf?.load_id ?? undefined) : undefined,
    ggufVariant: variant.quant,
    ggufFilename: variant.filename,
    ...(variant.is_strata_ple && { isStrataPle: true }),
    isDownloaded: onDisk,
    expectedBytes: quantBytes(variant),
    isGguf,
    // Only a known text-only verdict: Chat warns that earlier images may be ignored.
    isVision: hasVision === false ? false : undefined,
    pipelineTag: row.gguf?.task ?? null,
  };
}

interface QuantTarget {
  id: string;
  localPath: string | null;
  local: boolean;
  remote: boolean;
  /** Skip the cache-first listing: for a repo with a quant on disk it lists only that one. */
  everyQuant?: boolean;
}

function quantTarget(row: Row): QuantTarget | null {
  if (row.kind === "gguf" && row.gguf) {
    return {
      id: row.id,
      localPath: row.gguf.load_id || row.gguf.cache_path || null,
      local: false,
      // A partial repo has no clean quant on disk: list them all, so its own can resume.
      remote: row.partial === true,
    };
  }
  if (row.kind === "localGguf") {
    return { id: row.id, localPath: null, local: true, remote: false };
  }
  // MLX precision folders load only with their variant named, downloaded or not.
  if (row.kind === "hub" && (row.hub?.isGguf || row.format === "mlx")) {
    return { id: row.id, localPath: null, local: false, remote: true };
  }
  if (row.kind === "cached" && row.format === "mlx") {
    return {
      id: row.id,
      localPath: null,
      local: false,
      remote: true,
      everyQuant: true,
    };
  }
  return null;
}

interface QuantRead {
  /** The refresh of the row's list that this read belongs to. */
  list: unknown;
  local: boolean;
  at: number;
  failed: boolean;
}

/** A row's key, quants and interrupted downloads; null where the read failed. */
type DiskQuantsRead = readonly [
  string,
  GgufVariantDetail[] | null,
  GgufVariantDetail[] | null,
];

interface RowQuants {
  quants: GgufVariantDetail[];
  /** Interrupted downloads: not loadable, but resumable and deletable. */
  partials: GgufVariantDetail[];
  defaultVariant: string | null;
  mlx: boolean;
  hasVision: boolean | undefined;
}

async function rowQuants(
  target: QuantTarget,
  signal?: AbortSignal,
): Promise<RowQuants> {
  // The user's token, as search sends it: a gated or private repo lists nothing anonymously.
  const token = useHfTokenStore.getState().token || undefined;
  const res = await listGgufVariants(target.id, token, {
    localOnly: !target.remote,
    preferLocalCache: target.remote && !target.everyQuant,
    localPath: target.localPath,
    includeCacheLocations: true,
    signal,
  });
  return parseQuants(target, res);
}

function parseQuants(
  target: QuantTarget,
  res: Awaited<ReturnType<typeof listGgufVariants>>,
): RowQuants {
  // A partial quant cannot load, but a download offer must keep it so the download resumes.
  const listed = Array.isArray(res?.variants) ? res.variants : [];
  const variants = listed.filter((v) => target.remote || v.partial !== true);
  return {
    partials: listed.filter((v) => v.partial === true),
    quants:
      target.remote || target.local ? variants : downloadedQuants(variants),
    defaultVariant:
      typeof res?.default_variant === "string" && res.default_variant
        ? res.default_variant
        : null,
    mlx: res?.variant_format === "mlx",
    hasVision:
      typeof res?.has_vision === "boolean" ? res.has_vision : undefined,
  };
}

async function scanRowUpdates(
  row: Row,
  live: () => boolean,
  {
    background,
    onReadStart,
    cached,
  }: {
    background?: boolean;
    onReadStart?: () => void;
    /** The row's cached copy, which a Discover row does not carry: the root check judges it. */
    cached?: CachedModelRepo;
  } = {},
): Promise<void> {
  const target = quantTarget(row);
  const canRead = () =>
    live() && !isHuggingFaceOffline() && !modelDownloading(row.id);
  if (!target || !canRead()) {
    return;
  }
  await pickerUpdates.readSerial(
    () => {
      if (!canRead()) {
        return;
      }
      const finish = pickerUpdates.beginScan(row.id);
      if (!finish) {
        return;
      }
      onReadStart?.();
      return rowQuants({ ...target, remote: true, everyQuant: true }).then(
        async ({ quants, mlx }) => {
          // Root weights are judged beside any downloaded folders; a folder-only copy has none.
          if (!onDeviceMlx(row) || cached?.capabilities?.requires_variant) {
            return finish(quants);
          }
          const folders = mlx ? quants : [];
          const whole = await wholeCheckpointUpdate(row.id, cached?.load_id ?? undefined);
          if (whole) {
            return finish([...folders, whole]);
          }
          return folders.some((v) => v.downloaded)
            ? finish(folders, true)
            : finish();
        },
        () => finish(),
      );
    },
    background,
  );
}

/** A downloaded MLX repo: one whole checkpoint, or precision folders listed like quants. */
function isCachedMlx(row: Row): boolean {
  return row.kind === "cached" && row.format === "mlx";
}

/** A downloaded MLX repo, as its cached row or as an on-device Discover or search row. */
function onDeviceMlx(row: Row): boolean {
  return (
    isCachedMlx(row) ||
    (row.kind === "hub" && row.onDevice === true && row.format === "mlx")
  );
}

/** Null when the check fails, so a failure is not stored as "no update". */
async function wholeCheckpointUpdate(repoId: string, loadId?: string) {
  const update_available = await checkCheckpointUpdate(
    repoId,
    useHfTokenStore.getState().token || undefined,
    loadId,
  ).catch(() => null);
  return update_available === null
    ? null
    : { quant: WHOLE_CHECKPOINT, downloaded: true, update_available };
}

function modelDownloading(repoId: string): boolean {
  return Boolean(
    selectActiveJob(useDownloadManagerStore.getState(), "model", repoId),
  );
}

function hubParts(
  id: string | undefined,
): { owner: string; name: string } | null {
  const match = id?.trim().match(HUB_ID);
  return match ? { owner: match[1], name: match[2] } : null;
}

type Maker = NonNullable<ReturnType<typeof resolveOwnerProviderLogo>>;

function rowHubParts(
  row?: Pick<Row, "kind"> & { id?: string; lora?: LoraModelOption },
) {
  if (!row || row.kind === "external") {
    return null;
  }
  // A cache snapshot path names its repo, so the logo shows before rows load.
  return (
    hubParts(row.id) ??
    hubParts(row.lora?.baseModel) ??
    hubParts(row.id ? (hfCacheRepoId(row.id) ?? undefined) : undefined)
  );
}

function rowMaker(
  row?: Pick<Row, "kind"> & { id?: string; lora?: LoraModelOption },
): Maker | null {
  const parts = rowHubParts(row);
  return parts ? resolveOwnerProviderLogo(parts.owner, parts.name) : null;
}

// Logo files pad their art differently: scale each so its drawn part fills the box.
interface LogoFitResult {
  transform: string;
  tile: boolean;
}
const LOGO_FIT = new Map<string, LogoFitResult>();
const FIT_PX = 64;
const TILE_ALPHA = 200;

function useLogoFit(src: string): LogoFitResult | undefined {
  const [fit, setFit] = useState(() => LOGO_FIT.get(src));
  useEffect(() => {
    if (LOGO_FIT.has(src)) {
      setFit(LOGO_FIT.get(src));
      return;
    }
    let live = true;
    const image = new Image();
    image.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = FIT_PX;
      canvas.height = FIT_PX;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) {
        return;
      }
      const k =
        FIT_PX / Math.max(image.naturalWidth || 1, image.naturalHeight || 1);
      const w = (image.naturalWidth || FIT_PX) * k;
      const h = (image.naturalHeight || FIT_PX) * k;
      ctx.drawImage(image, (FIT_PX - w) / 2, (FIT_PX - h) / 2, w, h);
      const { data } = ctx.getImageData(0, 0, FIT_PX, FIT_PX);
      // 1px in from each corner, past the antialiasing.
      const x0 = Math.ceil((FIT_PX - w) / 2) + 1;
      const y0 = Math.ceil((FIT_PX - h) / 2) + 1;
      const x1 = Math.floor((FIT_PX + w) / 2) - 2;
      const y1 = Math.floor((FIT_PX + h) / 2) - 2;
      const tile =
        Math.abs(w - h) <= FIT_PX * 0.1 &&
        [
          [x0, y0],
          [x1, y0],
          [x0, y1],
          [x1, y1],
        ].every(([x, y]) => data[(y * FIT_PX + x) * 4 + 3] >= TILE_ALPHA);
      let left = FIT_PX;
      let right = -1;
      let top = FIT_PX;
      let bottom = -1;
      for (let y = 0; y < FIT_PX; y++) {
        for (let x = 0; x < FIT_PX; x++) {
          if (data[(y * FIT_PX + x) * 4 + 3] > 24) {
            left = Math.min(left, x);
            right = Math.max(right, x);
            top = Math.min(top, y);
            bottom = Math.max(bottom, y);
          }
        }
      }
      let transform = "";
      if (!tile && right >= left) {
        const scale = Math.min(
          1.4,
          FIT_PX / Math.max(right - left + 1, bottom - top + 1),
        );
        const dx = FIT_PX / 2 - (left + right + 1) / 2;
        const dy = FIT_PX / 2 - (top + bottom + 1) / 2;
        if (scale > 1.03 || Math.abs(dx) > 1 || Math.abs(dy) > 1) {
          transform = `scale(${scale.toFixed(3)}) translate(${((dx / FIT_PX) * 100).toFixed(1)}%, ${((dy / FIT_PX) * 100).toFixed(1)}%)`;
        }
      }
      const result = { transform, tile };
      LOGO_FIT.set(src, result);
      if (live) {
        setFit(result);
      }
    };
    image.src = src;
    return () => {
      live = false;
    };
  }, [src]);
  return fit;
}

// Fitted marks still differ in weight: spiky ones scale to the solid marks' ink coverage (4x measure).
const OPTICAL_SCALE: Readonly<Record<string, number>> = {
  qwen: 1.05,
  anthropic: 1.06,
};

// ~IQ1_M, the smallest quant Unsloth uploads.
const SMALLEST_QUANT_BYTES_PER_PARAM = 0.3;

function opticalStyle(id: string | undefined): CSSProperties | undefined {
  const k = id ? OPTICAL_SCALE[id] : undefined;
  return k ? { scale: String(k) } : undefined;
}

function providerLogo(
  providerType: string,
  name?: string,
  providerId?: string,
): ReactNode {
  return (
    <span className="flex shrink-0" style={opticalStyle(providerType)}>
      <ApiProviderLogo
        providerType={providerType}
        name={name}
        providerId={providerId}
        className="size-[calc(15px*var(--ui-space-scale,1))]"
      />
    </span>
  );
}

function MakerMark({
  provider,
  className,
}: { provider: Maker; className: string }) {
  const base = import.meta.env.BASE_URL;
  const src =
    provider.treatment === "original" && provider.id === "google"
      ? `${base}provider-logos/google-g.svg`
      : `${base}${provider.logoPath.slice(1)}`;
  const fit = useLogoFit(src);
  const mono = useChatRuntimeStore((s) => s.pickerMonochromeIcons);
  const k = OPTICAL_SCALE[provider.id];
  const transform =
    (k ? `scale(${k}) ${fit?.transform ?? ""}` : fit?.transform)?.trim() ||
    undefined;
  const tile = fit?.tile === true;
  if (provider.treatment !== "original" || mono) {
    const url = `url(${src})`;
    return (
      <span
        aria-hidden={true}
        className={cn(className, "bg-current", tile && "rounded-full")}
        style={{
          maskImage: url,
          WebkitMaskImage: url,
          maskSize: "contain",
          WebkitMaskSize: "contain",
          maskRepeat: "no-repeat",
          WebkitMaskRepeat: "no-repeat",
          maskPosition: "center",
          WebkitMaskPosition: "center",
          transform,
        }}
      />
    );
  }
  return (
    <img
      src={src}
      alt=""
      aria-hidden={true}
      className={cn(
        className,
        tile ? "rounded-full object-cover" : "object-contain",
      )}
      style={{ transform }}
    />
  );
}

type RowMarkRow = Pick<Row, "kind" | "providerType" | "providerName"> & {
  id?: string;
  label?: string;
  lora?: LoraModelOption;
  npu?: Pick<NpuModel, "hf_repo">;
};

function OwnerImageMark({
  owner,
  repoName,
  name,
  remote = true,
}: {
  owner: string;
  repoName?: string;
  name?: string;
  remote?: boolean;
}) {
  const src = useAvatarImageUrl(owner, repoName, remote);
  const image = useAvatarImageRetry(src);
  if (!src || !image.show) {
    return (
      <ApiProviderLogo
        providerType={null}
        name={name ?? owner}
        className="-m-[calc(1px*var(--ui-space-scale,1))] size-[calc(16px*var(--ui-space-scale,1))] shrink-0"
      />
    );
  }
  return (
    <img
      src={src}
      alt=""
      aria-hidden={true}
      decoding="async"
      onLoad={image.onLoad}
      onError={image.onError}
      className="size-[calc(14px*var(--ui-space-scale,1))] shrink-0 rounded-[3px] object-cover"
    />
  );
}

function rowMarkName(row?: RowMarkRow): string | undefined {
  const name = row?.label ?? row?.lora?.name ?? row?.id?.split(/[\\/]/).pop();
  return name?.trim() || undefined;
}

function hasRowMark(row?: RowMarkRow): boolean {
  if (npuMarkOwner(row)) return true;
  return row?.kind === "external"
    ? Boolean(row.providerType)
    : rowMaker(row) !== null || rowMarkName(row) !== undefined;
}

export function LoadedModelMark({
  modelId,
  label,
  fallback,
}: { modelId: string; label: string; fallback: ReactNode }) {
  const row: RowMarkRow = { kind: "loaded", id: modelId, label };
  return hasRowMark(row) ? <RowMark row={row} /> : fallback;
}

export function RecordedModelMark({
  modelId,
  label,
  providerType,
  providerName,
}: { modelId: string; label: string; providerType?: string; providerName?: string }) {
  return (
    <RowMark
      row={
        isExternalModelId(modelId)
          ? { kind: "external", id: modelId, providerType, providerName }
          : { kind: "loaded", id: modelId, label }
      }
    />
  );
}

function RowMark({ row }: { row?: RowMarkRow }) {
  const size = "size-[calc(14px*var(--ui-space-scale,1))] shrink-0";
  const parts = rowHubParts(row);
  const provider = parts
    ? resolveOwnerProviderLogo(parts.owner, parts.name)
    : null;
  if (provider) {
    return <MakerMark provider={provider} className={size} />;
  }
  const npuOwner = npuMarkOwner(row);
  if (npuOwner) {
    return <OwnerImageMark owner={npuOwner} name={rowMarkName(row)} />;
  }
  if (row?.kind === "external" && row.providerType) {
    return (
      <span className="flex shrink-0" style={opticalStyle(row.providerType)}>
        <ApiProviderLogo
          providerType={row.providerType}
          name={row.providerName}
          providerId={parseExternalModelId(row.id)?.providerId}
          className={size}
        />
      </span>
    );
  }
  const name = row?.kind === "external" ? undefined : rowMarkName(row);
  if (parts?.owner) {
    return (
      <OwnerImageMark
        owner={parts.owner}
        repoName={parts.name}
        name={name ?? parts.name}
        // Discover search rows list any owner on HF: cached logos only, like the Hub.
        remote={row?.kind !== "hub"}
      />
    );
  }
  // 2px over the slot: a solid disc reads smaller than the logos.
  return name ? (
    <ApiProviderLogo
      providerType={null}
      name={name}
      className="-m-[calc(1px*var(--ui-space-scale,1))] size-[calc(16px*var(--ui-space-scale,1))] shrink-0"
    />
  ) : null;
}

interface SourceTab {
  value: string;
  label: string;
  icon: ReactNode;
  /** A coloured logo: faded, not greyed, while not shown. */
  brand?: boolean;
  /** Maker and connection tabs: draggable, past the pinned four. */
  movable?: boolean;
  logo?: string;
  /** A connection whose logo another tab also wears. */
  cloudBadge?: boolean;
}

function TabButton({
  tab,
  shown,
  onSelect,
  dragging,
  onDragTab,
  drop,
  onDropTarget,
  onDropTab,
}: {
  tab: SourceTab;
  shown: boolean;
  onSelect: () => void;
  dragging: string | null;
  onDragTab: (value: string | null) => void;
  drop: TabDrop | null;
  onDropTarget: (drop: TabDrop | null) => void;
  onDropTab: (from: string, to: TabDrop) => void;
}) {
  const accepts = Boolean(tab.movable && dragging && dragging !== tab.value);
  const edge = drop?.value === tab.value ? drop.edge : null;
  return (
    <Hint label={tab.label}>
      <button
        type="button"
        role="tab"
        aria-selected={shown}
        aria-label={tab.label}
        onClick={onSelect}
        draggable={tab.movable}
        onDragStart={(event) => {
          event.dataTransfer.effectAllowed = "move";
          event.dataTransfer.setData("text/plain", tab.value);
          onDragTab(tab.value);
        }}
        onDragEnd={() => {
          onDragTab(null);
          onDropTarget(null);
        }}
        onDragOver={(event) => {
          if (!accepts) {
            return;
          }
          event.preventDefault();
          event.dataTransfer.dropEffect = "move";
          const box = event.currentTarget.getBoundingClientRect();
          onDropTarget({
            value: tab.value,
            edge: event.clientX < box.left + box.width / 2 ? "before" : "after",
          });
        }}
        onDragLeave={() => {
          if (edge) {
            onDropTarget(null);
          }
        }}
        onDrop={(event) => {
          if (accepts && dragging && edge) {
            event.preventDefault();
            onDropTab(dragging, { value: tab.value, edge });
          }
          onDragTab(null);
          onDropTarget(null);
        }}
        className={cn(
          // Sized to the icon: outline glyphs run narrower than logos, so fixed boxes spaced them unevenly.
          "group/tab relative grid h-[calc(32px*var(--ui-space-scale,1))] shrink-0 place-items-center px-[calc(7.5px*var(--ui-space-scale,1))] transition-colors hover:text-foreground",
          shown ? "text-foreground" : "text-muted-foreground",
          dragging === tab.value && "opacity-40",
          edge && TAB_DROP_CUE[edge],
        )}
      >
        {tab.brand ? (
          <span
            className={cn(
              "grid place-items-center transition-opacity",
              !shown && "opacity-55 group-hover/tab:opacity-100",
            )}
          >
            {tab.icon}
            {tab.cloudBadge ? (
              <HugeiconsIcon
                icon={CloudIcon}
                strokeWidth={1.5}
                className="absolute right-[calc(3.25px*var(--ui-space-scale,1))] bottom-[calc(6px*var(--ui-space-scale,1))] size-[calc(10px*var(--ui-space-scale,1))] text-muted-foreground [&_path]:fill-popover dark:[&_path]:fill-card"
              />
            ) : null}
          </span>
        ) : (
          tab.icon
        )}
        <span
          aria-hidden={true}
          className={cn(
            "composer-tab-line absolute bottom-[calc(2px*var(--ui-space-scale,1))] left-1/2 h-[calc(2px*var(--ui-space-scale,1))] w-[calc(16px*var(--ui-space-scale,1))] -translate-x-1/2 rounded-full transition-opacity duration-150",
            shown ? "opacity-100" : "opacity-0",
          )}
        />
      </button>
    </Hint>
  );
}

function FitBadge({
  status,
  revealOnHover = false,
  compact = false,
  unifiedPool = false,
}: {
  status: PickerFitStatus | null | undefined;
  unifiedPool?: boolean;
  revealOnHover?: boolean;
  compact?: boolean;
}) {
  const t = useT();
  const verdict = status ? fitVerdict(status, unifiedPool) : null;
  if (!verdict) {
    return null;
  }
  return (
    <Tooltip delayDuration={0} disableHoverableContent={true}>
      <TooltipTrigger asChild={true}>
        <span
          role="img"
          aria-label={t(verdict.labelKey)}
          className={cn(
            "grid shrink-0 place-items-center",
            compact
              ? "size-[calc(12px*var(--ui-space-scale,1))]"
              : "size-[calc(20px*var(--ui-space-scale,1))]",
            verdict.tone,
            revealOnHover &&
              "opacity-0 transition-opacity group-hover/row:opacity-100 group-data-[active=true]/row:opacity-100",
          )}
        >
          <HugeiconsIcon
            icon={InformationCircleIcon}
            strokeWidth={1.8}
            className="size-[calc(12px*var(--ui-space-scale,1))]"
          />
        </span>
      </TooltipTrigger>
      <TooltipContent side="top" className="tooltip-compact">
        {t(verdict.hintKey)}
      </TooltipContent>
    </Tooltip>
  );
}

// The hover circle is drawn apart from the hit box, so the narrow ⋮ box keeps even glyph gaps.
const ACTION =
  "relative flex h-[calc(20px*var(--ui-space-scale,1))] shrink-0 items-center justify-center rounded-none text-muted-foreground transition-colors hover:bg-transparent hover:text-foreground dark:hover:bg-transparent before:pointer-events-none before:absolute before:top-1/2 before:left-1/2 before:size-[calc(20px*var(--ui-space-scale,1))] before:-translate-x-1/2 before:-translate-y-1/2 before:rounded-full before:transition-colors before:content-[''] hover:before:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] dark:hover:before:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] data-[state=open]:before:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] dark:data-[state=open]:before:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] [&>svg]:relative";
const ACTION_ROUND = `${ACTION} w-[calc(20px*var(--ui-space-scale,1))]`;
const FAVORITE_STAR =
  "text-[rgb(0_0_0_/_0.42)] hover:text-[rgb(0_0_0_/_0.62)] dark:text-[rgb(255_255_255_/_0.5)] dark:hover:text-[rgb(255_255_255_/_0.72)]";
// Lifts the ⋮ ink 0.3px so the hover circle centres on it.
const ACTION_DOTS = `${ACTION} w-[calc(15px*var(--ui-space-scale,1))] [&>svg]:-translate-y-[0.3px]`;
// An invisible button still takes a tap: show the ⋮ and drop what its menu holds.
const TOUCH_DOTS = "max-md:size-8 max-md:opacity-100";
const TOUCH_IN_MENU = "max-md:hidden";
const TOUCH_ACTION = "max-md:size-8";
const FAVORITE_DROP_CUE_BASE =
  "before:pointer-events-none before:absolute before:inset-x-2 before:z-10 before:h-0 before:border-t-[1.5px] before:border-primary before:content-['']";
const FAVORITE_DROP_CUE = {
  top: `${FAVORITE_DROP_CUE_BASE} before:top-0`,
  bottom: `${FAVORITE_DROP_CUE_BASE} before:bottom-0`,
} as const;
// The favorites' drop line, stood upright between tabs.
const TAB_DROP_CUE_BASE =
  "before:pointer-events-none before:absolute before:inset-y-[calc(6px*var(--ui-space-scale,1))] before:z-10 before:w-0 before:border-l-[1.5px] before:border-primary before:content-['']";
const TAB_DROP_CUE = {
  before: `${TAB_DROP_CUE_BASE} before:left-0`,
  after: `${TAB_DROP_CUE_BASE} before:right-0`,
} as const;
type TabDrop = { value: string; edge: keyof typeof TAB_DROP_CUE };

const CURRENT_ROW_BG =
  "bg-[color-mix(in_oklab,var(--sidebar-accent),black_2.5%)] hover:bg-[color-mix(in_oklab,var(--sidebar-accent),black_2.5%)] dark:bg-[color-mix(in_oklab,var(--sidebar-accent),white_5%)] dark:hover:bg-[color-mix(in_oklab,var(--sidebar-accent),white_5%)]";

const DIM_CLASS =
  "opacity-55 transition-opacity group-hover/row:opacity-100 dark:opacity-50";

// FastFlowLM's NPU2 builds and Export page conversions are all Q4NX files.
const NPU_QUANT = "Q4NX";

function QuantPill({ quant, gguf }: { quant: string; gguf?: boolean }) {
  return (
    <span
      title={quant}
      className="inline-flex h-[calc(18px*var(--ui-space-scale,1))] max-w-[calc(100px*var(--ui-space-scale,1))] shrink-0 items-center overflow-hidden rounded-full bg-[rgb(0_0_0_/_calc(0.06*var(--contrast-wash-gain,1)))] px-1.5 font-mono text-ui-9 text-muted-foreground dark:bg-muted"
    >
      <span className="cap-centered min-w-0 truncate">
        {gguf ? ggufQuantChipLabel(quant) : quant}
      </span>
    </span>
  );
}

function ParamChip({ label }: { label: string }) {
  return (
    <span
      className={cn(
        "inline-flex h-[calc(18px*var(--ui-space-scale,1))] shrink-0 items-center whitespace-nowrap rounded-md border border-[rgb(0_0_0_/_0.16)] px-1.5 text-ui-10 dark:border-[rgb(255_255_255_/_0.2)] font-medium text-muted-foreground",
        label.includes(".") ? "tracking-[-0.02em]" : "tracking-[0.02em]",
      )}
    >
      {label}
    </span>
  );
}

const JUMP_LABEL: Partial<Record<ListSection, TranslationKey>> = {
  other: "composerModelPicker.jump.other",
  exported: "composerModelPicker.jump.exported",
  fineTuned: "composerModelPicker.jump.fineTuned",
  custom: "composerModelPicker.jump.custom",
};

function tagPress(onPress: () => void) {
  return {
    role: "button" as const,
    tabIndex: 0,
    onClick: (event: ReactMouseEvent) => {
      event.stopPropagation();
      onPress();
    },
    onKeyDown: (event: ReactKeyboardEvent) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        event.stopPropagation();
        onPress();
      }
    },
  };
}

function AmberTag({
  label,
  hint,
  onPress,
}: {
  label: string;
  hint: string;
  onPress?: () => void;
}) {
  return (
    <Hint label={hint}>
      <span
        className={cn(
          "shrink-0 text-ui-11 font-medium text-amber-700 dark:text-amber-300",
          onPress && "cursor-pointer underline-offset-2 hover:underline",
        )}
        {...(onPress ? tagPress(onPress) : {})}
      >
        {label}
      </span>
    </Hint>
  );
}

const STATUS_TONE = {
  loaded:
    "bg-[color-mix(in_srgb,var(--status-success)_16%,transparent)] text-status-success",
  green:
    "bg-emerald-500/10 text-emerald-700 dark:bg-emerald-400/15 dark:text-emerald-300",
  amber:
    "bg-amber-500/12 text-amber-800 dark:bg-amber-400/15 dark:text-amber-300",
  accent: "bg-primary/10 text-primary dark:bg-primary/15",
} as const;

function StatusTag({
  tone,
  label,
  hint,
  lead,
  onPress,
}: {
  tone: keyof typeof STATUS_TONE;
  label: string;
  hint?: string;
  lead?: ReactNode;
  onPress?: () => void;
}) {
  const tag = (
    <span
      className={cn(
        "inline-flex h-[calc(16px*var(--ui-space-scale,1))] shrink-0 items-center gap-1 rounded-full px-[calc(7px*var(--ui-space-scale,1))] font-sans text-ui-10 font-medium leading-none",
        STATUS_TONE[tone],
        onPress && "cursor-pointer hover:brightness-125",
      )}
      {...(onPress ? tagPress(onPress) : {})}
    >
      {lead}
      {label}
    </span>
  );
  return hint ? <Hint label={hint}>{tag}</Hint> : tag;
}

function QuantStatus({
  variant,
  loaded,
  recommended,
  onDevice,
  onUpdate,
}: {
  variant: GgufVariantDetail;
  loaded: boolean;
  recommended: boolean;
  /** Off Discover every quant is on disk, and a dot marks the loaded one. */
  onDevice: boolean;
  onUpdate?: () => void;
}) {
  const t = useT();
  const tags: ReactNode[] = [];
  const update = (loaded || variant.downloaded) && variant.update_available;
  const wideOnly = (tag: ReactNode) =>
    update ? (
      <span key="state" className="contents max-md:hidden">
        {tag}
      </span>
    ) : (
      tag
    );
  if (onDevice && loaded) {
    tags.push(
      <Hint key="loaded" label={t("composerModelPicker.status.loaded")}>
        <span className="grid size-[calc(14px*var(--ui-space-scale,1))] shrink-0 place-items-center">
          <span className="size-[calc(6px*var(--ui-space-scale,1))] rounded-full bg-status-success" />
        </span>
      </Hint>,
    );
  } else if (onDevice && variant.downloaded) {
    // No tag: everything here is downloaded.
  } else if (loaded) {
    tags.push(
      wideOnly(
        <StatusTag
          key="loaded"
          tone="loaded"
          label={t("composerModelPicker.status.loaded")}
          lead={
            <span className="size-[calc(5px*var(--ui-space-scale,1))] rounded-full bg-current" />
          }
        />,
      ),
    );
    if (update) {
      tags.push(
        <span key="loaded-dot" className="contents md:hidden">
          <LoadedDot />
        </span>,
      );
    }
  } else if (variant.downloaded) {
    tags.push(
      wideOnly(<StatusTag key="downloaded" tone="green" label={t("composerModelPicker.status.downloaded")} />),
    );
  } else if (variant.partial === true) {
    tags.push(
      <StatusTag
        key="partial"
        tone="amber"
        label={t("composerModelPicker.status.partial")}
        hint={t(PARTIAL_HINT.variant)}
      />,
    );
  } else if (recommended) {
    tags.push(
      <StatusTag key="recommended" tone="accent" label={t("composerModelPicker.status.recommended")} />,
    );
  }
  if (update) {
    tags.push(
      <StatusTag
        key="update"
        tone="amber"
        label={t("composerModelPicker.status.update")}
        hint={t(onUpdate ? UPDATE_PRESS_HINT : UPDATE_HINT)}
        onPress={onUpdate}
      />,
    );
  }
  return tags.length > 0 ? <>{tags}</> : null;
}

const PARTIAL_HINT: Record<"resumable" | "restart" | "variant", TranslationKey> = {
  resumable: "composerModelPicker.hints.partialResumable",
  restart: "composerModelPicker.hints.partialRestart",
  variant: "composerModelPicker.hints.partialVariant",
};
const UPDATE_HINT: TranslationKey = "composerModelPicker.hints.updateMenu";
const UPDATE_PRESS_HINT: TranslationKey = "composerModelPicker.hints.updatePress";

function Hint({
  label,
  side = "top",
  children,
}: {
  label: string;
  side?: "top" | "left";
  children: ReactNode;
}) {
  return (
    <Tooltip delayDuration={0} disableHoverableContent={true}>
      <TooltipTrigger asChild={true}>{children}</TooltipTrigger>
      <TooltipContent side={side} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

function LoadedDot({ label: labelProp }: { label?: string }) {
  const t = useT();
  const label = labelProp ?? t("composerModelPicker.status.loaded");
  return (
    <Hint label={label}>
      <span
        role="img"
        aria-label={label}
        className="-mx-0.5 grid size-[calc(18px*var(--ui-space-scale,1))] shrink-0 place-items-center"
      >
        <span className="size-[calc(6px*var(--ui-space-scale,1))] rounded-full bg-status-success" />
      </span>
    </Hint>
  );
}

function SwitchRow({
  label,
  checked,
  disabled,
  hint,
  onChange,
}: {
  label: string;
  checked: boolean;
  disabled?: boolean;
  hint?: string;
  onChange: (next: boolean) => void;
}) {
  const id = useId();
  return (
    <div className="flex h-[calc(32px*var(--ui-space-scale,1))] items-center gap-2 rounded-full px-3 max-md:h-10 text-ui-14 transition-colors hover:bg-sidebar-accent">
      <label
        htmlFor={id}
        className="flex flex-1 cursor-pointer items-center gap-2 self-stretch"
      >
        {label}
        {hint ? (
          <span className="text-ui-12 text-muted-foreground">{hint}</span>
        ) : null}
      </label>
      <Switch
        id={id}
        size="sm"
        checked={checked}
        disabled={disabled}
        onCheckedChange={onChange}
      />
    </div>
  );
}

const MENU_ITEM =
  "min-h-0 gap-2 rounded-[calc(8px*var(--ui-space-scale,1))] py-[calc(5px*var(--ui-space-scale,1))] pr-8 pl-2.5 text-ui-12 [&_[data-slot=dropdown-menu-radio-item-indicator]]:right-2.5 [&_[data-slot=dropdown-menu-radio-item-indicator]_svg]:size-3.5";
const MENU_LABEL =
  "px-2.5 pt-[calc(6px*var(--ui-space-scale,1))] pb-[calc(3px*var(--ui-space-scale,1))] text-ui-10";
const MEDIA_TAG: Record<
  NonNullable<Row["media"]>,
  { label: TranslationKey; hint: TranslationKey }
> = {
  audio: { label: "composerModelPicker.media.audio", hint: "composerModelPicker.media.audioHint" },
  images: { label: "composerModelPicker.media.images", hint: "composerModelPicker.media.imagesHint" },
  video: { label: "composerModelPicker.media.video", hint: "composerModelPicker.media.videoHint" },
};
const FORMAT_DOT: Partial<Record<FormatFilter, string>> = {
  gguf: "bg-format-gguf",
  mlx: "bg-format-mlx",
  safetensors: "bg-format-checkpoint",
  npu: "bg-format-npu",
};

// Modalities in, then out, then what the model does; Multilingual and Conversational are not modalities.
const CAPABILITY_ORDER: readonly Capability["key"][] = [
  "vision",
  "audio",
  "reasoning",
  "tools",
  "code",
  "diffusion",
  "embedding",
];
const SHOWN_CAPABILITIES: ReadonlySet<Capability["key"]> = new Set(
  CAPABILITY_ORDER,
);

const FORMAT_NAME: Record<FormatTone, TranslationKey> = {
  gguf: "composerModelPicker.formats.gguf",
  mlx: "composerModelPicker.formats.mlx",
  checkpoint: "composerModelPicker.formats.safetensors",
  adapter: "composerModelPicker.formats.loraAdapter",
};

const CAPABILITY_TEXT: Partial<Record<Capability["key"], TranslationKey>> = {
  vision: "composerModelPicker.capabilities.vision",
  audio: "composerModelPicker.capabilities.audio",
  reasoning: "composerModelPicker.capabilities.reasoning",
  tools: "composerModelPicker.capabilities.tools",
  code: "composerModelPicker.capabilities.code",
  conversational: "composerModelPicker.capabilities.conversational",
  embedding: "composerModelPicker.capabilities.embedding",
  multilingual: "composerModelPicker.capabilities.multilingual",
};

function capabilityText(c: Capability): string {
  if (c.key === "diffusion") {
    return translate(
      c.label === "Video gen"
        ? "composerModelPicker.capabilities.videoGen"
        : "composerModelPicker.capabilities.imageGen",
    );
  }
  const key = CAPABILITY_TEXT[c.key];
  return key ? translate(key) : c.label;
}


function ModelFacts({ facts }: { facts: readonly [string, ReactNode][] }) {
  return (
    <dl className="flex flex-col gap-1 px-2.5 pt-1.5 pb-2 text-ui-12">
      {facts.map(([label, value]) => (
        <div key={label} className="flex items-baseline justify-between gap-3">
          <dt className="shrink-0 text-muted-foreground">{label}</dt>
          <dd className="flex min-w-0 flex-wrap justify-end gap-x-2.5 gap-y-1 text-right text-foreground">
            {typeof value === "string" ? (
              <span className="min-w-0 truncate">{value}</span>
            ) : (
              value
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}

// Scaled to the Vision eye's visual weight (sqrt of ink width x height, 16.7 of 24).
const GLYPH_SCALE: Partial<Record<Capability["key"], string>> = {
  conversational: "scale-[0.86]",
  audio: "scale-[0.95]",
  tools: "scale-[0.88]",
  embedding: "scale-[0.88]",
  diffusion: "scale-[0.88]",
  multilingual: "scale-[0.91]",
  reasoning: "scale-[0.86]",
};
function glyphScale(key: Capability["key"], label: string): string | undefined {
  return key === "diffusion" && label === "Video gen"
    ? "scale-[0.88]"
    : GLYPH_SCALE[key];
}

/** What a row's model does, by the backend's flags first and the repo's tags and name after. */
function rowCapabilities(
  row: Row,
  known: ChatModelSummary | undefined,
  hit?: { tags?: string[]; pipelineTag?: string | null },
): Capability[] {
  const task =
    row.gguf?.task ?? row.cached?.task ?? hit?.pipelineTag ?? undefined;
  const id = row.lora?.baseModel ? `${row.lora.baseModel} ${row.id}` : row.id;
  // The backend's own flags (projector, audio and video towers) beat the name, which only guesses.
  const vision =
    row.npu?.supports_vision ??
    row.gguf?.has_vision ??
    (known?.isVision ? true : undefined);
  const found = detectHubCapabilities(
    // The backend sends null for a cached repo without tags.
    hit?.tags ?? row.cached?.tags ?? undefined,
    task,
    id,
  ).filter(
    (c) =>
      SHOWN_CAPABILITIES.has(c.key) &&
      !(c.key === "vision" && vision === false),
  );
  const has = (key: Capability["key"]) => found.some((c) => c.key === key);
  if (vision === true && !has("vision")) {
    found.push({ key: "vision", label: "Vision" });
  }
  if ((known?.hasAudioInput || known?.isAudio) && !has("audio")) {
    found.push({ key: "audio", label: "Audio" });
  }
  if (row.npu?.supports_reasoning && !has("reasoning")) {
    found.push({ key: "reasoning", label: "Reasoning" });
  }
  return found.sort(
    (a, b) => CAPABILITY_ORDER.indexOf(a.key) - CAPABILITY_ORDER.indexOf(b.key),
  );
}

function RowCapabilities({
  capabilities,
  dimmed,
}: {
  capabilities: readonly Capability[];
  dimmed: boolean;
}) {
  if (capabilities.length === 0) {
    return null;
  }
  return (
    <span
      className={cn(
        "flex shrink-0 items-center gap-[calc(5px*var(--ui-space-scale,1))]",
        dimmed && DIM_CLASS,
      )}
    >
      {capabilities.map((c) => (
        <Hint key={c.key} label={capabilityText(c)}>
          <span
            role="img"
            aria-label={capabilityText(c)}
            className="grid size-[calc(14px*var(--ui-space-scale,1))] place-items-center"
          >
            <CapabilityGlyph
              capability={c}
              className={glyphScale(c.key, c.label)}
            />
          </span>
        </Hint>
      ))}
    </span>
  );
}

function modelFacts(
  row: Row,
  onDisk: readonly GgufVariantDetail[],
  known: ChatModelSummary | undefined,
): [string, ReactNode][] {
  const facts: [string, ReactNode][] = [];
  const format =
    row.kind === "npu"
      ? translate("composerModelPicker.formats.npu")
      : row.format
        ? translate(FORMAT_NAME[row.format])
        : null;
  const withFormat = (text: string) => (format ? `${text} ${format}` : text);
  if (onDisk.length === 1) {
    facts.push([translate("composerModelPicker.facts.quant"), withFormat(onDisk[0].quant)]);
  } else if (onDisk.length > 1) {
    facts.push([
      translate("composerModelPicker.facts.quants"),
      translate("composerModelPicker.facts.quantsOnDisk", {
        count: withFormat(String(onDisk.length)),
      }),
    ]);
  } else if (format) {
    facts.push([translate("composerModelPicker.facts.format"), format]);
  }
  const size = onDisk.length === 1 ? quantBytes(onDisk[0]) : row.sizeBytes;
  if (size && size > 0) {
    facts.push([translate("composerModelPicker.facts.diskSpace"), formatBytes(size)]);
  }
  const params = extractParamLabel(row.lora?.baseModel ?? row.id);
  if (params) {
    facts.push([translate("composerModelPicker.facts.parameters"), params]);
  }
  const found = rowCapabilities(row, known);
  const mark = (key: string, glyph: ReactNode, label: string) => (
    <span key={key} className="inline-flex items-center gap-1">
      {glyph}
      {label}
    </span>
  );
  const hub = (key: Capability["key"], label: string) => (
    <CapabilityGlyph
      capability={{ key, label }}
      className={glyphScale(key, label)}
    />
  );
  const pill = (c: Capability) =>
    mark(
      c.key,
      <CapabilityGlyph capability={c} className={glyphScale(c.key, c.label)} />,
      capabilityText(c),
    );
  const inputs = new Set<Capability["key"]>(["vision", "audio"]);
  const supports: ReactNode[] = [
    mark("text", hub("conversational", "Text"), translate("composerModelPicker.capabilities.text")),
    ...found.filter((c) => inputs.has(c.key)).map(pill),
    ...(known?.hasVideoInput
      ? [
          mark(
            "video",
            hub("diffusion", "Video gen"),
            translate("composerModelPicker.capabilities.video"),
          ),
        ]
      : []),
    ...(known?.speaks
      ? [
          mark(
            "speech",
            hub("audio", "Speech"),
            translate("composerModelPicker.capabilities.speech"),
          ),
        ]
      : []),
    ...found.filter((c) => !inputs.has(c.key)).map(pill),
  ];
  facts.push([translate("composerModelPicker.facts.supports"), supports]);
  if (row.partial) {
    facts.push([
      translate("composerModelPicker.facts.download"),
      translate("composerModelPicker.facts.incomplete"),
    ]);
  } else if (row.loaded) {
    facts.push([
      translate("composerModelPicker.facts.status"),
      row.loadedCopies
        ? translate("composerModelPicker.status.loadedQuants", {
            quants: row.loadedCopies.map((c) => c.quant).join(", "),
          })
        : row.loadedQuant
          ? translate("composerModelPicker.status.loadedQuants", { quants: row.loadedQuant })
          : translate("composerModelPicker.status.loaded"),
    ]);
  }
  return facts;
}

const SECTION_GLYPH = "size-[calc(12px*var(--ui-space-scale,1))]";
const SECTION_ICON: Partial<Record<ListSection, ReactNode>> = {
  other: (
    <HugeiconsIcon
      icon={Flag01Icon}
      strokeWidth={1.75}
      className={SECTION_GLYPH}
    />
  ),
  exported: (
    <HugeiconsIcon
      icon={FolderExportIcon}
      strokeWidth={1.75}
      className={SECTION_GLYPH}
    />
  ),
  fineTuned: (
    <HugeiconsIcon
      icon={TrainIcon}
      strokeWidth={1.75}
      className={SECTION_GLYPH}
    />
  ),
  custom: (
    <HugeiconsIcon
      icon={Folder02Icon}
      strokeWidth={1.75}
      className={SECTION_GLYPH}
    />
  ),
};

function SectionHeader({
  section,
  label,
  icon,
  divider,
  collapsed,
  onToggle,
  actions,
  trailing,
}: {
  section: string;
  label: string;
  icon?: ReactNode;
  divider: boolean;
  collapsed: boolean;
  onToggle: () => void;
  actions?: ReactNode;
  trailing?: ReactNode;
}) {
  const t = useT();
  return (
    <div
      data-section={section}
      className={cn(
        "flex shrink-0 flex-col",
        divider && "mt-[calc(11px*var(--ui-space-scale,1))]",
      )}
    >
      <div className="flex h-[calc(26px*var(--ui-space-scale,1))] items-center gap-1 pr-[calc(6px*var(--ui-space-scale,1))] pl-3 max-md:h-9">
        <button
          type="button"
          tabIndex={-1}
          onClick={onToggle}
          aria-expanded={!collapsed}
          className="flex min-w-0 items-center gap-1.5 text-ui-10 font-semibold uppercase tracking-wider text-muted-foreground transition-colors hover:text-foreground max-md:flex-1 max-md:self-stretch"
        >
          {icon}
          <span className="truncate">{label}</span>
        </button>
        {actions ? (
          <span className="flex shrink-0 items-center">{actions}</span>
        ) : null}
        {trailing ? (
          <span className="ml-auto flex shrink-0 items-center">{trailing}</span>
        ) : null}
        <Hint
          label={t(
            collapsed
              ? "composerModelPicker.sectionHeader.expand"
              : "composerModelPicker.sectionHeader.collapse",
          )}
        >
          <button
            type="button"
            onClick={onToggle}
            aria-label={t(
              collapsed
                ? "composerModelPicker.sectionHeader.expandSection"
                : "composerModelPicker.sectionHeader.collapseSection",
              { section: label },
            )}
            className={cn(
              trailing ? null : "ml-auto",
              "grid size-[calc(20px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground max-md:size-8",
            )}
          >
            <HugeiconsIcon
              icon={
                collapsed ? ChevronRightStandardIcon : ChevronDownStandardIcon
              }
              strokeWidth={1.75}
              className="size-3"
            />
          </button>
        </Hint>
      </div>
    </div>
  );
}

const OPTION_ID = "composer-model-option";
const NO_QUANTS: GgufVariantDetail[] = [];

/** Re-renders a row only when `deps` change, which must cover everything its markup and handlers read. */
const MemoRow = memo(
  function MemoRow({ render }: { render: () => ReactNode; deps: unknown[] }) {
    return render();
  },
  (prev, next) =>
    prev.deps.length === next.deps.length &&
    prev.deps.every((dep, i) => Object.is(dep, next.deps[i])),
);
const SEARCH_DEBOUNCE_MS = 250;
type NavKey = "ArrowDown" | "ArrowUp" | "Enter";

/** Holds the draft, so a keystroke re-renders this field and not every row. */
function SearchField({
  value,
  onCommit,
  onNavKey,
  inputRef,
  ...rest
}: {
  value: string;
  onCommit: (next: string) => void;
  onNavKey: (key: NavKey) => void;
  inputRef: Ref<HTMLInputElement>;
} & Omit<
  InputHTMLAttributes<HTMLInputElement>,
  "value" | "onChange" | "onKeyDown"
>) {
  const t = useT();
  const [draft, setDraft] = useState(value);
  const committed = useRef(value);
  // A reset from outside (a new tab, a pick) replaces the draft; the echo of our own commit does not.
  if (value !== committed.current) {
    committed.current = value;
    if (draft !== value) {
      setDraft(value);
    }
  }
  const commit = (next: string) => {
    committed.current = next;
    onCommit(next);
  };
  const commitLatest = useRef(commit);
  commitLatest.current = commit;
  useEffect(() => {
    if (draft === committed.current) {
      return;
    }
    const id = window.setTimeout(
      () => commitLatest.current(draft),
      SEARCH_DEBOUNCE_MS,
    );
    return () => window.clearTimeout(id);
  }, [draft]);
  return (
    <>
      <input
        ref={inputRef}
        {...rest}
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          const key = event.key;
          if (event.nativeEvent.isComposing || event.keyCode === 229) {
            return;
          }
          if (key !== "ArrowDown" && key !== "ArrowUp" && key !== "Enter") {
            return;
          }
          event.preventDefault();
          if (draft !== committed.current) {
            commit(draft);
            window.setTimeout(() => onNavKey(key), 0);
            return;
          }
          onNavKey(key);
        }}
      />
      {draft ? (
        <button
          type="button"
          aria-label={t("composerModelPicker.search.clear")}
          // Keeps focus in the search box.
          onMouseDown={(event) => event.preventDefault()}
          onClick={() => {
            setDraft("");
            commit("");
          }}
          className="grid size-4 shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:text-foreground"
        >
          <HugeiconsIcon icon={CancelCircleIcon} className="size-4" />
        </button>
      ) : null}
    </>
  );
}

export const ComposerModelPicker = memo(function ComposerModelPicker({
  side = "top",
  align = "end",
}: { side?: "top" | "bottom"; align?: "start" | "end" }) {
  const t = useT();
  const rawSource = useComposerModelPickerSource();
  // Chat cannot load an audio model, so its pick opens the page that runs it; a ref, as routing
  // reads inventory this render has not built.
  const routeMediaPick = useRef<
    (id: string, meta: ModelSelectorChangeMeta) => boolean
  >(() => false);
  const smallScreen = useIsMobile();
  const closeOnPick = useRef(false);
  closeOnPick.current = smallScreen;
  const source = useMemo(
    () =>
      rawSource
        ? {
            ...rawSource,
            onPick: (id: string, meta: ModelSelectorChangeMeta) => {
              if (!routeMediaPick.current(id, meta)) {
                rawSource.onPick(id, meta);
              }
              if (closeOnPick.current) {
                rawSource.onOpenChange(false);
              }
            },
          }
        : null,
    [rawSource],
  );
  const navigate = useNavigate();
  const pane = source?.selection;
  const reasoning = useComposerReasoning(
    pane?.reasoningPane ? { key: pane.reasoningPane, id: pane.id } : null,
  );
  const browseOnly = source?.browseOnly === true;
  const hiddenIds = source?.hiddenIds;
  const runtimeCheckpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const runtimeVariant = useChatRuntimeStore((s) => s.activeGgufVariant);
  const runtimeLoading = useChatRuntimeStore((s) => s.modelLoading);
  const monoIcons = useChatRuntimeStore((s) => s.pickerMonochromeIcons);
  const checkpoint = pane ? pane.id : runtimeCheckpoint;
  const activeVariant = pane ? pane.ggufVariant : runtimeVariant;
  const modelLoading = pane ? pane.loading === true : runtimeLoading;
  const loadedModels = useChatRuntimeStore((s) => s.loadedModels);
  const loadedIsMlx = useChatRuntimeStore((s) => s.loadedIsMlx);
  const servedId = servedCheckpoint(loadedModels, checkpoint ?? "", activeVariant);
  // loadedIsMlx describes the Chat model, whichever picker or pane lists it.
  const mlxServedId =
    loadedIsMlx === true
      ? servedCheckpoint(loadedModels, runtimeCheckpoint ?? "", runtimeVariant).toLowerCase()
      : null;
  const chatModels = useChatRuntimeStore((s) => s.models);
  const pinned = usePinnedModelsStore((s) => s.pinned);
  const togglePinned = usePinnedModelsStore((s) => s.togglePinned);
  const unpinRepo = usePinnedModelsStore((s) => s.unpinRepo);
  const toggleRepoPinned = usePinnedModelsStore((s) => s.toggleRepoPinned);
  const pinnedConnected = usePinnedConnectedModelsStore((s) => s.pinned);
  const togglePinnedConnected = usePinnedConnectedModelsStore(
    (s) => s.togglePinnedConnected,
  );

  const [localOpen, setLocalOpen] = useState(false);
  const open = source ? source.open : localOpen;
  const setOpen = (next: boolean) => {
    if (source) {
      source.onOpenChange(next);
    } else {
      setLocalOpen(next);
    }
  };
  useEffect(() => ensureServedModelControls(checkpoint), [checkpoint, open]);
  const [configTarget, setConfigTarget] = useState<ModelPickTarget | null>(
    null,
  );
  const [configFocus, setConfigFocus] = useState<ModelConfigFocus | null>(null);
  const [configStandalone, setConfigStandalone] = useState(false);
  const [connectedSettings, setConnectedSettings] = useState<{
    row: Row;
    view: "settings" | "info";
  } | null>(null);
  // Portaled outside the panel, so they close with Chat as the picker does.
  const pageActive = useChatActive();
  useEffect(() => {
    if (!pageActive) {
      setConnectedSettings(null);
    }
  }, [pageActive]);
  const providers = useExternalProvidersStore((s) => s.providers);
  const [updateConflictKey, setUpdateConflictKey] = useState<string | null>(
    null,
  );
  const updateConflict = useDownloadManagerStore((state) =>
    updateConflictKey
      ? (state.conflicts[updateConflictKey]?.info ?? null)
      : null,
  );
  const openConfig = (target: ModelPickTarget) => {
    setConfigTarget(target);
    setConfigFocus(null);
    setConfigStandalone(false);
  };
  const [expanded, setExpandedState] = useState(readExpanded);
  // Phones skip the collapsed view: its toggle jumped under the thumb.
  // From pointerdown: WebKit reports a tap's click as "mouse". A tap must not raise the keyboard.
  const touchPress = useRef(false);
  // undefined: not checked yet since mount.
  const residentKeyRef = useRef<string | null | undefined>(undefined);
  const setExpanded = useCallback((next: boolean) => {
    setExpandedState(next);
    writeExpanded(next);
  }, []);
  const expandLoaded = useChatRuntimeStore((s) => s.pickerExpandLoaded);
  useEffect(() => {
    if (residentKeyRef.current) {
      setExpanded(expandLoaded);
    }
  }, [expandLoaded, setExpanded]);
  // Only user toggles set the global preference; automatic expands do not.
  const toggleExpanded = useCallback(
    (next: boolean) => {
      setExpanded(next);
      if (residentKeyRef.current) {
        useChatRuntimeStore.getState().setPickerExpandLoaded(next);
      }
    },
    [setExpanded],
  );
  const [tab, setTabState] = useState<string | null>(null);
  const [lastTab, setLastTab] = useState(readTab);
  const setTab = useCallback((next: string) => {
    setTabState(next);
    setLastTab(next);
    writeTab(next);
  }, []);
  const [onRecommended, setOnRecommended] = useState(false);
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const [highlight, setHighlightState] = useState(false);
  const highlightRef = useRef(false);
  const setHighlight = useCallback((next: boolean) => {
    highlightRef.current = next;
    setHighlightState(next);
  }, []);
  const [resolving, setResolving] = useState<string | null>(null);
  const [diskQuants, setDiskQuants] = useState<
    ReadonlyMap<string, GgufVariantDetail[]>
  >(() => new Map());
  const { answers, scanVersion } = useSyncExternalStore(
    pickerUpdates.subscribe,
    pickerUpdates.getSnapshot,
  );
  const deviceQuants = useMemo(() => {
    const next = new Map(diskQuants);
    for (const [key, list] of diskQuants) {
      if (key.startsWith("gguf:")) {
        next.set(key, applyPickerUpdates(list, answers.get(key.toLowerCase())));
      }
    }
    return next;
  }, [diskQuants, answers]);
  const [devicePartials, setDevicePartials] = useState<
    ReadonlyMap<string, GgufVariantDetail[]>
  >(() => new Map());
  const [offer, setOffer] = useState<{
    key: string;
    quants: GgufVariantDetail[] | null;
    defaultVariant: string | null;
    failed: boolean;
    mlx?: boolean;
    hasVision?: boolean;
    error?: string;
    target?: QuantTarget;
  } | null>(null);
  const offerAbort = useRef<AbortController | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  // State as well as the ref: the panel mounts after this render, and the glide must attach then.
  const [listEl, setListEl] = useState<HTMLDivElement | null>(null);
  const settingsRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = settingsRef.current;
    if (!(configTarget && el)) {
      return;
    }
    let frame = 0;
    const update = () => {
      frame = 0;
      // Stuck once the row has pulled away from the eyebrow above it.
      const row = el.querySelector<HTMLElement>("[data-config-header-row]");
      const above = row?.previousElementSibling;
      const stuck =
        row != null &&
        above != null &&
        row.getBoundingClientRect().top - above.getBoundingClientRect().bottom >
          Number.parseFloat(getComputedStyle(row).marginTop) + 0.5;
      if (stuck) {
        el.dataset.headerStuck = "";
      } else {
        delete el.dataset.headerStuck;
      }
    };
    const schedule = () => {
      if (!frame) {
        frame = requestAnimationFrame(update);
      }
    };
    schedule();
    el.addEventListener("scroll", schedule, { passive: true });
    return () => {
      cancelAnimationFrame(frame);
      el.removeEventListener("scroll", schedule);
    };
  }, [configTarget]);
  const [tabStrip, setTabStrip] = useState<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!tabStrip) {
      return;
    }
    const update = () => {
      const max = tabStrip.scrollWidth - tabStrip.clientWidth;
      tabStrip.toggleAttribute("data-fade-left", tabStrip.scrollLeft > 1);
      tabStrip.toggleAttribute(
        "data-fade-right",
        tabStrip.scrollLeft < max - 1,
      );
    };
    update();
    tabStrip.addEventListener("scroll", update, { passive: true });
    const observer = new ResizeObserver(update);
    observer.observe(tabStrip);
    return () => {
      tabStrip.removeEventListener("scroll", update);
      observer.disconnect();
    };
  }, [tabStrip]);

  const [prefetch, setPrefetch] = useState(false);
  const prefetchable = source !== null && !pane && pageActive;
  useEffect(() => {
    if (!prefetchable) {
      return;
    }
    return scheduleIdleTask(() => setPrefetch(true));
  }, [prefetchable]);
  const inventory = useChatPickerInventory({ enabled: open || prefetch });
  const { refreshInventoryIfOlderThan } = inventory;
  const [everOpened, setEverOpened] = useState(false);
  useEffect(() => {
    if (open) {
      setEverOpened(true);
      void refreshInventoryIfOlderThan(INVENTORY_FRESHNESS_WINDOW_MS);
    }
  }, [open, refreshInventoryIfOlderThan]);
  // An on-device Discover row has no cached row of its own; its checks and updates use that copy.
  const cachedModelById = useMemo(
    () =>
      new Map(
        inventory.cachedModels.map((repo) => [
          repo.repo_id.toLowerCase(),
          repo,
        ]),
      ),
    [inventory.cachedModels],
  );
  // Latched: an empty inventory's revalidation reads as unready and flipped the open panel's tab.
  const [inventorySeenReady, setInventorySeenReady] = useState(false);
  if (inventory.cachedReady && !inventorySeenReady) {
    setInventorySeenReady(true);
  }
  const cachedReady = inventory.cachedReady || inventorySeenReady;
  const [npuStatus, setNpuStatus] = useNpuStatus(open);
  const npuCatalog = useNpuCatalog(
    npuStatus?.supported === true
      ? { status: npuStatus, onStatusChange: setNpuStatus }
      : undefined,
  );
  const npuModels = npuCatalog?.models ?? null;
  // The picker stays mounted, so a conversion made on the Export page lists only on a fresh read.
  const npuReady = npuStatus?.supported === true && npuStatus.ready === true;
  useEffect(() => {
    if (open && npuReady) void refreshNpuModels();
  }, [open, npuReady]);
  const online = useOnlineStatus();
  const hfToken = useHfTokenStore((s) => s.token);
  const gpuInfo = useGpuInfo(open);
  const quantFormats = gpuInfo.checkpointQuantFormats;
  const deviceType = usePlatformStore((s) => s.deviceType);
  const isMac = deviceType === "mac";
  // The field already waits SEARCH_DEBOUNCE_MS; together they keep the Hub's 300 ms.
  const hubQuery = useDebouncedValue(
    onRecommended ? query.trim() : "",
    300 - SEARCH_DEBOUNCE_MS,
  );
  const hubSearch = useHubModelSearch(hubQuery, {
    ownerScope: hubQuery ? "all" : "unsloth",
    sortBy: "fresh",
    sortDirection: "desc",
    pinUnslothFirst: true,
    keepUnsupportedTags: true,
    hideEmptyUploads: true,
    accessToken: hfApiToken(hfToken),
    enabled: open && online && onRecommended,
  });
  const hubResults = hubSearch.results;
  const hubFirstLoad = hubSearch.isLoading && hubResults.length === 0;
  const inferenceGpu = useInferenceGpuInfo(open);
  const budgetFraction = useVramBudgetFraction() ?? undefined;
  const keepModelsLoaded = useChatRuntimeStore((s) => s.keepModelsLoaded);
  const expandQuantizations = useChatRuntimeStore((s) => s.expandQuantizations);
  const [quantsOpenByRow, setQuantsOpenByRow] = useState(readQuantsOpen);
  const quantsOpenFor = (key: string) =>
    quantsOpenByRow.get(key) ?? expandQuantizations;
  const fitOnDeviceOnly = useChatRuntimeStore((s) => s.fitOnDeviceOnly);
  const setFitOnDeviceOnly = useChatRuntimeStore((s) => s.setFitOnDeviceOnly);
  const showMemoryBar = useChatRuntimeStore((s) => s.showMemoryBar);
  const loadFreesResident =
    !keepModelsLoaded &&
    typeof checkpoint === "string" &&
    checkpoint !== "" &&
    !isExternalModelId(checkpoint);
  const fitOf = useCallback(
    (sizeBytes: number | undefined) =>
      chatGgufFit(sizeBytes, inferenceGpu, {
        budgetFraction,
        loadFreesResident,
      }),
    [inferenceGpu, budgetFraction, loadFreesResident],
  );
  // The header picker's quant budget: no verdict means it fits.
  const quantBudget = useMemo(
    () => ({
      fitOf: (sizeBytes: number) => fitOf(sizeBytes) ?? "fits",
      anyBudget:
        inferenceGpu.memoryTotalGb > 0 || inferenceGpu.systemRamAvailableGb > 0,
      budgetKnown: inferenceGpu.budgetKnown,
      cardGb: 0,
      tablesStream: inferenceGpu.unifiedLoadBudgetGb != null,
    }),
    [fitOf, inferenceGpu],
  );
  const [listedFits, setListedFits] = useState<
    ReadonlyMap<string, ReturnType<typeof fitOf>>
  >(new Map());
  const hubFit = useMemo(() => {
    const map = new Map<string, ReturnType<typeof fitOf>>();
    for (const r of hubResults) {
      if (!r.isGguf) {
        continue;
      }
      const id = r.id.toLowerCase();
      // Once its quants are listed, a repo with one that runs comfortably is not flagged.
      if (listedFits.has(id)) {
        map.set(id, listedFits.get(id) ?? null);
        continue;
      }
      // Judged by its smallest quant: a repo is flagged only when nothing in it could run. The
      // search's size is the unquantized weights (~2 bytes a parameter), so it is scaled down too.
      const params = r.totalParams ?? paramsFromId(r.id);
      map.set(
        id,
        fitOf(
          params
            ? params * SMALLEST_QUANT_BYTES_PER_PARAM
            : r.estimatedSizeBytes &&
                (r.estimatedSizeBytes / 2) * SMALLEST_QUANT_BYTES_PER_PARAM,
        ),
      );
    }
    return map;
  }, [hubResults, fitOf, listedFits]);
  const noteListedFit = useCallback(
    (repoId: string, list: GgufVariantDetail[]) => {
      const id = repoId.toLowerCase();
      // As its quant rows read: one with no warning (it fits, or runs from RAM) clears the repo.
      const runs = list.some((v) => {
        const fit = classifyVariantFitOnCard(quantBudget.fitOf, v, 0);
        return fit === "fits" || fit === "ram";
      });
      setListedFits((now) =>
        new Map(now).set(
          id,
          runs ? null : (now.get(id) ?? hubFit.get(id) ?? null),
        ),
      );
    },
    [quantBudget, hubFit],
  );
  // Non-GGUF rows have no quant to size: the header picker's checkpoint rule judges them.
  const hubCheckpointFits = useMemo(() => {
    const map = new Map<string, boolean>();
    for (const r of hubResults) {
      if (r.isGguf) {
        continue;
      }
      map.set(
        r.id.toLowerCase(),
        searchRowFitsDevice(
          {
            id: r.id,
            totalParams: r.totalParams,
            estimatedSizeBytes: r.estimatedSizeBytes,
            quantMethod: r.quantMethod,
          },
          {
            isGguf: false,
            gpu: gpuInfo,
            inferenceGpu,
            taskScoped: false,
            budgetFraction,
          },
        ),
      );
    }
    return map;
  }, [hubResults, gpuInfo, inferenceGpu, budgetFraction]);
  const hubParams = useMemo(() => {
    const map = new Map<string, string>();
    for (const r of hubResults) {
      const label = r.totalParams
        ? formatParamCount(r.totalParams)
        : extractParamLabel(r.id);
      if (label) {
        map.set(r.id.toLowerCase(), label);
      }
    }
    return map;
  }, [hubResults]);
  const noGpu = !(inferenceGpu.memoryTotalGb > 0);
  const { scrollRef: hubScrollRef, sentinelRef: hubSentinelRef } =
    useHubInfiniteScroll(hubSearch.fetchMore, hubSearch.scannedCount, {
      enabled: open && online && onRecommended && hubSearch.hasMore,
      isFetching: hubSearch.isLoading || hubSearch.isLoadingMore,
      resultCount: hubResults.length,
      resetKey: hubQuery,
    });
  const attachList = useCallback(
    (node: HTMLDivElement | null) => {
      listRef.current = node;
      hubScrollRef.current = node;
      setListEl(node);
    },
    [hubScrollRef],
  );
  const [chosenFormat, setFormatFilter] = useState<FormatFilter>("all");
  // On Device only: Discover reads it as All.
  const formatFilter: FormatFilter =
    chosenFormat === "media" ? "all" : chosenFormat;
  const chatOnly = usePlatformStore((s) => s.isChatOnly());
  const chatOnlyKnown = usePlatformStore(
    (s) => s.isChatOnly() && !s.capabilitiesUnknown(),
  );
  const servesMlx = usePlatformStore((s) =>
    isServedByMlx(false, s.deviceType, s.chatOnlyReason, s.mlxInference),
  );
  // A CPU training host has torch, so it loads checkpoints without MLX.
  const hidesCheckpoints = usePlatformStore(
    (s) => chatOnlyKnown && !servesMlx && !s.isCpuTrainingHost(),
  );
  const checkpointEngine = useCheckpointEngineInstalled(open);
  const loadsCpuCheckpoints = usePlatformStore((s) => s.isCpuTrainingHost());
  const recommended = useMemo<ModelOption[]>(() => {
    // The header picker's runtime gate; vLLM loads compressed-tensors checkpoints the gate refuses.
    const supported = (r: (typeof hubResults)[number]) =>
      classifyUnslothSupport({
        modelId: r.id,
        pipelineTag: r.pipelineTag,
        tags: r.tags,
        libraryName: r.libraryName,
        quantMethod: r.quantMethod,
        deviceType,
      }).status !== "unsupported";
    const mlxAnyway = (r: (typeof hubResults)[number]) =>
      formatFilter === "mlx" &&
      !servesMlx &&
      !r.isGguf &&
      isMlxId(r.id, hasMlxCardTag(r)) &&
      matchesRecommendedBrowse(r, quantFormats, !hubQuery, true);
    const fromHub = hubResults
      .filter(
        (r) =>
          (((supported(r) ||
            (r.quantMethod?.toLowerCase() === "compressed-tensors" &&
              isCapableCheckpointQuant(
                r.id,
                r.quantMethod,
                quantFormats,
                r.isGguf,
              ) &&
              supported({ ...r, quantMethod: undefined }))) &&
          (matchesRecommendedBrowse(
            r,
            quantFormats,
            !hubQuery,
            servesMlx,
            loadsCpuCheckpoints,
          ) ||
            // The browse gates still apply.
            (discoverListsCheckpoints(
              isMac,
              formatFilter,
              chatOnly,
              isMlxId(r.id, hasMlxCardTag(r)),
              servesMlx,
              chatOnlyKnown,
            ) &&
              isRecommendableFormat(r.id, r.isGguf, true, r.quantMethod) &&
              matchesRecommendedBrowse(
                { ...r, isGguf: true },
                quantFormats,
                !hubQuery,
              )))) ||
            mlxAnyway(r)) &&
          (formatFilter !== "all" ||
            Boolean(hubQuery) ||
            r.isGguf ||
            isMlxId(r.id, hasMlxCardTag(r)) ||
            (checkpointEngine &&
              FP8_NVFP4.has(checkpointQuantFormat(r) ?? ""))) &&
          isChatTask(r.pipelineTag) &&
          !isMediaCatalogRepo(r.id) &&
          !isHiddenModelId(r.id) &&
          !isTestFixtureRepo(r.id),
      )
      .map((r) => ({ id: r.id, name: r.id, isGguf: r.isGguf }));
    if (
      fromHub.length > 0 ||
      !discoverUsesFallback(hubQuery, hubResults.length)
    ) {
      return fromHub;
    }
    // Offline or failed search only: during the first page it flashed before the Hub rows.
    if (online && hubFirstLoad) {
      return [];
    }
    return (source?.models ?? []).filter((m) => !isHiddenModelId(m.id));
  }, [
    hubResults,
    online,
    hubFirstLoad,
    quantFormats,
    hubQuery,
    isMac,
    deviceType,
    source?.models,
    formatFilter,
    chatOnly,
    servesMlx,
    chatOnlyKnown,
    checkpointEngine,
    loadsCpuCheckpoints,
  ]);
  // Hub results marked MLX only by their card, which the ModelOption rows drop.
  const mlxTaggedHub = useMemo(
    () =>
      new Set(
        hubResults
          .filter((r) => hasMlxCardTag(r))
          .map((r) => r.id.toLowerCase()),
      ),
    [hubResults],
  );
  const loraModels = source?.loraModels;
  const lorasFromChatStore = source?.lorasFromChatStore === true;
  const loraRefresh = useChatRuntimeStore((s) =>
    lorasFromChatStore ? s.loraRefresh : 0,
  );
  // One per refresh of the fine-tunes, whether or not a row changed.
  const loraList = useMemo(
    () => ({ loraModels, loraRefresh }),
    [loraModels, loraRefresh],
  );
  const externalModels = source?.externalModels;

  // The inventory often reports an audio GGUF as text-generation; the audio catalog's task wins.
  const mediaTaskById = useMemo(() => {
    const byId = new Map<string, string>();
    const put = (
      ids: readonly (string | null | undefined)[],
      inventoryTask: string | null | undefined,
      artifactId: string | null | undefined,
    ) => {
      const artifact = artifactId
        ? artifactForRepoId(artifactId, AUDIO_CATALOG)
        : null;
      const task = curatedAudioInventoryTask({
        inventoryTask,
        isExactCatalogArtifact: Boolean(artifact),
        catalogScope: artifact?.group.scope,
        catalogTask: artifact?.group.task,
      });
      if (task) {
        for (const id of ids) {
          if (id) {
            byId.set(id.toLowerCase(), task);
          }
        }
      }
    };
    for (const repo of [...inventory.cachedGguf, ...inventory.cachedModels]) {
      put([repo.repo_id], repo.task, repo.repo_id);
    }
    // A local row's id is its path; model_id is its HF-style name.
    for (const m of inventory.localModels) {
      put([m.id, m.model_id], m.task, m.model_id);
    }
    return byId;
  }, [inventory.cachedGguf, inventory.cachedModels, inventory.localModels]);
  // Compare and the API page load what they pick, so they list no audio models.
  const listsAudio = !pane;

  const generationPage = useCallback(
    (id: string, task: string | null | undefined) => {
      const page = listsAudio
        ? mediaPageForTask(
            taskForMediaPick(task, mediaTaskById.get(id.toLowerCase())),
          )
        : null;
      return page === "images" || page === "video" ? page : null;
    },
    [listsAudio, mediaTaskById],
  );
  const hasGenerationModels = useMemo(
    () =>
      inventory.cachedGguf.some((r) => generationPage(r.repo_id, r.task)) ||
      inventory.cachedModels.some(
        (r) =>
          !(r.companion || hidesCheckpoints) &&
          generationPage(r.repo_id, r.task),
      ),
    [
      inventory.cachedGguf,
      inventory.cachedModels,
      hidesCheckpoints,
      generationPage,
    ],
  );
  const listsGeneration = chosenFormat === "media" && hasGenerationModels;
  const deviceFormat: FormatFilter = listsGeneration ? "media" : formatFilter;

  const rows = useMemo<Row[]>(() => {
    const device: Row[] = [];
    const isAudio = (id: string, task: string | null | undefined) =>
      listsAudio &&
      mediaPageForTask(
        taskForMediaPick(task, mediaTaskById.get(id.toLowerCase())),
      ) === "audio";
    for (const repo of inventory.cachedGguf) {
      const audio = isAudio(repo.repo_id, repo.task);
      const generation = listsGeneration
        ? generationPage(repo.repo_id, repo.task)
        : null;
      if (
        !(audio || generation) &&
        (!isChatTask(repo.task) || isMediaCatalogRepo(repo.repo_id))
      ) {
        continue;
      }
      device.push({
        media: audio ? "audio" : (generation ?? undefined),
        key: `gguf:${repo.repo_id}`,
        id: repo.repo_id,
        label: modelDisplayName(repo.repo_id),
        detail: repo.size_bytes > 0 ? formatBytes(repo.size_bytes) : undefined,
        tab: DEVICE_TAB,
        kind: "gguf",
        section: repoSection(repo.repo_id),
        format: "gguf",
        aliases: [repo.load_id ?? "", repo.cache_path],
        gguf: repo,
        sizeBytes: repo.size_bytes,
        updatedAt: repo.last_modified,
        partial: repo.partial === true,
        resumable: repo.partial_resumable === true,
      });
    }
    for (const repo of inventory.cachedModels) {
      const audio = !repo.companion && isAudio(repo.repo_id, repo.task);
      const generation =
        listsGeneration && !repo.companion
          ? generationPage(repo.repo_id, repo.task)
          : null;
      if (
        !(audio || generation) &&
        (repo.companion ||
          !isChatTask(repo.task) ||
          isMediaCatalogRepo(repo.repo_id))
      ) {
        continue;
      }
      if (!audio && hidesCheckpoints) {
        continue;
      }
      device.push({
        media: audio ? "audio" : (generation ?? undefined),
        key: `cached:${repo.repo_id}`,
        id: repo.repo_id,
        label: modelDisplayName(repo.repo_id),
        detail: repo.size_bytes > 0 ? formatBytes(repo.size_bytes) : undefined,
        tab: DEVICE_TAB,
        kind: "cached",
        section: repoSection(repo.repo_id),
        // The card's mlx tag or library counts too: many MLX uploads lack it in the name.
        format: isMlxId(
          repo.repo_id,
          hasMlxCardTag({ tags: repo.tags, libraryName: repo.library_name }),
        )
          ? "mlx"
          : "checkpoint",
        aliases: [repo.load_id ?? "", repo.cache_path ?? ""],
        cached: repo,
        sizeBytes: repo.size_bytes,
        updatedAt: repo.last_modified,
        partial: repo.partial === true,
        resumable: repo.partial_resumable === true,
      });
    }
    const exportVariants = exportVariantLabels(loraModels ?? []);
    for (const lora of loraModels ?? []) {
      // Trained native-audio checkpoints load only as merged exports; on-disk full ones always load.
      if (
        (lora.audioType &&
          !listsAudio &&
          !(source?.listsAudioChat && lora.audioType === "audio_vlm")) ||
        (lora.source !== "local" &&
          !nativeAudioCheckpointIsLoadable(lora.audioType, lora.exportType))
      ) {
        continue;
      }
      const format = loraFormat(lora);
      if (
        lora.source === "local" &&
        !lora.audioType &&
        hidesCheckpoints &&
        format !== "gguf"
      ) {
        continue;
      }
      device.push({
        media:
          mediaPageForTask(loraMeta(lora).pipelineTag) === "audio"
            ? "audio"
            : undefined,
        key: `local:${lora.id}`,
        id: lora.id,
        label: loraOptionLabel(lora),
        variant: exportVariants.get(lora.id),
        detail: loraDetail(lora),
        tab: DEVICE_TAB,
        kind: loraNeedsQuant(lora) ? "localGguf" : "local",
        section: localSection(lora.source, lora.baseModel),
        format,
        sizeBytes: lora.sizeBytes ?? undefined,
        updatedAt: lora.updatedAt,
        lora,
      });
    }
    device.push(...npuPickerRows(npuModels, true));
    // Local models load by path and two files can share a name, so the checkpoint is the identity.
    const servedAs = (m: (typeof loadedModels)[number]) => m.checkpoint ?? m.id;
    const selected = servedId.toLowerCase();
    const loaded = new Map<string, (typeof loadedModels)[number]>();
    for (const m of loadedModels) {
      loaded.set(m.id.toLowerCase(), m);
    }
    for (const m of loadedModels) {
      loaded.set(servedAs(m).toLowerCase(), m);
    }
    const marked = dedupeRows(device).map((row) => {
      const hit =
        loaded.get(row.id.toLowerCase()) ??
        (row.aliases ?? [])
          .map((a) => loaded.get(a.toLowerCase()))
          .find(Boolean);
      if (!hit) {
        return row;
      }
      const copies = loadedModels.filter(
        (m) => m.quant && m.id.toLowerCase() === hit.id.toLowerCase(),
      );
      if (copies.length < 2) {
        return {
          ...row,
          loaded: true,
          loadedQuant: hit.quant ?? null,
          loadedId: servedAs(hit),
        };
      }
      const shown =
        copies.find((m) => servedAs(m).toLowerCase() === selected) ?? hit;
      return {
        ...row,
        loaded: true,
        loadedQuant: shown.quant ?? null,
        loadedId: servedAs(shown),
        loadedCopies: copies.map((m) => ({
          quant: m.quant as string,
          id: servedAs(m),
        })),
      };
    });
    for (const m of loadedModels) {
      const checkpoint = servedAs(m);
      if (
        marked.some(
          (row) =>
            row.loaded &&
            (row.loadedId === checkpoint ||
              row.loadedCopies?.some((c) => c.id === checkpoint)),
        )
      ) {
        continue;
      }
      marked.push({
        key: `loaded:${checkpoint}`,
        id: checkpoint,
        label: modelDisplayName(m.id),
        tab: DEVICE_TAB,
        kind: "loaded",
        section: repoSection(m.id),
        format:
          checkpoint.toLowerCase() === mlxServedId
            ? "mlx"
            : m.quant
              ? "gguf"
              : "checkpoint",
        aliases: checkpoint === m.id ? undefined : [m.id],
        loaded: true,
        loadedQuant: m.quant ?? null,
        loadedId: checkpoint,
      });
    }
    marked.sort((a, b) => Number(!!b.loaded) - Number(!!a.loaded));
    for (const row of marked) {
      const maker = rowMaker(row);
      if (maker) {
        row.groups = [`${MAKER_PREFIX}${maker.id}`];
        row.makerName = maker.name;
      }
    }
    const loadedIds = new Set(
      marked.filter((row) => row.loaded).map((row) => row.id.toLowerCase()),
    );
    // A partial copy still offers its download in Discover.
    const onDisk = new Set(
      marked.filter((row) => !row.partial).map((row) => row.id.toLowerCase()),
    );
    const hub: Row[] = (recommended ?? [])
      .filter((m) => !isMediaCatalogRepo(m.id))
      .map((m) => ({
        key: `hub:${m.id}`,
        id: m.id,
        label: modelDisplayName(m.id),
        tab: RECOMMENDED_TAB,
        kind: "hub",
        section: "recommended",
        format: m.isGguf
          ? "gguf"
          : isMlxId(m.id, mlxTaggedHub.has(m.id.toLowerCase()))
            ? "mlx"
            : "checkpoint",
        onDevice: onDisk.has(m.id.toLowerCase()),
        loaded: loadedIds.has(m.id.toLowerCase()),
        hub: m,
      }));
    const external: Row[] = (externalModels ?? []).map((m) => ({
      key: m.id,
      id: m.id,
      label: m.name,
      tab: `${EXT_PREFIX}${m.providerId}`,
      groups: [CONNECTED_TAB],
      kind: "external",
      providerType: m.providerType,
      providerName: m.providerName,
    }));
    const npuOffers: Row[] = npuPickerRows(npuModels, false);
    const all = [...marked, ...npuOffers, ...hub, ...external];
    return browseOnly
      ? all.filter(
          (row) =>
            !hiddenIds?.has(row.id.toLowerCase()) &&
            mediaPageForTask(mediaTaskById.get(row.id.toLowerCase())) === null,
        )
      : all;
  }, [
    browseOnly,
    hiddenIds,
    inventory.cachedGguf,
    inventory.cachedModels,
    npuModels,
    loraModels,
    loadedModels,
    mlxServedId,
    servedId,
    recommended,
    mlxTaggedHub,
    externalModels,
    mediaTaskById,
    listsAudio,
    hidesCheckpoints,
    listsGeneration,
    generationPage,
  ]);
  routeMediaPick.current = (id, meta) => {
    if (!listsAudio) {
      return false;
    }
    const pickedTask = taskForMediaPick(
      meta.pipelineTag,
      mediaTaskById.get(id.toLowerCase()),
    );
    const page = mediaPageForTask(pickedTask);
    if (!page) {
      return false;
    }
    const isGguf = Boolean(meta.isGguf || meta.ggufFilename);
    const gguf = inventory.cachedGguf.find((c) => c.repo_id === id);
    const cached = inventory.cachedModels.find((c) => c.repo_id === id);
    // Only trained rows carry it in meta; a cached repo's comes from the inventory.
    const audioType = meta.audioType ?? gguf?.audio_type ?? cached?.audio_type;
    if (
      page === "audio" &&
      !audioPickIsRoutable({
        id,
        task: pickedTask,
        isGguf,
        isCurated: artifactForRepoId(id, AUDIO_CATALOG) !== null,
        audioType,
        isLocalCheckpoint:
          meta.source === "lora" ||
          meta.source === "exported" ||
          meta.source === "local",
        // Only the audio runtime's header classifier tags a GGUF text-to-audio.
        taskFromGgufArch: gguf?.task === "text-to-audio" ? true : undefined,
        tags: cached?.tags,
        libraryName: cached?.library_name,
      }) &&
      !macMlxSttRowIsRunnable({
        isMac,
        isStt: pickedTask === "automatic-speech-recognition",
        isGguf,
        libraryName: cached?.library_name,
      })
    ) {
      toast.error(t("composerModelPicker.toasts.notAudioModel", { model: id }), {
        duration: 7000,
      });
      setPending(null);
      return true;
    }
    setPending(null);
    setOpen(false);
    void navigate({
      to: `/${page}`,
      search:
        page === "audio"
          ? audioPickSearch(id, { ...meta, task: pickedTask, audioType })
          : diffusionRouteSearch(id, meta),
    });
    return true;
  };

  // biome-ignore lint/correctness/useExhaustiveDependencies: a new inventory is the trigger, not an input.
  const quantsEpoch = useMemo(
    () => ({ open }),
    [open, inventory.cachedGguf, loraList],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: cache invalidation restarts the scan.
  useEffect(() => {
    // Asks the Hub about every repo: preloaded rows alone must not spend its rate limit.
    if (!(online && everOpened)) {
      return;
    }
    const due = rows.filter(
      (row) =>
        ((row.kind === "gguf" && row.gguf) || onDeviceMlx(row)) &&
        !row.partial &&
        pickerUpdates.canScan(row.id),
    );
    if (due.length === 0) {
      return;
    }
    let live = true;
    const wait = (ms: number) =>
      new Promise<void>((resolve) => setTimeout(resolve, ms));
    const idle = () =>
      new Promise<void>((resolve) => {
        const ric = window.requestIdleCallback;
        if (typeof ric === "function") {
          ric(() => resolve(), { timeout: 5000 });
        } else {
          setTimeout(resolve, 250);
        }
      });
    void (async () => {
      await wait(BACKGROUND_SCAN_START_MS);
      for (const row of due) {
        if (!live || document.hidden) {
          return;
        }
        await idle();
        if (!live || document.hidden) {
          return;
        }
        await scanRowUpdates(row, () => live && !document.hidden, {
          background: true,
          cached: row.cached ?? cachedModelById.get(row.id.toLowerCase()),
        });
      }
    })();
    return () => {
      live = false;
    };
  }, [online, everOpened, rows, loraList, scanVersion, cachedModelById]);
  const cachedRefresh = useDeviceInventoryStore((s) => s.cachedGguf.refreshedAt);
  // One read per row for each refresh of its list; a later read of the row replaces an earlier one.
  const quantReads = useRef(new Map<string, QuantRead>());
  useEffect(() => {
    if (!open) {
      return;
    }
    for (const [key, read] of quantReads.current) {
      // Not every host refreshes loraModels on open, so local rows also age out.
      const aged =
        read.local && Date.now() - read.at >= INVENTORY_FRESHNESS_WINDOW_MS;
      if (read.failed || aged) {
        quantReads.current.delete(key);
      }
    }
  }, [open]);
  useEffect(() => {
    if (!(open || prefetch)) {
      return;
    }
    const queue = rows.flatMap((row) => {
      const target = row.partial ? null : quantTarget(row);
      const local = row.kind === "localGguf";
      if (!target || !(local || row.kind === "gguf")) {
        return [];
      }
      const list = local ? loraList : cachedRefresh;
      const last = quantReads.current.get(row.key);
      // Null while a rescan is pending: its answer, not this moment, is when to read again.
      if (last && (last.list === list || list === null)) {
        return [];
      }
      const read: QuantRead = { list, local, at: Date.now(), failed: false };
      quantReads.current.set(row.key, read);
      return [{ key: row.key, target, read }];
    });
    const isCurrent = ({ key, read }: (typeof queue)[number]) =>
      quantReads.current.get(key) === read;
    const land = (found: DiskQuantsRead[]) => {
      if (found.length === 0) {
        return;
      }
      setDiskQuants((prev) =>
        mergeChanged(
          prev,
          found.map(([key, list]) => [key, list ?? prev.get(key) ?? []]),
        ),
      );
      setDevicePartials((prev) =>
        mergeChanged(
          prev,
          found.flatMap(([key, , partials]) =>
            partials ? [[key, partials.length ? partials : undefined]] : [],
          ),
        ),
      );
    };
    void (async () => {
      const missed: typeof queue = [];
      for (let at = 0; at < queue.length; at += QUANT_READ_CHUNK) {
        const wanted = queue.slice(at, at + QUANT_READ_CHUNK).filter(isCurrent);
        if (wanted.length === 0) {
          continue;
        }
        const listed = await listLocalGgufVariants(
          wanted.map(({ target }) => target),
          useHfTokenStore.getState().token || undefined,
        );
        const found: DiskQuantsRead[] = [];
        wanted.forEach((item, i) => {
          const res = listed[i];
          if (!res) {
            missed.push(item);
          } else if (isCurrent(item)) {
            const { quants, partials } = parseQuants(item.target, res);
            found.push([item.key, quants, partials]);
          }
        });
        land(found);
      }
      await readBounded(
        missed.filter(isCurrent),
        QUANT_READ_WORKERS,
        async (item) => {
          const listed = await rowQuants(item.target).catch(() => null);
          if (isCurrent(item)) {
            item.read.failed = listed === null;
            land([[item.key, listed?.quants ?? null, listed?.partials ?? null]]);
          }
        },
        () => undefined,
        () => true,
      );
    })();
  }, [open, prefetch, rows, cachedRefresh, loraList]);

  const isFavorite = useCallback(
    (row: Row) =>
      row.kind === "external"
        ? pinnedConnected.includes(row.id)
        : pinCoversId(pinned, row.id),
    [pinned, pinnedConnected],
  );

  const connectionsOn = source?.connections !== false;
  const isOwner = useIsAccountOwner();
  const makerTabs = useMemo<SourceTab[]>(() => {
    const byMaker = new Map<string, { maker: Maker; ids: Set<string> }>();
    for (const row of rows) {
      const maker =
        row.groups && row.kind !== "external" ? rowMaker(row) : null;
      if (!maker) {
        continue;
      }
      const entry = byMaker.get(maker.id) ?? { maker, ids: new Set() };
      entry.ids.add(row.id.toLowerCase());
      byMaker.set(maker.id, entry);
    }
    const out: SourceTab[] = [];
    for (const { maker, ids } of byMaker.values()) {
      if (ids.size < MAKER_TAB_MIN_MODELS) {
        continue;
      }
      out.push({
        value: `${MAKER_PREFIX}${maker.id}`,
        label: maker.name,
        brand: true,
        movable: true,
        logo: maker.logoPath,
        // Solid marks read larger than the outline glyphs at one size, so tabs draw them at 15px.
        icon: (
          <MakerMark
            provider={maker}
            className="size-[calc(15px*var(--ui-space-scale,1))]"
          />
        ),
      });
    }
    return out;
  }, [rows]);

  const [tabOrder, setTabOrder] = useState(readTabOrder);
  const [draggingTab, setDraggingTab] = useState<string | null>(null);
  const [tabDrop, setTabDrop] = useState<TabDrop | null>(null);
  const tabs = useMemo<SourceTab[]>(() => {
    // Scaled (not resized, which would move the tab gaps) to a little under the logos' 15px of ink.
    const glyph = (icon: typeof StarIcon, scale: string) => (
      <HugeiconsIcon
        icon={icon}
        strokeWidth={1.75}
        className={cn("size-4", scale)}
      />
    );
    const out: SourceTab[] = [
      {
        value: FAVORITES_TAB,
        label: t("composerModelPicker.tabs.favorites"),
        icon: glyph(StarIcon, "scale-[1.1]"),
      },
      {
        value: RECOMMENDED_TAB,
        label: t("composerModelPicker.tabs.discover"),
        icon: glyph(Navigation05Icon, "scale-[1.1]"),
      },
      {
        value: DEVICE_TAB,
        label: t("composerModelPicker.tabs.onDevice"),
        icon: glyph(Download01Icon, "scale-[1.21]"),
      },
      ...(connectionsOn || (externalModels?.length ?? 0) > 0
        ? [
            {
              value: CONNECTED_TAB,
              label: t("composerModelPicker.tabs.connected"),
              icon: glyph(CloudIcon, "scale-[1.2]"),
            },
          ]
        : []),
      ...makerTabs,
    ];
    const seen = new Set<string>();
    for (const m of externalModels ?? []) {
      if (seen.has(m.providerId)) {
        continue;
      }
      seen.add(m.providerId);
      out.push({
        value: `${EXT_PREFIX}${m.providerId}`,
        label: m.providerName,
        brand: true,
        movable: true,
        logo: providerLogoPath(m.providerType),
        icon: providerLogo(m.providerType, m.providerName, m.providerId),
      });
    }
    const logos = new Map<string, number>();
    for (const t of out) {
      if (t.logo) {
        logos.set(t.logo, (logos.get(t.logo) ?? 0) + 1);
      }
    }
    for (const t of out) {
      if (
        t.value.startsWith(EXT_PREFIX) &&
        t.logo &&
        (logos.get(t.logo) ?? 0) > 1
      ) {
        t.cloudBadge = true;
        // The maker's own mark, so the pair match in size and differ only by the cloud.
        const twin = out.find(
          (m) => m.value.startsWith(MAKER_PREFIX) && m.logo === t.logo,
        );
        if (twin) {
          t.icon = twin.icon;
        }
      }
    }
    const rank = new Map(tabOrder.map((value, index) => [value, index]));
    const pinned = out.filter((t) => !t.movable);
    const movable = out
      .filter((t) => t.movable)
      .map((t, index) => ({ t, index }))
      .sort(
        (a, b) =>
          (rank.get(a.t.value) ?? Number.MAX_SAFE_INTEGER) -
            (rank.get(b.t.value) ?? Number.MAX_SAFE_INTEGER) ||
          a.index - b.index,
      )
      .map(({ t }) => t);
    return [...pinned, ...movable];
  }, [externalModels, makerTabs, connectionsOn, tabOrder, t]);
  const moveTab = (from: string, to: TabDrop) => {
    const order = tabs.filter((t) => t.movable).map((t) => t.value);
    const at = order.indexOf(from);
    if (at < 0 || !order.includes(to.value)) {
      return;
    }
    order.splice(at, 1);
    const target = order.indexOf(to.value) + (to.edge === "after" ? 1 : 0);
    order.splice(target, 0, from);
    setTabOrder(order);
    try {
      localStorage.setItem(TAB_ORDER_KEY, JSON.stringify(order));
    } catch {
      // Unavailable storage: the order holds for this session.
    }
  };

  const chosen = findChosenRow(rows, checkpoint);
  const chosenId = chosen?.id;
  // A pick names the chip at once; the checkpoint follows only once its load lands.
  const [pendingPick, setPending] = useState<Row | null>(null);
  const pending = pane ? null : pendingPick;
  useEffect(() => {
    if (!pending) {
      return;
    }
    if (chosen?.id === pending.id) {
      setPending(null);
      return;
    }
    if (modelLoading) {
      return;
    }
    const timer = setTimeout(() => setPending(null), 1500);
    return () => clearTimeout(timer);
  }, [pending, chosen?.id, modelLoading]);
  const shown = pending ?? chosen;
  const chosenName = browseOnly
    ? undefined
    : (shown?.label ??
      (checkpoint
        ? (missingExternalModel(
            checkpoint,
            externalModels ?? [],
            source?.externalConnections ?? [],
          )?.modelName ?? modelDisplayName(checkpoint))
        : null));
  const chosenMark: Parameters<typeof RowMark>[0]["row"] =
    shown ??
    (isExternalModelId(checkpoint)
      ? { kind: "external" }
      : checkpoint
        ? { kind: "loaded", id: checkpoint }
        : undefined);
  const hasModels =
    !cachedReady ||
    (externalModels?.length ?? 0) > 0 ||
    rows.some((row) => row.tab === DEVICE_TAB);
  const hasDeviceRows = rows.some((row) => row.tab === DEVICE_TAB);
  const [browseDevice, setBrowseDevice] = useState<boolean | null>(null);
  useEffect(() => {
    if (!browseOnly) return;
    if (!open) {
      setBrowseDevice(null);
      return;
    }
    const timer = setTimeout(
      () => setBrowseDevice((known) => known ?? false),
      2000,
    );
    return () => clearTimeout(timer);
  }, [browseOnly, open]);
  useEffect(() => {
    if (browseOnly && open && cachedReady) {
      setBrowseDevice((known) => known ?? hasDeviceRows);
    }
  }, [browseOnly, open, cachedReady, hasDeviceRows]);
  const viewed =
    tab ??
    (browseOnly
      ? browseDevice
        ? DEVICE_TAB
        : RECOMMENDED_TAB
      : hasModels
        ? ((lastTab && tabs.some((t) => t.value === lastTab)
            ? lastTab
            : null) ??
          (chosen?.tab === RECOMMENDED_TAB ? DEVICE_TAB : chosen?.tab) ??
          DEVICE_TAB)
        : RECOMMENDED_TAB);
  useEffect(() => {
    setOnRecommended(viewed === RECOMMENDED_TAB);
  }, [viewed]);
  const favoriteKeyOf = useCallback(
    (row: Row): string | null => {
      if (row.kind === "external") {
        return pinnedConnected.includes(row.id) ? row.id : null;
      }
      return favoritePinKey(pinned, row.id, row.favoriteQuant);
    },
    [pinned, pinnedConnected],
  );
  const [deviceSort, setDeviceSort] = useState<DeviceSort>("recent");
  const [deviceSortDesc, setDeviceSortDesc] = useState(DEVICE_SORT_DESC.recent);
  const [connectedSort, setConnectedSort] = useState<ConnectedSort>("provider");
  const [connectedModality, setConnectedModality] =
    useState<ConnectedModality>("all");
  const catalogVersion = useSyncExternalStore(
    subscribeModelCatalog,
    modelCatalogVersion,
  );
  const connectedMatches = useCallback(
    (row: Row) => {
      if (connectedModality === "all") {
        return true;
      }
      const provider = providers.find(
        (p) => `${EXT_PREFIX}${p.id}` === row.tab,
      );
      const marks = connectedModelMarks({
        providerType: row.providerType,
        modelId: parseExternalModelId(row.id)?.modelId ?? row.label,
        baseUrl: provider?.baseUrl ?? null,
        apiType: provider?.apiType,
      });
      return connectedModality === "vision"
        ? marks.vision
        : marks.capabilities.imageGen;
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the marks read catalog state a provider sync writes later.
    [connectedModality, providers, catalogVersion],
  );
  // Stamped here too: the header picker that used to record chat loads is gone from Chat.
  const loadTimes = useModelLoadTimes(
    loadStampId(checkpoint, isExternalModelId(checkpoint) || source?.loaded),
  );
  const sizeFilter = formatFilter === "mlx" || formatFilter === "safetensors";
  // Not shownRows: the fit filter reads these, so a hidden row would lose its size.
  const hubSizes = useHubRepoSizes(
    useMemo(
      () =>
        hubSizeIds(hubResults, recommended, (r) =>
          isMlxId(r.id, hasMlxCardTag(r)),
        ),
      [hubResults, recommended],
    ),
    open && viewed === RECOMMENDED_TAB,
  );
  // A plain checkpoint's size comes from the listing; MLX needs its file listing.
  const hubListedSizes = useMemo(() => {
    const map = new Map<string, number>();
    for (const r of hubResults) {
      if (
        !r.isGguf &&
        r.estimatedSizeBytes &&
        !isMlxId(r.id, hasMlxCardTag(r))
      ) {
        map.set(r.id.toLowerCase(), r.estimatedSizeBytes);
      }
    }
    return map;
  }, [hubResults]);
  const hubHits = useMemo(
    () =>
      new Map(
        hubResults.map((r) => [
          r.id.toLowerCase(),
          { tags: r.tags, pipelineTag: r.pipelineTag },
        ]),
      ),
    [hubResults],
  );
  const hubSizeOf = useCallback(
    (id: string): number | undefined => {
      const key = id.toLowerCase();
      return hubSizes.get(key) || hubListedSizes.get(key);
    },
    [hubSizes, hubListedSizes],
  );
  // Non-GGUF loads cannot offload: past the device is "exceeds".
  const hubCheckpointFit = useMemo(() => {
    const map = new Map<string, PickerFitStatus>();
    for (const r of hubResults) {
      if (r.isGguf) {
        continue;
      }
      const id = r.id.toLowerCase();
      const bytes = hubSizeOf(id);
      // curatedSizeBytes outranks hfModelFitsDevice's 0.4 B/param MLX estimate.
      const mlx = isMlxId(r.id, hasMlxCardTag(r));
      const fits = bytes
        ? searchRowFitsDevice(
            {
              id: r.id,
              totalParams: r.totalParams,
              estimatedSizeBytes: bytes,
              curatedSizeBytes: mlx ? bytes : undefined,
              quantMethod: r.quantMethod,
            },
            {
              isGguf: false,
              gpu: gpuInfo,
              inferenceGpu,
              taskScoped: false,
              budgetFraction,
            },
          )
        : hubCheckpointFits.get(id);
      if (fits === false) {
        map.set(id, "exceeds");
      }
    }
    return map;
  }, [
    hubResults,
    hubSizeOf,
    hubCheckpointFits,
    gpuInfo,
    inferenceGpu,
    budgetFraction,
  ]);
  const foundRows = useMemo(() => {
    // Discover rows are the Hub's answer to this very query ("google" finds unsloth/gemma-*).
    const hubAnswered =
      viewed === RECOMMENDED_TAB &&
      hubQuery !== "" &&
      hubQuery === query.trim() &&
      hubResults.length > 0;
    const found = filterRows(
      rows,
      viewed,
      query,
      isFavorite,
      hubAnswered ? (row) => row.kind === "hub" : undefined,
    );
    if (viewed === RECOMMENDED_TAB) {
      return found.filter((row) => {
        if (!matchesFormat(row, formatFilter)) {
          return false;
        }
        if (
          !fitOnDeviceOnly ||
          row.kind !== "hub" ||
          row.onDevice ||
          row.id === chosenId
        ) {
          return true;
        }
        if (hubCheckpointFits.has(row.id.toLowerCase())) {
          return !hubCheckpointFit.has(row.id.toLowerCase());
        }
        const fit = hubFit.get(row.id.toLowerCase());
        return !isOverBudget(fit) || (fit === "ram" && noGpu);
      });
    }
    const lastLoaded = (row: Row) => loadedAt(loadTimes, row.id);
    if (viewed === CONNECTED_TAB) {
      return sortConnectedRows(
        found.filter(connectedMatches),
        isFavorite,
        lastLoaded,
        connectedSort,
      );
    }
    if (viewed.startsWith(EXT_PREFIX)) {
      return sortConnectedRows(found, isFavorite, lastLoaded);
    }
    const favoritesFirst = (list: Row[]) =>
      [...list].sort((a, b) => Number(isFavorite(b)) - Number(isFavorite(a)));
    // A maker's tab reads like On Device's default: favorites, then last loaded or downloaded.
    if (viewed.startsWith(MAKER_PREFIX)) {
      return favoritesFirst(sortDeviceRows(found, "recent", lastLoaded));
    }
    if (viewed !== DEVICE_TAB) {
      return found;
    }
    const sorted = sortDeviceRows(
      found.filter((row) => matchesFormat(row, deviceFormat)),
      deviceSort,
      lastLoaded,
      deviceSortDesc,
    );
    return deviceSort === "recent" && deviceSortDesc === DEVICE_SORT_DESC.recent
      ? favoritesFirst(sorted)
      : sorted;
  }, [
    rows,
    viewed,
    query,
    hubQuery,
    hubResults.length,
    isFavorite,
    formatFilter,
    deviceFormat,
    deviceSort,
    deviceSortDesc,
    connectedSort,
    connectedMatches,
    loadTimes,
    fitOnDeviceOnly,
    hubFit,
    hubCheckpointFits,
    hubCheckpointFit,
    noGpu,
    chosenId,
  ]);
  const [collapsedSections, setCollapsedSections] = useState<
    ReadonlySet<string>
  >(() => new Set());
  const sectionKey = (section: string) => `${viewed}:${section}`;
  const toggleSection = (section: string) => {
    const key = sectionKey(section);
    setCollapsedSections((prev) => {
      const next = new Set(prev);
      if (!next.delete(key)) {
        next.add(key);
      }
      return next;
    });
  };
  const jumpTo = (section: ListSection) => {
    setCollapsedSections((prev) => {
      const next = new Set(prev);
      next.delete(sectionKey(section));
      return next;
    });
    // Two frames, so an expanded section has rendered before it scrolls into view.
    requestAnimationFrame(() =>
      requestAnimationFrame(() =>
        listRef.current
          ?.querySelector(`[data-section="${section}"]`)
          ?.scrollIntoView({ behavior: "smooth", block: "start" }),
      ),
    );
  };
  const listSections = useMemo<ListSection[]>(() => {
    if (viewed === DEVICE_TAB) {
      const present = new Set(foundRows.map((row) => row.section));
      present.add("fineTuned");
      present.add("custom");
      return orderBySection(
        [...present]
          .filter((section): section is ListSection => Boolean(section))
          .map((section) => ({ section })),
      ).map(({ section }) => section);
    }
    if (viewed === RECOMMENDED_TAB && npuCatalog) {
      const npuShown =
        foundRows.some((row) => row.section === "npu") ||
        (npuNoticeShown(npuCatalog) && !query);
      return npuShown ? ["npu", "recommended"] : [];
    }
    return [];
  }, [foundRows, viewed, query, npuCatalog]);
  const shownRows = useMemo(() => {
    const found = foundRows;
    if (listSections.length > 0) {
      return orderBySection(found).filter(
        (row) =>
          !(row.section && collapsedSections.has(`${viewed}:${row.section}`)),
      );
    }
    if (viewed === CONNECTED_TAB) {
      return connectedSort === "name"
        ? found
        : found.filter((row) => !collapsedSections.has(`${viewed}:${row.tab}`));
    }
    if (viewed !== FAVORITES_TAB) {
      return found;
    }
    const rank = (row: Row) => {
      const key = favoriteKeyOf(row);
      return row.kind === "external"
        ? pinned.length + pinnedConnected.indexOf(key ?? "")
        : pinned.indexOf(key ?? "");
    };
    return expandQuantFavorites(found, pinned).sort(
      (a, b) => rank(a) - rank(b),
    );
  }, [
    viewed,
    favoriteKeyOf,
    pinned,
    pinnedConnected,
    listSections,
    collapsedSections,
    foundRows,
    connectedSort,
  ]);
  const customFolders = useCustomFolders({
    enabled: open && viewed === DEVICE_TAB,
    prefetch,
    onFoldersChange: source?.onFoldersChange,
  });
  const favoriteDragOrder = (connected: boolean) =>
    shownRows
      .filter((row) => (row.kind === "external") === connected)
      .map(favoriteKeyOf)
      .filter((key): key is string => key !== null);
  const localFavoriteDrag = usePinnedRowDrag({
    scope: "composer-favorites",
    order: () => favoriteDragOrder(false),
    onDrop: (fromKey, drop) => {
      const store = usePinnedModelsStore.getState();
      const anchor = pinDropAnchor(store.pinned, fromKey, drop.key, drop.edge);
      if (!anchor) {
        return;
      }
      store.beginPinnedDrag();
      store.movePinned(fromKey, anchor);
      store.endPinnedDrag(true);
    },
  });
  const connectedFavoriteDrag = usePinnedRowDrag({
    scope: "composer-favorites-connected",
    order: () => favoriteDragOrder(true),
    onDrop: (fromId, drop) => {
      const store = usePinnedConnectedModelsStore.getState();
      const anchor = pinDropAnchor(store.pinned, fromId, drop.key, drop.edge);
      if (!anchor) {
        return;
      }
      store.beginPinnedConnectedDrag();
      store.movePinnedConnected(fromId, anchor);
      store.endPinnedConnectedDrag(true);
    },
  });
  // No thinking controls: nothing to collapse to, whatever the quants.
  const ownsReasoning = !pane || pane.reasoningPane !== undefined;
  const noThinking =
    !modelLoading &&
    !(pane
      ? ownsReasoning && reasoning.supportsReasoning
      : reasoning.supportsReasoning ||
        reasoning.supportsPreserve ||
        reasoning.supportsFast);
  const isExpanded = expanded || !chosenName || noThinking || smallScreen;
  // Stored, so the next pick does not load into the collapsed view. Chat's own choice only.
  useEffect(() => {
    if (!pane && noThinking && !expanded) {
      setExpanded(true);
    }
  }, [pane, noThinking, expanded, setExpanded]);
  useAnimatedListHeight(listEl);

  const resetView = useCallback(() => {
    offerAbort.current?.abort();
    offerAbort.current = null;
    setTabState(null);
    setOffer(null);
    setQuery("");
  }, []);

  // Before the inventory lands there is no row: trust residency, since an image load can release the model.
  const chosenLoaded = pane
    ? pane.loaded === true && Boolean(checkpoint)
    : Boolean(
        chosen?.loaded ||
          (!chosen &&
            checkpoint &&
            !isExternalModelId(checkpoint) &&
            source?.loaded !== false),
      );
  // A load starts collapsed, a resident model keeps its choice, an eject expands and forgets it.
  const residentKey =
    chosenLoaded && checkpoint ? `${checkpoint}\n${activeVariant ?? ""}` : null;
  const sawLoad = useRef(false);
  // modelLoading also covers unloads: only a cycle with a load pick is a fresh load.
  const loadPicked = useChatRuntimeStore((s) => s.loadingModelPick !== null);
  const loadingFresh = pane ? modelLoading : modelLoading && loadPicked;
  // Runs once the load settles, when the store holds the new model's reasoning.
  const closeIfNoThinking = useRef(() => {});
  closeIfNoThinking.current = () => {
    if (!pane && noThinking) {
      setOpen(false);
    }
  };
  useEffect(() => {
    if (modelLoading) {
      if (loadingFresh) {
        sawLoad.current = true;
      }
      return;
    }
    const fresh = sawLoad.current;
    sawLoad.current = false;
    const prev = residentKeyRef.current;
    if (residentKey === prev && !fresh) {
      return;
    }
    residentKeyRef.current = residentKey;
    if (residentKey !== null) {
      setExpanded(useChatRuntimeStore.getState().pickerExpandLoaded);
      if (fresh) {
        closeIfNoThinking.current();
      }
    } else if (prev && !(checkpoint && isExternalModelId(checkpoint))) {
      setExpanded(true);
    }
  }, [residentKey, modelLoading, loadingFresh, checkpoint, setExpanded]);
  // Never loaded, but ejectModel clears a connected pick.
  const chosenExternal =
    !pane && Boolean(checkpoint && isExternalModelId(checkpoint));
  const chosenEjectable = chosenLoaded || chosenExternal;
  // A Compare pane ejects nothing, and the API page only once its load has settled.
  const canEject = !pane || pane.loaded === true;
  const eject = (row: Row) => {
    source?.eject(ejectTargetId(row, chosen?.id, servedId));
  };
  const loadedQuantsOf = (row: Row): string[] => {
    if (!row.loaded) {
      return [];
    }
    if (row.loadedCopies) {
      return row.loadedCopies.map((c) => c.quant.toLowerCase());
    }
    const quant =
      row.loadedQuant ?? (row.id === chosen?.id ? activeVariant : null);
    return quant ? [quant.toLowerCase()] : [];
  };

  const handOff = (row: Row) => {
    openModelCard(row);
  };

  // A Discover repo on disk loads its cached copy; without isDownloaded it stages a download.
  const wholeHubMeta = (row: Row): ModelSelectorChangeMeta => {
    const id = row.id.toLowerCase();
    const device = row.onDevice
      ? rows.find(
          (r) => r.kind === "cached" && !r.partial && r.id.toLowerCase() === id,
        )
      : undefined;
    return device
      ? cachedMeta(device)
      : {
          source: "hub",
          isLora: false,
          isGguf: false,
          isDownloaded: Boolean(row.onDevice),
        };
  };

  const pickSeq = useRef(0);
  const supersede = () => {
    pickSeq.current += 1;
    return pickSeq.current;
  };

  // Close, tab change or unmount abandons a resolving quant; not pickSeq, so an NPU download still loads.
  const resolveGen = useRef(0);
  const pickQuantRow = async (
    row: Row,
    target: QuantTarget,
    seq: number,
    gen: number,
    listing?: Awaited<ReturnType<typeof rowQuants>>,
  ) => {
    if (!source) {
      return;
    }
    const {
      quants: list,
      defaultVariant,
      mlx,
      hasVision,
    } = listing ?? (await rowQuants(target));
    if (pickSeq.current !== seq || resolveGen.current !== gen) {
      return;
    }
    const fetched = list.filter((v) => v.downloaded === true);
    const favorite = row.favoriteQuant?.toLowerCase();
    const quant =
      (favorite && list.find((v) => v.quant.toLowerCase() === favorite)) ||
      chooseQuant(target.remote && fetched.length > 0 ? fetched : list, [
        row.loadedQuant,
        defaultVariant,
      ]);
    // A plain MLX snapshot has no precision folders: it loads as one checkpoint.
    if (row.kind === "cached" && !(mlx && quant)) {
      if (row.id !== chosen?.id) {
        setPending(row);
      }
      source.onPick(row.id, cachedMeta(row));
      return;
    }
    if (!quant) {
      handOff(row);
      return;
    }
    if (quant.is_strata_ple) {
      toast.info(t("composerModelPicker.status.strataPle"));
      return;
    }
    if (row.id !== chosen?.id) {
      setPending(row);
    }
    source.onPick(
      row.id,
      ggufMeta(
        row,
        quant,
        target.local || quant.downloaded === true,
        !mlx,
        hasVision ?? row.gguf?.has_vision,
      ),
    );
  };

  const toggleOffer = async (
    row: Row,
    target: QuantTarget,
    seq: number,
    retry = false,
  ) => {
    offerAbort.current?.abort();
    offerAbort.current = null;
    if (offer?.key === row.key && !retry) {
      setOffer(null);
      return;
    }
    const abort = new AbortController();
    const updateGeneration = pickerUpdates.generation(row.id);
    const recordOfferUpdates =
      (row.kind === "gguf" ||
        onDeviceMlx(row) ||
        (row.kind === "hub" && row.onDevice === true && row.hub?.isGguf)) &&
      target.remote &&
      target.everyQuant &&
      online &&
      !isHuggingFaceOffline() &&
      !modelDownloading(row.id);
    offerAbort.current = abort;
    setOffer({
      key: row.key,
      quants: null,
      defaultVariant: null,
      failed: false,
      target,
    });
    const mlxRepo =
      (row.kind === "hub" && !row.hub?.isGguf) ||
      (row.kind === "cached" && row.format === "mlx");
    const pickWhole = () => {
      if (pickSeq.current !== seq || !source) {
        return;
      }
      setOffer(null);
      if (row.id !== chosen?.id) {
        setPending(row);
      }
      source.onPick(
        row.id,
        row.kind === "cached" ? cachedMeta(row) : wholeHubMeta(row),
      );
      resetView();
    };
    try {
      const {
        quants: list,
        defaultVariant,
        mlx,
        hasVision,
      } = await rowQuants(target, abort.signal);
      if (abort.signal.aborted) {
        return;
      }
      if (!mlx && list.length > 0) {
        noteListedFit(row.id, list);
      }
      // A folder listing leaves an MLX repo's root weights unchecked.
      if (recordOfferUpdates) {
        pickerUpdates.record(row.id, list, updateGeneration, onDeviceMlx(row));
      }
      if (mlxRepo && !(mlx && list.length > 0)) {
        pickWhole();
        return;
      }
      if (list.length === 1 && !list[0].is_strata_ple) {
        if (pickSeq.current === seq) {
          setOffer(null);
          pickOfferQuant(row, list[0], !mlx, hasVision);
        }
        return;
      }
      setOffer((now) =>
        now?.key === row.key
          ? {
              key: row.key,
              quants: list,
              defaultVariant,
              failed: false,
              mlx,
              hasVision,
              target,
            }
          : now,
      );
    } catch (err) {
      if (abort.signal.aborted) {
        return;
      }
      if (mlxRepo) {
        pickWhole();
        return;
      }
      setOffer((now) =>
        now?.key === row.key
          ? {
              ...now,
              quants: [],
              failed: true,
              error: describeVariantListingError(err, {
                timedOut: t("composerModelPicker.quants.timedOut"),
                failed: t("composerModelPicker.quants.loadFailed"),
              }),
            }
          : now,
      );
    } finally {
      if (offerAbort.current === abort) {
        offerAbort.current = null;
      }
    }
  };
  useEffect(
    () => () => {
      resolveGen.current += 1;
      offerAbort.current?.abort();
    },
    [],
  );
  // A listing still in flight at close or tab change must not pick (and download) its lone quant.
  // biome-ignore lint/correctness/useExhaustiveDependencies: `open` and `viewed` are the triggers.
  useEffect(() => {
    resolveGen.current += 1;
    offerAbort.current?.abort();
    offerAbort.current = null;
    setOffer((now) => (now && now.quants === null ? null : now));
  }, [open, viewed]);

  const pickOfferQuant = (
    row: Row,
    variant: GgufVariantDetail,
    isGguf = true,
    hasVision?: boolean,
  ) => {
    if (!source) {
      return;
    }
    if (row.id !== chosen?.id) {
      setPending(row);
    }
    supersede();
    source.onPick(
      row.id,
      ggufMeta(
        row,
        variant,
        variant.downloaded === true,
        isGguf,
        hasVision ?? row.gguf?.has_vision,
      ),
    );
    resetView();
  };

  const pickNpu = (row: Row, model: NpuModel, seq: number) => {
    if (!(source && npuCatalog) || model.id in npuCatalog.downloads) {
      return;
    }
    const meta = {
      source: "local",
      isLora: false,
      isDownloaded: true,
    } as const;
    if (model.local?.problem) {
      toast.error(t("composerModelPicker.toasts.npuLoadFailed"), {
        description: model.local.problem,
      });
      return;
    }
    if (model.downloaded) {
      if (row.id !== chosen?.id) {
        setPending(row);
      }
      source.onPick(model.model_path, meta);
      resetView();
      return;
    }
    if (source.downloadsDisabled) {
      source.onPick(model.model_path, { ...meta, isDownloaded: false });
      resetView();
      return;
    }
    const before = useChatRuntimeStore.getState().params.checkpoint;
    void npuCatalog.download(model).then((done) => {
      const now = useChatRuntimeStore.getState();
      // A model picked while this downloaded is the user's newer choice; keep it.
      if (
        done &&
        pickSeq.current === seq &&
        now.params.checkpoint === before &&
        !now.loadingModelPick
      ) {
        source.onPick(model.model_path, meta);
      }
    });
  };

  // On Device only: Discover's own offer already lists a partial quant.
  const partialsOf = (row: Row) =>
    row.tab === DEVICE_TAB && !row.partial && viewed !== RECOMMENDED_TAB
      ? (devicePartials.get(row.inventoryKey ?? row.key) ?? NO_QUANTS)
      : NO_QUANTS;
  const variantCount = (row: Row) =>
    (deviceQuants.get(row.inventoryKey ?? row.key)?.length ?? 0) +
    partialsOf(row).length;

  // The disk read cannot see newer uploads: an open quant list asks the Hub once, as the header picker did.
  const updatesReadAt = useRef(new Map<string, object>());
  const updateEpoch = useMemo(
    () => ({ quantsEpoch, scanVersion }),
    [quantsEpoch, scanVersion],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: raw quant lists and expansion state trigger the read.
  useEffect(() => {
    if (!open || !online) {
      return;
    }
    const queue = shownRows.filter(
      (row) =>
        row.kind === "gguf" &&
        !row.favoriteQuant &&
        (diskQuants.get(row.key)?.length ?? 0) + partialsOf(row).length > 1 &&
        quantsOpenFor(row.key) &&
        pickerUpdates.canScan(row.id) &&
        updatesReadAt.current.get(row.key) !== updateEpoch,
    );
    if (queue.length === 0) {
      return;
    }
    let live = true;
    void readBounded(
      queue,
      QUANT_READ_WORKERS,
      async (row) => {
        await scanRowUpdates(row, () => live, {
          onReadStart: () => {
            updatesReadAt.current.set(row.key, updateEpoch);
          },
        });
      },
      () => undefined,
      () => live,
    );
    return () => {
      live = false;
    };
  }, [
    open,
    shownRows,
    diskQuants,
    devicePartials,
    expandQuantizations,
    quantsOpenByRow,
    online,
    updateEpoch,
  ]);

  const downloadUnloadableMlx = (row: Row) => {
    const note = t("composerModelPicker.toasts.mlxMacOnly");
    resetView();
    // On Device rows carry no onDevice flag, and a local row's id is a path: only a Hub repo not yet on
    // disk, or a cached partial to resume, starts a download.
    const downloads =
      (row.kind === "hub" && !row.onDevice) ||
      (row.kind === "cached" && row.partial === true);
    if (!downloads) {
      toast.info(t("composerModelPicker.toasts.alreadyDownloaded", { model: row.label }), {
        description: note,
      });
      return;
    }
    void downloadManager
      .requestStart({
        kind: "model",
        repoId: row.id,
        variant: null,
        expectedBytes: hubSizeOf(row.id) ?? 0,
        callerToast: {
          title: t("composerModelPicker.toasts.downloading", { model: row.label }),
          description: note,
        },
      })
      .then((outcome) => {
        if (outcome === "busy") {
          toast.info(t("composerModelPicker.toasts.alreadyDownloading", { model: row.label }), {
            description: note,
          });
        } else if (outcome === "error") {
          toast.error(t("composerModelPicker.toasts.downloadFailed", { model: row.label }));
        }
      });
  };

  const pick = async (row: Row) => {
    if (!source) {
      return;
    }
    if (row.format === "mlx" && !servesMlx) {
      downloadUnloadableMlx(row);
      return;
    }
    if (row.kind === "local" && row.lora?.isStrataPle) return;
    const seq = supersede();
    if (row.npu) {
      pickNpu(row, row.npu, seq);
      return;
    }
    const target = quantTarget(row);
    const offerAll =
      target !== null &&
      row.kind === "gguf" &&
      useChatRuntimeStore.getState().showAllQuantizations;
    // Discover always offers its quants, even with one on disk: that one is ticked, not loaded unasked.
    // A cached MLX repo offers its precisions, as the header picker did; a plain snapshot loads whole.
    if (
      target &&
      !row.favoriteQuant &&
      (row.kind === "cached" ||
        offerAll ||
        (target.remote && (row.kind === "hub" || !row.onDevice)))
    ) {
      await toggleOffer(
        row,
        // Every quant: a cached partial listed alone would be auto-picked, resuming its download.
        offerAll || row.onDevice || row.kind === "hub"
          ? { ...target, remote: true, everyQuant: true }
          : target,
        seq,
      );
      return;
    }
    if (!row.favoriteQuant && variantCount(row) > 1) {
      setQuantsOpenByRow((prev) => {
        const next = new Map(prev);
        const open = next.get(row.key) ?? expandQuantizations;
        next.delete(row.key);
        next.set(row.key, !open);
        writeQuantsOpen(next);
        return next;
      });
      return;
    }
    if (target) {
      setResolving(row.key);
      const gen = resolveGen.current;
      try {
        await pickQuantRow(
          row,
          // A pinned quant no longer on disk downloads again, as from the header picker.
          row.favoriteQuant && row.kind === "gguf"
            ? { ...target, remote: true, everyQuant: true }
            : target,
          seq,
          gen,
        );
      } catch {
        const onDisk = await favoriteListingOnDisk(row, target);
        if (pickSeq.current !== seq || resolveGen.current !== gen) {
          return;
        }
        if (onDisk) {
          // With the listing in hand nothing awaits after the staleness check above.
          await pickQuantRow(row, target, seq, gen, onDisk);
          resetView();
          return;
        }
        if (row.kind === "cached") {
          source.onPick(row.id, cachedMeta(row));
          resetView();
        } else {
          handOff(row);
        }
        return;
      } finally {
        setResolving((now) => (now === row.key ? null : now));
      }
      if (pickSeq.current === seq) {
        resetView();
      }
      return;
    }
    if (row.id !== chosen?.id) {
      setPending(row);
    }
    if (row.kind === "external") {
      source.onPick(row.id, { source: "external", isLora: false });
    } else if (row.kind === "local" && row.lora) {
      source.onPick(row.id, loraMeta(row.lora));
    } else if (row.kind === "cached") {
      source.onPick(row.id, cachedMeta(row));
    } else if (row.kind === "loaded") {
      source.onPick(row.id, residentMeta(row));
    } else if (row.kind === "hub") {
      source.onPick(row.id, wholeHubMeta(row));
    }
    resetView();
  };

  const toggleFavorite = async (row: Row) => {
    if (row.kind === "external") {
      togglePinnedConnected(row.id);
      return;
    }
    const pinnedKey = row.favoriteQuant ? favoriteKeyOf(row) : null;
    if (pinnedKey) {
      const at = pinnedKey.indexOf("::");
      togglePinned(pinnedKey.slice(0, at), pinnedKey.slice(at + 2));
      return;
    }
    const target =
      row.kind === "gguf" && !isFavorite(row) ? quantTarget(row) : null;
    if (!target || variantCount(row) > 1) {
      toggleRepoPinned(row.id);
      return;
    }
    const quant =
      row.loadedQuant ??
      (row.id === chosen?.id ? activeVariant : null) ??
      (await rowQuants(target)
        .then(
          ({ quants: list, defaultVariant }) =>
            chooseQuant(list, [defaultVariant])?.quant,
        )
        .catch(() => undefined));
    togglePinned(row.id, quant ?? undefined);
  };

  const configResident =
    configTarget !== null &&
    [checkpoint, source?.activeModelCheckpoint].some(
      (selectedId) =>
        selectedId != null &&
        modelConfigTargetIsResident({
          target: configTarget,
          selectedId,
          activeGgufVariant: activeVariant,
          loaded: source?.loaded ?? false,
        }),
    );

  const triggerRef = useRef<HTMLButtonElement>(null);
  const [openSide, setOpenSide] = useState(side);
  const [alignOffset, setAlignOffset] = useState(0);
  const [pickerZoomOutState, setPickerZoomOutState] = useState(1);
  const [pickerMinBase, setPickerMinBase] = useState(440);
  const pickerSize = useModelPickerSizeStore((s) => s.size);
  const [panel, setPanel] = useState<HTMLDivElement | null>(null);
  const [dropOffset, setDropOffset] = useState(PICKER_GAP);
  const dropsDown = openSide === "bottom";
  // Layout effect: the first painted frame must already have the measured offset.
  useLayoutEffect(() => {
    if (!(open && dropsDown && panel)) {
      return;
    }
    const place = () => {
      const rect = triggerRef.current?.getBoundingClientRect();
      if (rect) {
        setDropOffset(
          pickerDropOffset(rect.bottom, panel.offsetHeight, window.innerHeight),
        );
      }
    };
    place();
    const observer = new ResizeObserver(place);
    observer.observe(panel);
    window.addEventListener("resize", place);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", place);
    };
  }, [open, dropsDown, panel]);
  // The open-time rect is stale once the trigger moves or lays out late.
  useEffect(() => {
    const trigger = triggerRef.current;
    if (!(open && panel && trigger)) {
      return;
    }
    const place = () => {
      const rect = trigger.getBoundingClientRect();
      if (rect.width === 0 || panel.offsetWidth === 0) {
        return;
      }
      setAlignOffset(
        pickerAlignOffset(align, rect, panel.offsetWidth, window.innerWidth),
      );
    };
    place();
    const observer = new ResizeObserver(place);
    observer.observe(panel);
    observer.observe(trigger);
    observer.observe(trigger.closest("form") ?? document.body);
    window.addEventListener("resize", place);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", place);
    };
  }, [open, panel, align]);
  const onOpenChange = (next: boolean) => {
    setOpen(next);
  };
  // During render, so an opening paints fresh however it was opened.
  const [seenOpen, setSeenOpen] = useState(open);
  if (open !== seenOpen) {
    setSeenOpen(open);
    setConfigTarget(null);
    if (open) {
      // Here, not in onOpenChange: the shortcut, tour and the Hub's Run open it from outside.
      const trigger = triggerRef.current;
      const rect = trigger?.getBoundingClientRect() ?? null;
      setOpenSide(pickerSide(side, rect, window.innerHeight));
      setDropOffset(PICKER_GAP);
      const scale = trigger
        ? Number.parseFloat(
            getComputedStyle(trigger).getPropertyValue("--ui-space-scale"),
          ) || 1
        : 1;
      const zoomOut = pickerZoomOut(
        window.innerWidth,
        window.outerWidth,
        isTauri
          ? interfaceScaleToZoom(useInterfaceScaleStore.getState().scale)
          : null,
      );
      setPickerZoomOutState(zoomOut);
      setPickerMinBase(
        pickerMinHeight(window.innerWidth, window.innerHeight, zoomOut),
      );
      setAlignOffset(
        pickerAlignOffset(
          align,
          rect,
          pickerWidth(
            window.innerWidth,
            (scale * pickerSize.scale) / 100,
            zoomOut,
            pickerSize.width,
          ),
          window.innerWidth,
        ),
      );
      resetView();
      setActive(0);
      highlightRef.current = false;
      setHighlightState(false);
    }
  }
  // After the reset above, so a request that opened the picker lands on its settings.
  const configRequest = open ? (source?.configRequest ?? null) : null;
  const [adoptedRequestId, setAdoptedRequestId] = useState<string | null>(null);
  if (configRequest && adoptedRequestId !== configRequest.requestId) {
    setAdoptedRequestId(configRequest.requestId);
    setConfigTarget(
      modelConfigTarget(
        configRequest.id,
        configRequest.meta,
        configRequest.displayName,
      ),
    );
    setConfigFocus(configRequest.focus ?? null);
    setConfigStandalone(configRequest.standalone === true);
  }
  const onConfigRequestAdopted = source?.onConfigRequestAdopted;
  useEffect(() => {
    if (configRequest && adoptedRequestId === configRequest.requestId) {
      onConfigRequestAdopted?.(configRequest.requestId);
    }
  }, [configRequest, adoptedRequestId, onConfigRequestAdopted]);

  // A new search or tab restarts the highlight; declared before the effect that seats `active`.
  // biome-ignore lint/correctness/useExhaustiveDependencies: `query` and `viewed` are the triggers.
  useEffect(() => {
    setHighlight(false);
  }, [query, viewed, setHighlight]);

  useEffect(() => {
    if (!isExpanded) {
      return;
    }
    // Rows paging in under the pointer must not move the highlight.
    if (highlightRef.current) {
      return;
    }
    // Discover is a browse list: it opens at its top, not scrolled to the chosen model.
    const at =
      viewed === RECOMMENDED_TAB
        ? -1
        : shownRows.findIndex((row) => row.id === chosen?.id);
    setActive(at >= 0 ? at : 0);
  }, [isExpanded, shownRows, chosen?.id, viewed]);

  useEffect(() => {
    if (!isExpanded) {
      return;
    }
    listRef.current
      ?.querySelector<HTMLElement>(`[data-row-index="${active}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [active, isExpanded]);

  const navNeighbour = (from: Element | null | undefined, dir: 1 | -1) => {
    const items = Array.from(
      listRef.current?.querySelectorAll<HTMLElement>(
        "[data-row-index], [data-quant-option]:not(:disabled)",
      ) ?? [],
    );
    const at = from ? items.indexOf(from as HTMLElement) : -1;
    return at < 0 ? undefined : items[at + dir];
  };
  const navFrom = (from: HTMLElement, dir: 1 | -1) => {
    const next = navNeighbour(from, dir);
    if (!next) {
      return;
    }
    const rowIndex = next.dataset.rowIndex;
    if (rowIndex === undefined) {
      next.focus();
      return;
    }
    setActive(Number(rowIndex));
    setHighlight(true);
    (searchRef.current ?? next).focus();
  };

  // Through a ref: a key pressed before the search commits runs after the re-render.
  const navKeyRef = useRef<(key: NavKey) => void>(() => undefined);
  navKeyRef.current = (key) => {
    if (key === "ArrowDown" || key === "ArrowUp") {
      if (highlightRef.current) {
        const quant = navNeighbour(
          listRef.current?.querySelector(`[data-row-index="${active}"]`),
          key === "ArrowDown" ? 1 : -1,
        );
        if (quant && quant.dataset.rowIndex === undefined) {
          quant.focus();
          return;
        }
        setActive((i) =>
          key === "ArrowDown"
            ? Math.min(shownRows.length - 1, i + 1)
            : Math.max(0, i - 1),
        );
      }
      setHighlight(true);
    } else {
      const row = shownRows[active];
      if (row) {
        pick(row);
      }
    }
  };
  const onSearchNavKey = useCallback(
    (key: NavKey) => navKeyRef.current(key),
    [],
  );

  const expand = () => {
    toggleExpanded(true);
    requestAnimationFrame(() => searchRef.current?.focus());
  };

  const showEffort =
    ownsReasoning && reasoning.isEffort && reasoning.levels.length > 1;
  const showThinkingSwitch =
    ownsReasoning && reasoning.supportsReasoning && !showEffort;
  const showFastSwitch = !pane && reasoning.supportsFast && !showEffort;
  const showPreserve = !pane && reasoning.supportsPreserve;
  const reasoningChip = ownsReasoning ? reasoning.chipLabel : null;
  const hasFoot =
    showThinkingSwitch || showPreserve || showEffort || showFastSwitch;

  const connectFrom = (providerType?: string) => {
    setOpen(false);
    useSettingsDialogStore
      .getState()
      .openConnectionSettings(newConnectionRequest(providerType));
  };
  const emptyCopy = (): {
    title: string;
    hint?: string;
    actions?: {
      label: string;
      icon?: ReactNode;
      primary?: boolean;
      row: 0 | 1;
      run: () => void;
    }[];
  } => {
    if (
      viewed === CONNECTED_TAB &&
      !query &&
      (externalModels?.length ?? 0) === 0
    ) {
      return {
        title: t("composerModelPicker.empty.noConnected"),
        hint: t("composerModelPicker.empty.noConnectedHint"),
        actions: [
          {
            label: t("composerModelPicker.empty.addConnection"),
            primary: true,
            row: 0,
            run: () => connectFrom(),
          },
          // Agents settings are the owner's, so a managed account is not offered them.
          ...(isOwner
            ? [
                {
                  label: t("composerModelPicker.empty.connectAgent"),
                  icon: (
                    <HugeiconsIcon
                      icon={BotIcon}
                      strokeWidth={1.75}
                      className="size-4"
                    />
                  ),
                  row: 0 as const,
                  run: () => {
                    setOpen(false);
                    useSettingsDialogStore.getState().openDialog("agents");
                  },
                },
              ]
            : []),
          ...DEFAULT_PROVIDERS.map((provider) => ({
            label: t(provider.labelKey),
            icon: providerLogo(provider.type),
            row: 1 as const,
            run: () => connectFrom(provider.connect),
          })),
        ],
      };
    }
    if (query) {
      return {
        title: t("composerModelPicker.empty.noMatches"),
        hint: t("composerModelPicker.empty.noMatchesHint", { query }),
      };
    }
    if (viewed === FAVORITES_TAB) {
      return {
        title: t("composerModelPicker.empty.noFavorites"),
        hint: t("composerModelPicker.empty.noFavoritesHint"),
      };
    }
    if (viewed === DEVICE_TAB) {
      return {
        title: t("composerModelPicker.empty.noDevice"),
        hint: t("composerModelPicker.empty.noDeviceHint"),
        actions: [
          {
            label: t("composerModelPicker.tabs.discover"),
            icon: (
              <HugeiconsIcon
                icon={DashboardCircleIcon}
                strokeWidth={1.75}
                className="size-4"
              />
            ),
            primary: true,
            row: 0,
            run: () => {
              setOpen(false);
              void navigate({ to: "/hub", search: { tab: "discover" } });
            },
          },
        ],
      };
    }
    if (
      viewed === RECOMMENDED_TAB &&
      formatFilter === "safetensors" &&
      chatOnlyKnown
    ) {
      return {
        title: t("composerModelPicker.empty.noModels"),
        hint: servesMlx
          ? t("composerModelPicker.empty.ggufMlxOnly")
          : t("composerModelPicker.empty.ggufOnly"),
      };
    }
    return { title: t("composerModelPicker.empty.noModels") };
  };

  const chipLabel = chosenName ?? pane?.placeholder ?? t("composerModelPicker.chip.selectModel");
  const chosenVariant = browseOnly ? undefined : shown?.variant;
  const formatDetail =
    activeVariant && chosenLoaded && !pending
      ? `${loadedIsMlx ? "MLX" : "GGUF"} · ${activeVariant}`
      : null;
  const loadedDetail =
    (!pane || pane.loaded) && loadedModels.length > 1
      ? t("composerModelPicker.chip.modelsLoaded", { count: loadedModels.length })
      : null;
  const loadedLlamaExtraArgs = useChatRuntimeStore((s) => s.loadedLlamaExtraArgs);
  const loraNames =
    !pane && chosenLoaded && !pending
      ? attachedLoraAdapters(loadedLlamaExtraArgs).map((a) => loraAdapterLabel(a.path))
      : [];
  const attachedLoraDetail =
    loraNames.length > 0 ? `LoRA: ${loraNames.join(", ")}` : null;
  const loraChip =
    loraNames.length > 0 ? (
      <span
        className="composer-model-chip-detail shrink-0 rounded-full bg-primary/10 px-1.5 text-ui-11 font-medium text-primary"
        data-composer-lora-indicator=""
        aria-label={attachedLoraDetail ?? undefined}
      >
        {loraNames.length > 1 ? `+${loraNames.length} LoRA` : "+ LoRA"}
      </span>
    ) : null;
  const chipDetail =
    [chosenVariant, formatDetail, loadedDetail, attachedLoraDetail]
      .filter(Boolean)
      .join(" · ") ||
    undefined;
  const [chipTipOpen, setChipTipOpen] = useState(false);
  const modelPickerShortcut = useShortcutLabel("openModelPicker");
  const effortTip = showEffort && !(modelLoading || pending);
  const chipTip = effortTip || chipDetail !== undefined;
  const chipIconOnly = () => {
    const label = triggerRef.current?.querySelector(".composer-model-chip-name");
    return label instanceof HTMLElement && getComputedStyle(label).display === "none";
  };
  const ejectsAll = loadedModels.length > 1;

  // A favorite precision folder lists from disk when the Hub refuses the repo, as a GGUF favorite's quant does.
  const favoriteListingOnDisk = async (row: Row, target: QuantTarget) => {
    const favorite = row.favoriteQuant?.toLowerCase();
    if (!favorite || !onDeviceMlx(row)) {
      return null;
    }
    const onDisk = await rowQuants({
      ...target,
      remote: false,
      everyQuant: false,
    }).catch(() => null);
    return onDisk?.mlx &&
      onDisk.quants.some((v) => v.quant.toLowerCase() === favorite)
      ? onDisk
      : null;
  };

  const settingsMeta = async (
    row: Row,
  ): Promise<ModelSelectorChangeMeta | null> => {
    const target = quantTarget(row);
    const mlxRepo =
      (row.kind === "hub" && !row.hub?.isGguf) ||
      (row.kind === "cached" && row.format === "mlx");
    if (target) {
      const listed = (t: QuantTarget) =>
        rowQuants(t).catch((err: unknown) => {
          if (mlxRepo) {
            return null;
          }
          throw err;
        });
      // A complete cached snapshot with no precision folder on disk is one checkpoint: skip the Hub listing.
      let listing =
        row.kind === "cached" && !row.partial && !row.favoriteQuant
          ? await listed({ ...target, remote: false, everyQuant: false })
          : undefined;
      if (listing === undefined || listing?.mlx) {
        listing =
          (await listed(
            // As a pick: a pinned quant is resolved even once it is gone from disk; Discover lists every precision.
            (row.favoriteQuant && row.kind === "gguf") ||
              (row.kind === "hub" && mlxRepo)
              ? { ...target, remote: true, everyQuant: true }
              : target,
          )) ?? listing;
      }
      listing ??= await favoriteListingOnDisk(row, target);
      if (listing) {
        const { quants: list, defaultVariant, mlx, hasVision } = listing;
        const favorite = row.favoriteQuant?.toLowerCase();
        const quant =
          (favorite && list.find((v) => v.quant.toLowerCase() === favorite)) ||
          chooseQuant(list, [
            row.loadedQuant,
            row.id === chosen?.id ? activeVariant : null,
            defaultVariant,
          ]);
        if (quant && (mlx || row.kind !== "cached")) {
          return ggufMeta(
            row,
            quant,
            target.local || quant.downloaded === true,
            !mlx,
            hasVision ?? row.gguf?.has_vision,
          );
        }
      }
      if (!mlxRepo) {
        return null;
      }
      if (row.kind === "hub") {
        return wholeHubMeta(row);
      }
    }
    if (row.kind === "local" && row.lora) {
      return loraMeta(row.lora);
    }
    if (row.npu?.downloaded && !row.npu.local?.problem) {
      return {
        source: "local",
        isLora: false,
        isDownloaded: true,
        contextLength: row.npu.max_context_length,
      };
    }
    if (row.kind === "cached") {
      return cachedMeta(row);
    }
    if (row.kind === "loaded") {
      // A standalone .gguf keys its settings by the bare path, as residentModelConfigTarget does.
      return isStandaloneGgufPath(row.id)
        ? { ...residentMeta(row), ggufVariant: undefined, isGguf: true }
        : residentMeta(row);
    }
    if (row.kind === "hub") {
      return {
        source: "hub",
        isLora: false,
        isDownloaded: Boolean(row.onDevice),
        isGguf: false,
      };
    }
    return null;
  };

  const openModelCard = (row: Row) => {
    setOpen(false);
    void navigate({
      to: "/hub",
      search: {
        tab: row.tab === DEVICE_TAB || row.onDevice ? "downloaded" : "discover",
        model: row.id,
      },
    });
  };

  const openSettings = async (row: Row) => {
    const meta = await settingsMeta(row).catch(() => null);
    if (!(source && meta)) {
      handOff(row);
      return;
    }
    openConfig(modelConfigTarget(row.id, meta, row.label, row.variant));
  };

  const cachedGgufById = useMemo(
    () =>
      new Map(
        inventory.cachedGguf.map((repo) => [repo.repo_id.toLowerCase(), repo]),
      ),
    [inventory.cachedGguf],
  );

  const startUpdate = async (
    repoId: string,
    variant: GgufVariantDetail,
    cached?: { cache_path?: string | null },
  ): Promise<void> => {
    const updateCachePath = quantUpdateCachePath(
      variant,
      cachedGgufById.get(repoId.toLowerCase()) ?? cached,
    );
    const outcome = await downloadManager.requestStart({
      kind: "model",
      repoId,
      variant: variant.quant || null,
      expectedBytes: quantBytes(variant),
      ...(updateCachePath ? { updateCachePath } : { downloadDir: null }),
    });
    if (outcome === "started") {
      pickerUpdates.forget(repoId, variant.quant);
    } else if (outcome === "conflict") {
      setUpdateConflictKey(jobKeyOf("model", repoId, variant.quant));
    } else if (outcome === "busy") {
      toast.info(t("composerModelPicker.toasts.updateBusy"), {
        description: t("composerModelPicker.toasts.updateBusyHint"),
      });
    } else if (outcome === "error") {
      throw new Error(t("composerModelPicker.toasts.updateFailed"));
    }
  };

  const updateFor = (
    row: Row,
    variant: GgufVariantDetail | undefined,
    isGguf = true,
  ) =>
    variant && canUpdateGgufVariant(row, variant, isGguf)
      ? {
          title: t("composerModelPicker.dialogs.updateTitle"),
          description: richText(t("composerModelPicker.dialogs.updateBody"), {
            model: (
              <span className="font-medium text-foreground">
                {variant.quant ? `${row.id} (${variant.quant})` : row.id}
              </span>
            ),
          }),
          repoId: row.id,
          variant: variant.quant,
          disabled: source?.deleteDisabled,
          onConfirm: () =>
            startUpdate(
              row.id,
              variant,
              row.cached ?? cachedModelById.get(row.id.toLowerCase()),
            ),
          onUpdated: () => {
            void inventory.refreshInventory();
          },
        }
      : undefined;

  const [tagUpdate, setTagUpdate] = useState<{
    row: Row;
    variant: GgufVariantDetail;
  } | null>(null);
  const pressUpdateFor = (row: Row, variant: GgufVariantDetail) => {
    const update = updateFor(row, variant);
    return update && !update.disabled
      ? () => setTagUpdate({ row, variant })
      : undefined;
  };
  const tagUpdateAvailable = tagUpdate && answers
    .get(`gguf:${tagUpdate.row.id.toLowerCase()}`)
    ?.quants.has(tagUpdate.variant.quant.toLowerCase());
  useEffect(() => {
    if (!open || !tagUpdateAvailable) {
      setTagUpdate(null);
    }
  }, [open, tagUpdateAvailable]);
  const tagUpdateInfo = tagUpdate && tagUpdateAvailable
    ? updateFor(tagUpdate.row, tagUpdate.variant)
    : undefined;

  const deleteQuantFor = (row: Row, variant: GgufVariantDetail) => {
    const inMemory =
      Boolean(row.loaded) &&
      variant.quant.toLowerCase() ===
        (
          row.loadedQuant ?? (row.id === chosen?.id ? activeVariant : null)
        )?.toLowerCase();
    if (row.lora?.source === "exported" && row.lora.exportType === "gguf") {
      return {
        title: t("composerModelPicker.dialogs.deleteExportedGgufTitle"),
        description: richText(t("composerModelPicker.dialogs.removeUndoable"), {
          model: (
            <span className="font-medium text-foreground">
              {rowName(row)} ({variant.quant})
            </span>
          ),
        }),
        successMessage: t("composerModelPicker.dialogs.deleted", {
          model: `${rowName(row)} ${variant.quant}`,
        }),
        disabled: inMemory || source?.deleteDisabled,
        onConfirm: async () => {
          await deleteFineTunedModel({
            modelPath: row.id,
            source: "exported",
            exportType: "gguf",
            ggufVariant: variant.quant,
          });
          await repinExportedGgufAfterDelete(row.id);
        },
        onDeleted: () =>
          source?.onModelsChange({ id: row.id, ggufVariant: variant.quant }),
      };
    }
    const repo = row.gguf;
    if (!repo) {
      return undefined;
    }
    return {
      title: t("composerModelPicker.dialogs.deleteCachedTitle"),
      impact: {
        repoId: repo.repo_id,
        variant: variant.quant,
        cachePath: variant.cache_ref ?? variant.cache_path,
      },
      description: richText(t("composerModelPicker.dialogs.removeRedownload"), {
        model: (
          <span className="font-medium text-foreground">
            {repo.repo_id} ({variant.quant})
          </span>
        ),
      }),
      successMessage: t("composerModelPicker.dialogs.deleted", {
        model: `${repo.repo_id} ${variant.quant}`,
      }),
      disabled: inMemory || source?.deleteDisabled,
      onConfirm: async (together: CachedCopyInfo[]) => {
        await deleteCachedModel(
          repo.repo_id,
          variant.quant,
          useHfTokenStore.getState().token || undefined,
          variant.cache_ref ?? variant.cache_path ?? undefined,
          false,
          together,
        );
      },
      onDeleted: () => {
        void reconcileGgufPinsAfterDelete(
          repo.repo_id,
          useHfTokenStore.getState().token || undefined,
        ).finally(() => inventory.refreshInventory());
      },
    };
  };

  const openConnectedSettings = (
    row: Row,
    view: "settings" | "info" = "settings",
  ) => {
    // The dialog sits outside the panel, which would take its clicks as a dismiss.
    setOpen(false);
    setConnectedSettings({ row, view });
  };
  // Not navigator.clipboard: undefined in the desktop shell and over plain HTTP.
  const copyModelId = async (row: Row) => {
    const modelId = parseExternalModelId(row.id)?.modelId ?? row.label;
    if (await copyToClipboard(modelId)) {
      toast.success(t("composerModelPicker.toasts.copied", { id: modelId }));
    } else {
      toast.error(t("composerModelPicker.toasts.copyFailed"));
    }
  };

  // Folder models carry their store and path only in the inventory listing.
  const localInfo = useMemo(
    () => new Map(inventory.localModels.map((m) => [m.id, m])),
    [inventory.localModels],
  );
  const fineTunedSource = (row: Row): "training" | "exported" | null =>
    row.lora?.source === "training" || row.lora?.source === "exported"
      ? row.lora.source
      : null;

  const revealFor = (row: Row): (() => Promise<void>) | undefined => {
    const trained = fineTunedSource(row);
    if (trained) {
      return () => revealFineTunedModel(row.id, trained);
    }
    const local =
      row.lora?.source === "local" ? localInfo.get(row.id) : undefined;
    return local ? () => revealLocalModel(local.path, local.id) : undefined;
  };

  const deleteFor = (row: Row) => {
    const lora = row.lora;
    const trained = fineTunedSource(row);
    if (
      lora &&
      trained &&
      !(trained === "exported" && lora.exportType === "gguf")
    ) {
      return {
        title: t("composerModelPicker.dialogs.deleteFineTunedTitle"),
        description: richText(t("composerModelPicker.dialogs.removeUndoable"), {
          model: <span className="font-medium text-foreground">{rowName(row)}</span>,
        }),
        successMessage: t("composerModelPicker.dialogs.deleted", { model: rowName(row) }),
        disabled: row.loaded || source?.deleteDisabled,
        onConfirm: async () => {
          await deleteFineTunedModel({
            modelPath: row.id,
            source: trained,
            exportType: lora.exportType,
          });
          unpinRepo(row.id);
        },
        onDeleted: () => source?.onModelsChange({ id: row.id }),
      };
    }
    const local = lora?.source === "local" ? localInfo.get(row.id) : undefined;
    if (local && DELETABLE_LOCAL_SOURCES.has(local.source)) {
      return {
        title: t("composerModelPicker.dialogs.deleteLocalTitle"),
        description: richText(t("composerModelPicker.dialogs.removeLocal"), {
          model: <span className="font-medium text-foreground">{row.label}</span>,
          path: <span className="break-all font-mono text-xs">{local.path}</span>,
        }),
        successMessage: t("composerModelPicker.dialogs.deleted", { model: row.label }),
        disabled: row.loaded || source?.deleteDisabled,
        onConfirm: () => deleteLocalModel(local.path, local.id),
        onDeleted: () => {
          void inventory.refreshInventory();
          source?.onFoldersChange();
        },
      };
    }
    const npu = row.npu;
    if (npu?.downloaded && npuCatalog) {
      return {
        title: t("composerModelPicker.dialogs.deleteNamedTitle", { model: row.label }),
        description: npuDeleteDescription(npu),
        successMessage: t("composerModelPicker.dialogs.deleted", { model: row.label }),
        disabled: row.loaded || source?.deleteDisabled,
        onConfirm: () => npuCatalog.remove(npu),
      };
    }
    const repo = row.gguf ?? row.cached;
    if (!repo) {
      return undefined;
    }
    return {
      title: t("composerModelPicker.dialogs.deleteCachedTitle"),
      impact: { repoId: repo.repo_id },
      description: richText(
        t(
          row.gguf
            ? "composerModelPicker.dialogs.removeEveryQuant"
            : "composerModelPicker.dialogs.removeRedownload",
        ),
        {
          model: (
            <span className="font-medium text-foreground">{repo.repo_id}</span>
          ),
        },
      ),
      successMessage: t("composerModelPicker.dialogs.deleted", { model: repo.repo_id }),
      disabled: row.loaded || source?.deleteDisabled,
      onConfirm: async (together: CachedCopyInfo[]) => {
        const token = useHfTokenStore.getState().token || undefined;
        await deleteCachedModel(
          repo.repo_id,
          undefined,
          token,
          repo.cache_path || undefined,
          false,
          together,
        );
        // As the header picker: another remembered folder may still hold a pinned quant.
        if (row.gguf && isChatGgufTask(row.gguf.task)) {
          await reconcileGgufPinsAfterDelete(repo.repo_id, token);
        } else {
          unpinRepo(repo.repo_id);
        }
      },
      onDeleted: () => {
        void inventory.refreshInventory();
      },
    };
  };

  const renderRow = (row: Row, index: number) => {
    const rowQuant =
      row.loadedQuant ?? (row.id === chosen?.id ? activeVariant : null);
    const isChosen =
      row.id === chosen?.id &&
      (!row.favoriteQuant ||
        !rowQuant ||
        rowQuant.toLowerCase() === row.favoriteQuant.toLowerCase());
    const favorite = isFavorite(row);
    const npuOffer = row.kind === "npu" && !row.npu?.downloaded;
    const npuProgress =
      row.npu && npuCatalog && row.npu.id in npuCatalog.downloads
        ? npuDownloadLabel(
            npuCatalog.downloads[row.npu.id],
            row.npu.id in npuCatalog.reconnecting,
          )
        : null;
    const quiet = (row.kind === "hub" && !row.onDevice) || npuOffer;
    const offering = row.kind === "hub" && quiet && Boolean(row.hub?.isGguf);
    const fit = offering
      ? hubFit.get(row.id.toLowerCase())
      : quiet && row.kind === "hub"
        ? (hubCheckpointFit.get(row.id.toLowerCase()) ?? null)
        : null;
    // No GPU: every load runs from RAM, so `ram` is no overage.
    const dimmed = isOverBudget(fit) && !(fit === "ram" && noGpu) && !isChosen;
    const offerOpen = offer?.key === row.key;
    const paramLabel =
      row.kind === "hub" ? (hubParams.get(row.id.toLowerCase()) ?? null) : null;
    const sizeBytes =
      row.kind === "hub" && sizeFilter ? hubSizeOf(row.id) : undefined;
    const sizeLabel = sizeBytes ? formatBytes(sizeBytes) : null;
    // Call only inside the memoized render: a hover must not search the models for every row.
    const known = () =>
      chatModels.find(
        (m) => m.id.toLowerCase() === (row.loadedId ?? row.id).toLowerCase(),
      );
    const hubHit =
      row.kind === "hub" ? hubHits.get(row.id.toLowerCase()) : undefined;
    // Two connections can serve one model id, so a row without a connection header names its own.
    const connectionName =
      viewed === CONNECTED_TAB && connectedSort === "name"
        ? row.providerName
        : undefined;
    const onDisk = deviceQuants.get(row.inventoryKey ?? row.key) ?? NO_QUANTS;
    const hubCached =
      row.kind === "hub" && row.onDevice && row.hub?.isGguf
        ? cachedGgufById.get(row.id.toLowerCase())
        : undefined;
    const updateCandidates = hubCached
      ? (deviceQuants.get(`gguf:${hubCached.repo_id}`) ?? NO_QUANTS)
      : onDeviceMlx(row)
        ? storedUpdates(
            answers.get(`gguf:${row.id}`.toLowerCase()),
            row.sizeBytes,
          )
        : onDisk;
    const partials = partialsOf(row);
    const manyQuants = onDisk.length + partials.length > 1;
    const wholeQuant = onDisk.length === 1 ? onDisk[0].quant : null;
    const soleQuant = row.favoriteQuant ?? (manyQuants ? null : wholeQuant);
    const savedVariant =
      row.kind !== "gguf"
        ? undefined
        : row.favoriteQuant
          ? onDisk.find(
              (v) => v.quant.toLowerCase() === row.favoriteQuant?.toLowerCase(),
            )
          : onDisk.length === 1
            ? onDisk[0]
            : undefined;
    const favoriteFolder = onDeviceMlx(row)
      ? updateCandidates.find(
          (v) => v.quant === row.favoriteQuant?.toLowerCase(),
        )
      : undefined;
    const pleTable = (row.kind === "gguf" || row.kind === "local") &&
      (savedVariant?.is_strata_ple ?? row.lora?.isStrataPle);
    const headerUpdates = pickerRowUpdates(
      updateCandidates,
      row.favoriteQuant ? (savedVariant ?? favoriteFolder ?? null) : undefined,
    );
    const pressHeaderUpdate = headerUpdates.length === 1
      ? pressUpdateFor(row, headerUpdates[0])
      : undefined;
    // Known without a quant listing, for Reset run settings and the gear's saved state.
    const savedMeta = savedVariant
      ? ggufMeta(row, savedVariant, true, true, row.gguf?.has_vision)
      : row.kind === "cached" && onDisk.length === 0 && !row.partial
        ? cachedMeta(row)
        : row.kind === "local" && row.lora
          ? loraMeta(row.lora)
          : null;
    const savedTarget = savedMeta
      ? modelConfigTarget(row.id, savedMeta, row.label, row.variant)
      : undefined;
    const quantsOpen =
      !row.favoriteQuant && manyQuants && quantsOpenFor(row.key);
    // Discover GGUFs star by quant; a multi-quant device row stars the repo.
    const canStar = !(
      quiet ||
      (row.kind === "hub" && Boolean(row.hub?.isGguf))
    );
    const actionClass =
      "opacity-0 transition-opacity group-hover/row:opacity-100 group-data-[active=true]/row:opacity-100 group-data-[current=true]/row:opacity-100 focus-visible:opacity-100 data-[state=open]:opacity-100";
    const rowActive = highlight && index === active;
    const rowCurrent = isChosen || Boolean(row.loaded);
    const rowEl = (
      <MemoRow
        key={row.key}
        deps={[
          row,
          index,
          isChosen,
          favorite,
          rowActive,
          offerOpen,
          partials,
          onDisk,
          updateCandidates,
          resolving === row.key,
          npuProgress,
          fit,
          noGpu,
          quantsOpen,
          viewed,
          source,
          chosen,
          activeVariant,
          localInfo,
          chatModels,
          row.npu ? npuCatalog : null,
          paramLabel,
          sizeLabel,
          hubHit,
          connectionName,
          t,
        ]}
        render={() => (
          <div
            // biome-ignore lint/a11y/useSemanticElements: rows carry their own buttons, which <option> cannot.
            role="option"
            aria-expanded={
              offering || (row.kind === "hub" && row.hub?.isGguf) || offerOpen
                ? offerOpen
                : undefined
            }
            tabIndex={-1}
            id={`${OPTION_ID}-${index}`}
            aria-selected={isChosen}
            aria-disabled={row.kind === "local" && pleTable ? true : undefined}
            data-row-index={index}
            data-active={rowActive ? "true" : undefined}
            data-current={rowCurrent ? "true" : undefined}
            // Shared with the header picker's rows: the Playwright drivers select by these.
            data-model-picker-option=""
            data-model-picker-active-option={rowActive ? "true" : undefined}
            title={row.npu ? (npuRowTooltip(row.npu) ?? undefined) : undefined}
            onMouseMove={() => {
              setActive(index);
              setHighlight(true);
            }}
            onClick={() => pick(row)}
            onKeyDown={(event) => {
              // Enter on a row's own button (eject, star, menu) is that button's.
              if (event.key === "Enter") {
                if (event.target === event.currentTarget) {
                  pick(row);
                }
                return;
              }
              if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                event.preventDefault();
                navFrom(
                  event.currentTarget,
                  event.key === "ArrowDown" ? 1 : -1,
                );
              }
            }}
            className={cn(
              "group/row flex h-[calc(32px*var(--ui-space-scale,1))] shrink-0 cursor-pointer items-center gap-2 rounded-full pr-[calc(6px*var(--ui-space-scale,1))] pl-3 text-ui-14 transition-colors max-md:h-10",
              rowCurrent ? CURRENT_ROW_BG : rowActive && "bg-sidebar-accent",
            )}
          >
            {resolving === row.key || npuProgress ? (
              <Spinner className="size-[calc(14px*var(--ui-space-scale,1))] shrink-0" />
            ) : hasRowMark(row) ? (
              <span
                className={cn(
                  "flex shrink-0 text-foreground",
                  dimmed && DIM_CLASS,
                )}
              >
                <RowMark row={row} />
              </span>
            ) : null}
            <span className="flex min-w-0 flex-1 items-center gap-1.5">
              <span className={cn("truncate", dimmed && DIM_CLASS)}>
                {row.label}
              </span>
              {manyQuants ? (
                <HugeiconsIcon
                  icon={ChevronRightStandardIcon}
                  strokeWidth={1.75}
                  className={cn(
                    "size-[calc(14px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground transition-transform duration-150",
                    quantsOpen && "rotate-90",
                  )}
                />
              ) : null}
              {row.loaded ? (
                <LoadedDot />
              ) : isChosen && row.kind === "external" ? (
                <LoadedDot label={t("composerModelPicker.status.inUse")} />
              ) : row.kind === "hub" && row.onDevice ? (
                <Hint label={t("composerModelPicker.status.onDevice")}>
                  <span
                    role="img"
                    aria-label={t("composerModelPicker.status.onDevice")}
                    className="grid size-[calc(14px*var(--ui-space-scale,1))] shrink-0 place-items-center"
                  >
                    <span className="size-[calc(5px*var(--ui-space-scale,1))] rounded-full bg-status-success" />
                  </span>
                </Hint>
              ) : null}
            </span>
            {row.variant ? (
              <span className="max-w-[45%] shrink-0 truncate text-ui-12 text-muted-foreground">
                {row.variant}
              </span>
            ) : null}
            {connectionName ? (
              <span className="max-w-[45%] shrink-0 truncate text-ui-12 text-muted-foreground">
                {connectionName}
              </span>
            ) : null}
            {row.kind === "external" ? null : (
              <RowCapabilities
                capabilities={rowCapabilities(row, known(), hubHit)}
                dimmed={dimmed}
              />
            )}
            {row.media ? (
              <StatusTag
                tone="accent"
                label={t(MEDIA_TAG[row.media].label)}
                hint={t(MEDIA_TAG[row.media].hint)}
              />
            ) : null}
            {row.partial ? (
              <AmberTag
                label={t("composerModelPicker.status.partial")}
                hint={t(
                  row.resumable ? PARTIAL_HINT.resumable : PARTIAL_HINT.restart,
                )}
              />
            ) : headerUpdates.length > 0 ? (
              <AmberTag
                label={t("composerModelPicker.status.update")}
                hint={t(pressHeaderUpdate ? UPDATE_PRESS_HINT : UPDATE_HINT)}
                onPress={pressHeaderUpdate}
              />
            ) : null}
            {pleTable && <span className="text-xs text-muted-foreground">{t("composerModelPicker.status.lookupTable")}</span>}
            {soleQuant ? (
              <QuantPill quant={soleQuant} gguf={row.format === "gguf"} />
            ) : null}
            {row.kind === "hub" ? (
              <span className="-ml-[calc(2.75px*var(--ui-space-scale,1))] flex shrink-0 items-center gap-[calc(5px*var(--ui-space-scale,1))]">
                {fit ? (
                  <FitBadge
                    unifiedPool={inferenceGpu.unifiedLoadBudgetGb != null}
                    status={fit}
                    revealOnHover={!isChosen}
                    compact={true}
                  />
                ) : null}
                {paramLabel ? (
                  <span className={cn("flex", dimmed && DIM_CLASS)}>
                    <ParamChip label={paramLabel} />
                  </span>
                ) : null}
                {sizeLabel ? (
                  <span
                    className={cn(
                      "min-w-[calc(40px*var(--ui-space-scale,1))] text-right font-mono text-ui-10 tabular-nums text-muted-foreground",
                      dimmed && DIM_CLASS,
                    )}
                  >
                    {sizeLabel}
                  </span>
                ) : null}
              </span>
            ) : null}
            {row.kind === "npu" &&
            !npuProgress &&
            !(row.section === "npu" && listSections.includes("npu")) ? (
              // Under the NPU header the header says it; Exported and Favorites have no such header.
              <span className="shrink-0 text-ui-12 text-muted-foreground">
                {t(NPU_TAG_TEXT[NPU_CATALOG_TAG])}
              </span>
            ) : null}
            {npuProgress || (npuOffer && row.npu?.size_gb != null) ? (
              <span className="shrink-0 text-ui-12 tabular-nums text-muted-foreground">
                {npuProgress ?? npuSizeLabel(row.npu?.size_gb ?? null)}
              </span>
            ) : row.kind === "npu" ? (
              <QuantPill quant={NPU_QUANT} />
            ) : null}
            {isChosen && !row.loaded && row.kind !== "external" ? (
              <HugeiconsIcon
                icon={Tick02Icon}
                strokeWidth={2}
                className="size-4 shrink-0 text-muted-foreground"
              />
            ) : null}
            <span
              role="toolbar"
              aria-disabled={pleTable ? false : undefined}
              aria-label={t("composerModelPicker.row.actions", { name: row.label })}
              className="-ml-[calc(3px*var(--ui-space-scale,1))] flex shrink-0 items-center"
              // Menus portal out but bubble through React: keep their clicks off the row.
              onClick={(event) => event.stopPropagation()}
              onKeyDown={(event) => event.stopPropagation()}
            >
              {row.kind !== "external" && !npuOffer ? (
                <>
                  <ModelRowMenu
                    ariaLabel={t("composerModelPicker.row.moreOptions", { name: row.label })}
                    cachePath={
                      row.gguf || row.cached
                        ? {
                            repoId: row.id,
                            path: (row.gguf ?? row.cached)?.cache_path,
                          }
                        : undefined
                    }
                    onReveal={revealFor(row)}
                    details={
                      row.tab === DEVICE_TAB ? (
                        <ModelFacts
                          facts={modelFacts(row, onDisk, known())}
                        />
                      ) : undefined
                    }
                    update={updateFor(
                      row,
                      headerUpdates.length === 1
                        ? headerUpdates[0]
                        : savedVariant,
                    )}
                    pin={
                      canStar
                        ? {
                            pinned: favorite,
                            pinLabel: t("composerModelPicker.row.favorite"),
                            unpinLabel: t("composerModelPicker.row.removeFavorite"),
                            onToggle: () => toggleFavorite(row),
                          }
                        : undefined
                    }
                    items={[
                      ...((row.loaded ||
                        (chosenExternal && row.id === checkpoint)) &&
                      canEject
                        ? [
                            {
                              key: "eject",
                              label: t("composerModelPicker.row.eject"),
                              icon: (
                                <HugeiconsIcon
                                  icon={RemoveCircleIcon}
                                  strokeWidth={1.75}
                                  className="size-icon"
                                />
                              ),
                              onSelect: () => eject(row),
                              destructive: true,
                            },
                          ]
                        : []),
                      // One update has the menu's own entry; several each get theirs.
                      ...(headerUpdates.length > 1
                        ? headerUpdates.flatMap((variant) => {
                            const press = pressUpdateFor(row, variant);
                            return press
                              ? [
                                  {
                                    key: `update:${variant.quant}`,
                                    label: variant.quant
                                      ? `Update ${variant.quant}`
                                      : "Update root weights",
                                    icon: <RefreshGlyph className="size-icon" />,
                                    onSelect: press,
                                  },
                                ]
                              : [];
                          })
                        : []),
                      {
                        key: "run-settings",
                        label: t("composerModelPicker.row.runSettings"),
                        icon: (
                          <HugeiconsIcon
                            icon={Settings01Icon}
                            strokeWidth={1.75}
                            className="size-icon"
                          />
                        ),
                        onSelect: () => openSettings(row),
                      },
                      ...(hubParts(row.id)
                        ? [
                            {
                              key: "model-card",
                              label: t("composerModelPicker.row.openModelCard"),
                              icon: (
                                <HugeiconsIcon
                                  icon={DashboardCircleIcon}
                                  strokeWidth={1.75}
                                  className="size-icon"
                                />
                              ),
                              onSelect: () => openModelCard(row),
                            },
                          ]
                        : []),
                    ]}
                    del={deleteFor(row)}
                    runSettings={savedTarget}
                    buttonClassName={cn(ACTION_DOTS, actionClass, TOUCH_DOTS)}
                    iconClassName="composer-row-dots"
                    contentClassName="composer-row-menu"
                  />
                  <ModelLoadSettingsAction
                    ariaLabel={t("composerModelPicker.row.runSettingsFor", { name: row.label })}
                    tooltip={t("composerModelPicker.row.loadSettings")}
                    savedFor={savedTarget}
                    onConfigure={() => openSettings(row)}
                    className={cn(ACTION_ROUND, actionClass, TOUCH_IN_MENU)}
                    iconClassName="composer-row-icon"
                  />
                </>
              ) : null}
              {row.kind === "external" ? (
                <>
                  <ModelRowMenu
                    ariaLabel={t("composerModelPicker.row.moreOptions", { name: row.label })}
                    pin={
                      canStar
                        ? {
                            pinned: favorite,
                            pinLabel: t("composerModelPicker.row.favorite"),
                            unpinLabel: t("composerModelPicker.row.removeFavorite"),
                            onToggle: () => toggleFavorite(row),
                          }
                        : undefined
                    }
                    items={[
                      {
                        key: "model-settings",
                        label: t("composerModelPicker.row.modelSettings"),
                        icon: (
                          <HugeiconsIcon
                            icon={Settings01Icon}
                            strokeWidth={1.75}
                            className="size-icon"
                          />
                        ),
                        onSelect: () => openConnectedSettings(row),
                      },
                      {
                        key: "model-info",
                        label: t("composerModelPicker.row.modelInfo"),
                        icon: (
                          <HugeiconsIcon
                            icon={InformationCircleIcon}
                            strokeWidth={1.75}
                            className="size-icon"
                          />
                        ),
                        onSelect: () => openConnectedSettings(row, "info"),
                      },
                      {
                        key: "copy-id",
                        label: t("composerModelPicker.row.copyModelId"),
                        icon: (
                          <HugeiconsIcon
                            icon={Copy01Icon}
                            strokeWidth={1.75}
                            className="size-icon"
                          />
                        ),
                        onSelect: () => void copyModelId(row),
                      },
                    ]}
                    buttonClassName={cn(ACTION_DOTS, actionClass, TOUCH_DOTS)}
                    iconClassName="composer-row-dots"
                    contentClassName="composer-row-menu"
                  />
                  <ModelLoadSettingsAction
                    ariaLabel={t("composerModelPicker.row.settingsFor", { name: row.label })}
                    tooltip={t("composerModelPicker.row.modelSettings")}
                    onConfigure={() => openConnectedSettings(row)}
                    className={cn(ACTION_ROUND, actionClass, TOUCH_IN_MENU)}
                    iconClassName="composer-row-icon"
                  />
                </>
              ) : null}
              {canStar ? (
                <Hint
                  label={t(
                    favorite ? "composerModelPicker.row.removeFavorite" : "composerModelPicker.row.favorite",
                  )}
                >
                  <button
                    type="button"
                    aria-label={t(
                      favorite
                        ? "composerModelPicker.row.removeFavoriteNamed"
                        : "composerModelPicker.row.favoriteNamed",
                      { name: row.label },
                    )}
                    aria-pressed={favorite}
                    onClick={() => toggleFavorite(row)}
                    className={cn(
                      ACTION_ROUND,
                      favorite
                        ? [FAVORITE_STAR, TOUCH_ACTION]
                        : // An NPU offer row has no menu to carry Favorite.
                          [actionClass, npuOffer ? TOUCH_DOTS : TOUCH_IN_MENU],
                    )}
                  >
                    <HugeiconsIcon
                      icon={StarIcon}
                      strokeWidth={1.75}
                      className={cn(
                        "composer-row-icon",
                        favorite && "[&_path]:fill-current",
                      )}
                    />
                  </button>
                </Hint>
              ) : null}
            </span>
          </div>
        )}
      />
    );
    const memoryQuant = isChosen
      ? (row.loadedQuant ?? activeVariant ?? wholeQuant)
      : null;
    const memoryVariant = memoryQuant
      ? onDisk.find((v) => v.quant.toLowerCase() === memoryQuant.toLowerCase())
      : undefined;
    const memoryBar =
      showMemoryBar && row.kind === "gguf" && memoryQuant ? (
        // Draws nothing where VRAM is not a ceiling (Apple, shared iGPU memory), so no wrapper.
        <ModelMemoryBarFor
          key={`memory:${row.key}`}
          repoId={row.id}
          quant={memoryQuant}
          sizeBytes={memoryVariant ? quantBytes(memoryVariant) : null}
          loadId={row.gguf?.load_id ?? null}
          gpuGb={inferenceGpu.memoryTotalGb}
          compact={true}
          className="mt-0.5 mr-3 mb-1.5 ml-[calc(40px*var(--ui-space-scale,1))] w-auto shrink-0"
        />
      ) : null;
    const quantList = offerOpen ? (
      renderOffer(row)
    ) : quantsOpen || (partials.length > 0 && !row.favoriteQuant) ? (
      <Fragment key={`quants:${row.key}`}>
        {quantsOpen ? (
          // deps: everything renderDeviceQuants and its handlers read.
          <MemoRow
            deps={[
              row,
              onDisk,
              chosen,
              activeVariant,
              quantBudget,
              source,
              pinned,
              canEject,
              servedId,
              cachedGgufById,
              cachedModelById,
              inventory.refreshInventory,
              t,
            ]}
            render={() => renderDeviceQuants(row, onDisk)}
          />
        ) : null}
        {quantsOpen || !manyQuants
          ? partials.length > 0
            ? renderPartialQuants(row, partials)
            : null
          : null}
      </Fragment>
    ) : null;
    const favoriteKey =
      viewed === FAVORITES_TAB && !query ? favoriteKeyOf(row) : null;
    if (favoriteKey) {
      const drag =
        row.kind === "external" ? connectedFavoriteDrag : localFavoriteDrag;
      const edge = drag.lineEdge(favoriteKey);
      return (
        <div
          key={row.key}
          {...drag.rowProps(favoriteKey)}
          className={cn(
            "relative shrink-0",
            edge && [DROP_CUE_CLASS, FAVORITE_DROP_CUE[edge]],
          )}
          style={
            drag.draggingKey === favoriteKey ? { opacity: 0.4 } : undefined
          }
        >
          {rowEl}
          {memoryBar}
          {quantList}
        </div>
      );
    }
    if (!(quantList || memoryBar)) {
      return rowEl;
    }
    return (
      <Fragment key={row.key}>
        {rowEl}
        {memoryBar}
        {quantList}
      </Fragment>
    );
  };

  const ejectCopyItems = (row: Row, variant: GgufVariantDetail) => {
    const copy = row.loadedCopies?.find(
      (c) => c.quant.toLowerCase() === variant.quant.toLowerCase(),
    );
    if (!copy || !canEject) {
      return undefined;
    }
    return [
      {
        key: "eject",
        label: t("composerModelPicker.row.eject"),
        icon: (
          <HugeiconsIcon
            icon={RemoveCircleIcon}
            strokeWidth={1.75}
            className="size-icon"
          />
        ),
        onSelect: () =>
          source?.eject(
            ejectTargetId(
              { id: row.id, loadedId: copy.id, loadedCopies: [copy] },
              chosen?.id,
              servedId,
            ),
          ),
        destructive: true,
      },
    ];
  };

  const quantMenuShown = (
    row: Row,
    variant: GgufVariantDetail,
    onDisk: boolean,
    isGguf = true,
  ) => {
    const exportedGguf =
      row.lora?.source === "exported" && row.lora.exportType === "gguf";
    return (
      (onDisk && (row.gguf || exportedGguf)) ||
      (variant.partial === true && row.gguf && row.tab === DEVICE_TAB) ||
      (onDisk && canUpdateGgufVariant(row, variant, isGguf))
    );
  };

  const renderQuantActions = (
    row: Row,
    variant: GgufVariantDetail,
    onDisk: boolean,
    isGguf = true,
    hasVision: boolean | undefined = row.gguf?.has_vision,
    reserveMenu = false,
  ) => {
    const key = `${row.id}::${variant.quant}`;
    const starred = pinned.includes(key);
    const button = ACTION_ROUND;
    const reveal =
      "opacity-0 transition-opacity group-hover/row:opacity-100 group-data-[current=true]/row:opacity-100 focus-visible:opacity-100 max-md:opacity-100";
    const quantConfigTarget = modelConfigTarget(
      row.id,
      ggufMeta(row, variant, onDisk, isGguf, hasVision),
      row.label,
      row.variant,
    );
    return (
      <span className="flex shrink-0 items-center">
        {quantMenuShown(row, variant, onDisk, isGguf) ? (
          <ModelRowMenu
            ariaLabel={t("composerModelPicker.row.moreOptions", {
              name: `${row.label} ${variant.quant}`,
            })}
            cachePath={
              row.gguf || (onDisk && row.kind === "hub" && isGguf)
                ? {
                    repoId: row.id,
                    variant: variant.quant,
                    path: variant.cache_ref ?? variant.cache_path,
                  }
                : undefined
            }
            update={onDisk ? updateFor(row, variant, isGguf) : undefined}
            del={deleteQuantFor(row, variant)}
            runSettings={quantConfigTarget}
            items={ejectCopyItems(row, variant)}
            buttonClassName={cn(ACTION_DOTS, reveal, TOUCH_ACTION)}
            iconClassName="composer-row-dots"
            contentClassName="composer-row-menu"
          />
        ) : reserveMenu ? (
          <span
            aria-hidden={true}
            className="w-[calc(15px*var(--ui-space-scale,1))] shrink-0 max-md:w-8"
          />
        ) : null}
        <ModelLoadSettingsAction
          ariaLabel={t("composerModelPicker.row.runSettingsFor", {
            name: `${row.label} ${variant.quant}`,
          })}
          tooltip={t("composerModelPicker.row.loadSettings")}
          savedFor={quantConfigTarget}
          onConfigure={() => openConfig(quantConfigTarget)}
          className={cn(button, reveal, TOUCH_ACTION)}
          iconClassName="composer-row-icon"
        />
        {onDisk ? (
          <Hint
            label={t(starred ? "composerModelPicker.row.removeFavorite" : "composerModelPicker.row.favorite")}
          >
            <button
              type="button"
              aria-label={t(
                starred
                  ? "composerModelPicker.row.removeFavoriteNamed"
                  : "composerModelPicker.row.favoriteNamed",
                { name: `${row.label} ${variant.quant}` },
              )}
              aria-pressed={starred}
              onClick={() => togglePinned(row.id, variant.quant)}
              className={cn(button, starred ? FAVORITE_STAR : reveal, TOUCH_ACTION)}
            >
              <HugeiconsIcon
                icon={StarIcon}
                strokeWidth={1.75}
                className={cn(
                  "composer-row-icon",
                  starred && "[&_path]:fill-current",
                )}
              />
            </button>
          </Hint>
        ) : (
          <span
            aria-hidden={true}
            className="w-[calc(20px*var(--ui-space-scale,1))] shrink-0 max-md:w-8"
          />
        )}
      </span>
    );
  };

  const renderQuantRow = (
    variant: GgufVariantDetail,
    {
      loaded,
      recommended,
      onPick,
      actions,
      onDevice = false,
      onUpdate,
    }: {
      loaded: boolean;
      recommended: boolean;
      onPick: () => void;
      actions: ReactNode;
      onDevice?: boolean;
      onUpdate?: () => void;
    },
  ) => {
    const fit = classifyVariantFitOnCard(quantBudget.fitOf, variant, 0);
    const pleTable = variant.is_strata_ple;
    return (
      <div
        key={variant.filename || variant.quant}
        data-current={loaded ? "true" : undefined}
        className={cn(
          "group/row flex h-[calc(26px*var(--ui-space-scale,1))] shrink-0 items-center rounded-full pr-[calc(6px*var(--ui-space-scale,1))] transition-colors hover:bg-sidebar-accent has-[[data-quant-option]:focus-visible]:bg-sidebar-accent max-md:h-9",
          loaded && CURRENT_ROW_BG,
        )}
      >
        <button
          type="button"
          data-model-picker-option=""
          data-quant-option=""
          disabled={pleTable}
          title={pleTable ? t("composerModelPicker.status.strataPle") : undefined}
          onClick={onPick}
          onKeyDown={(event) => {
            if (event.key === "ArrowDown" || event.key === "ArrowUp") {
              event.preventDefault();
              navFrom(event.currentTarget, event.key === "ArrowDown" ? 1 : -1);
            }
          }}
          className="flex h-full min-w-0 flex-1 items-center gap-2 pr-2 pl-[calc(40px*var(--ui-space-scale,1))] text-left"
        >
          <span className="flex min-w-0 flex-1 items-center gap-1.5">
            <span
              className={cn(
                "truncate font-mono text-xs",
                !onDevice &&
                  fit === "oom" &&
                  "!text-gray-500 dark:!text-gray-400",
              )}
            >
              {ggufVariantPickerLabel(variant)}
            </span>
            {pleTable ? (
              <span className="text-xs text-muted-foreground">{t("composerModelPicker.status.lookupTable")}</span>
            ) : (
              <QuantStatus
                variant={variant}
                loaded={loaded}
                recommended={recommended}
                onDevice={onDevice}
                onUpdate={onUpdate}
              />
            )}
          </span>
          <span className="flex shrink-0 items-center gap-1.5">
            <FitBadge
              status={fit}
              unifiedPool={inferenceGpu.unifiedLoadBudgetGb != null}
            />
            <span className="font-mono text-ui-10 tabular-nums text-muted-foreground">
              {formatBytes(quantBytes(variant))}
            </span>
          </span>
        </button>
        {actions}
      </div>
    );
  };

  /** An interrupted quant beside loadable ones: picking it resumes the download, its menu deletes it. */
  const renderPartialQuants = (row: Row, list: GgufVariantDetail[]) => (
    <div className="flex shrink-0 flex-col">
      {list.map((variant) =>
        renderQuantRow(variant, {
          loaded: false,
          recommended: false,
          onPick: () => pickOfferQuant(row, variant),
          actions: renderQuantActions(row, variant, false),
          onDevice: true,
        }),
      )}
    </div>
  );

  const renderDeviceQuants = (row: Row, list: GgufVariantDetail[]) => {
    const loadedQuants = loadedQuantsOf(row);
    const { ordered, recommended } = pickerOrderedGgufVariants(
      list,
      null,
      quantBudget,
    );
    return (
      <div className="flex shrink-0 flex-col">
        {ordered.map((variant) =>
          renderQuantRow(variant, {
            loaded: loadedQuants.includes(variant.quant.toLowerCase()),
            recommended: recommended.has(variant.quant),
            onPick: () => {
              if (!source) {
                return;
              }
              if (row.id !== chosen?.id) {
                setPending(row);
              }
              supersede();
              source.onPick(row.id, ggufMeta(row, variant, true));
              resetView();
            },
            actions: renderQuantActions(row, variant, true),
            onDevice: true,
            onUpdate: pressUpdateFor(row, variant),
          }),
        )}
      </div>
    );
  };

  const renderOffer = (row: Row) => {
    if (!offer) {
      return null;
    }
    if (offer.quants === null) {
      return (
        <div className="flex h-[calc(30px*var(--ui-space-scale,1))] shrink-0 items-center gap-2 pl-[calc(40px*var(--ui-space-scale,1))] text-ui-13 text-muted-foreground">
          <Spinner className="size-[calc(14px*var(--ui-space-scale,1))]" />
          {t("composerModelPicker.quants.loading")}
        </div>
      );
    }
    if (offer.failed || offer.quants.length === 0) {
      const target = offer.target;
      return (
        <div className="flex min-h-[calc(30px*var(--ui-space-scale,1))] shrink-0 items-center gap-2 pr-[calc(6px*var(--ui-space-scale,1))] pl-[calc(40px*var(--ui-space-scale,1))] text-ui-13 text-muted-foreground">
          <span className="min-w-0 flex-1">
            {offer.error ?? t("composerModelPicker.quants.listFailed")}
          </span>
          {offer.failed && target ? (
            <Button
              variant="ghost"
              size="xs"
              onClick={() => void toggleOffer(row, target, supersede(), true)}
              className="shrink-0"
            >
              {t("picker.retry")}
            </Button>
          ) : null}
        </div>
      );
    }
    const offerAnswer = answers.get(
      (row.kind === "gguf" ? row.key : `gguf:${row.id}`).toLowerCase(),
    );
    const tracksUpdates =
      row.kind === "gguf" ||
      onDeviceMlx(row) ||
      (row.kind === "hub" && row.onDevice === true && row.hub?.isGguf === true);
    const { ordered, recommended } = pickerOrderedGgufVariants(
      tracksUpdates
        ? applyPickerUpdates(offer.quants, offerAnswer)
        : offer.quants,
      offer.defaultVariant,
      quantBudget,
    );
    const loadedQuants = loadedQuantsOf(row);
    const reserveMenu = ordered.some((variant) =>
      quantMenuShown(row, variant, variant.downloaded === true, !offer.mlx),
    );
    return (
      <div className="flex shrink-0 flex-col">
        {ordered.map((variant) =>
          renderQuantRow(variant, {
            loaded: loadedQuants.includes(variant.quant.toLowerCase()),
            recommended: recommended.has(variant.quant),
            onPick: () =>
              pickOfferQuant(row, variant, !offer.mlx, offer.hasVision),
            actions: renderQuantActions(
              row,
              variant,
              variant.downloaded === true,
              !offer.mlx,
              offer.hasVision ?? row.gguf?.has_vision,
              reserveMenu,
            ),
            // The tag's confirm reads the store, so a Discover row without an answer keeps the menu only.
            onUpdate:
              (offer.mlx && !onDeviceMlx(row)) ||
              (row.kind === "hub" && !offerAnswer)
                ? undefined
                : pressUpdateFor(row, variant),
          }),
        )}
      </div>
    );
  };

  const renderConnectedSettings = (row: Row, view: "settings" | "info") => {
    const parsed = parseExternalModelId(row.id);
    const provider = providers.find((p) => p.id === parsed?.providerId);
    const reasoningConfig =
      provider?.backendProviderType === "custom" && !provider.decisionsOnly
        ? provider.reasoningConfig
        : undefined;
    if (view === "info") {
      return (
        <ConnectedModelInfoDialog
          open={true}
          onOpenChange={(next) => {
            if (!next) {
              setConnectedSettings(null);
            }
          }}
          providerId={parsed?.providerId}
          modelId={parsed?.modelId ?? row.label}
          displayName={row.label}
          providerName={row.providerName ?? provider?.name ?? ""}
          providerType={row.providerType ?? provider?.providerType ?? ""}
          apiType={provider?.apiType}
          baseUrl={provider?.baseUrl ?? null}
          isReasoningProvider={provider?.isReasoningModel === true}
          reasoningConfig={reasoningConfig}
        />
      );
    }
    return (
      <ConnectedModelSettingsDialog
        open={true}
        onOpenChange={(next) => {
          if (!next) {
            setConnectedSettings(null);
          }
        }}
        checkpointId={row.id}
        displayName={row.label}
        modelId={parsed?.modelId ?? row.label}
        providerType={row.providerType ?? provider?.providerType ?? ""}
        apiType={provider?.apiType}
        baseUrl={provider?.baseUrl ?? null}
        isReasoningProvider={provider?.isReasoningModel === true}
        reasoningConfig={reasoningConfig}
        connectionMaxOutputTokens={provider?.maxOutputTokens ?? null}
      />
    );
  };

  // Until the device inventory or the Hub answers, an empty list is unknown, not "no models".
  const listLoading =
    viewed === RECOMMENDED_TAB
      ? online && (hubSearch.isLoading || query.trim() !== hubQuery)
      : !(
          viewed.startsWith(EXT_PREFIX) ||
          viewed === CONNECTED_TAB ||
          cachedReady
        );
  const renderEmpty = () => {
    if (listLoading) {
      return (
        <div
          key="empty"
          aria-live="polite"
          className="flex items-center justify-center gap-2 px-4 py-8 text-ui-13 text-muted-foreground"
        >
          <Spinner className="size-[calc(14px*var(--ui-space-scale,1))]" />
          {t("composerModelPicker.empty.loading")}
        </div>
      );
    }
    const copy = emptyCopy();
    return (
      <div
        key="empty"
        className="flex flex-col items-center gap-1 px-4 py-8 text-center"
      >
        <span className="text-ui-14 font-medium text-foreground">
          {copy.title}
        </span>
        {copy.hint ? (
          <span className="text-ui-12 text-muted-foreground">{copy.hint}</span>
        ) : null}
        {copy.actions ? (
          <div className="mt-2 flex flex-col items-center gap-2">
            {[0, 1]
              .map((row) => copy.actions?.filter((a) => a.row === row) ?? [])
              .map((group) =>
                group.length > 0 ? (
                  <div
                    key={group[0].label}
                    className="flex flex-wrap justify-center gap-2"
                  >
                    {group.map((action) => (
                      <Button
                        key={action.label}
                        variant={action.primary ? "dark" : "outline"}
                        size="sm"
                        onClick={action.run}
                      >
                        {action.icon}
                        {action.label}
                      </Button>
                    ))}
                  </div>
                ) : null,
              )}
          </div>
        ) : null}
      </div>
    );
  };

  const renderList = () => {
    const hubHint =
      viewed === RECOMMENDED_TAB &&
      hubResults.length === 0 &&
      (!online || hubSearch.error) ? (
        <HubFailureHint
          key="hub-failure"
          message={hubSearch.error}
          onRetry={hubSearch.retry}
        />
      ) : null;
    if (hubHint) {
      return [hubHint, ...[renderSections()].flat()];
    }
    return renderSections();
  };

  const renderJumps = (below: readonly ListSection[]) => {
    const targets = below.filter((s) => JUMP_LABEL[s] && SECTION_ICON[s]);
    if (targets.length === 0) {
      return undefined;
    }
    return targets.map((target) => (
      <Hint key={target} label={t(JUMP_LABEL[target] as TranslationKey)}>
        <button
          type="button"
          tabIndex={-1}
          onClick={() => jumpTo(target)}
          aria-label={t(JUMP_LABEL[target] as TranslationKey)}
          className="grid size-[calc(20px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground max-md:size-8"
        >
          {SECTION_ICON[target]}
        </button>
      </Hint>
    ));
  };

  const renderConnectedGroups = () => {
    const out: ReactNode[] = [];
    const indexOf = new Map(shownRows.map((row, i) => [row.key, i]));
    let group: string | null = null;
    for (const row of foundRows) {
      if (row.tab !== group) {
        group = row.tab;
        const providerId = row.tab.slice(EXT_PREFIX.length);
        const name = row.providerName ?? t("composerModelPicker.connections.fallbackName");
        out.push(
          <SectionHeader
            key={`section:${row.tab}`}
            section={row.tab}
            label={name}
            divider={out.length > 0}
            collapsed={collapsedSections.has(sectionKey(row.tab))}
            onToggle={() => toggleSection(row.tab)}
            trailing={
              <Hint label={t("composerModelPicker.connections.settings")}>
                <button
                  type="button"
                  tabIndex={-1}
                  aria-label={t("composerModelPicker.connections.openNamed", { name })}
                  onClick={() => {
                    setOpen(false);
                    useSettingsDialogStore
                      .getState()
                      .openConnectionSettings(providerId);
                  }}
                  className="grid size-[calc(20px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground max-md:size-8"
                >
                  <HugeiconsIcon
                    icon={Settings01Icon}
                    strokeWidth={1.75}
                    className="size-3"
                  />
                </button>
              </Hint>
            }
          />,
        );
      }
      const index = indexOf.get(row.key);
      if (index !== undefined) {
        out.push(renderRow(row, index));
      }
    }
    return out;
  };

  const renderSections = () => {
    if (
      viewed === CONNECTED_TAB &&
      connectedSort === "provider" &&
      foundRows.length > 0
    ) {
      return renderConnectedGroups();
    }
    if (listSections.length === 0) {
      return shownRows.length === 0 ? renderEmpty() : shownRows.map(renderRow);
    }
    const indexOf = new Map(shownRows.map((row, i) => [row.key, i]));
    const out: ReactNode[] = [];
    const anyRows = sectionsHaveRows(listSections, foundRows);
    if (!anyRows) {
      out.push(renderEmpty());
    }
    listSections.forEach((section, i) => {
      const collapsed = collapsedSections.has(sectionKey(section));
      out.push(
        <SectionHeader
          key={`section:${section}`}
          section={section}
          label={t(SECTION_LABEL[section])}
          icon={SECTION_ICON[section]}
          divider={i > 0 || !anyRows}
          collapsed={collapsed}
          onToggle={() => toggleSection(section)}
          actions={section === "custom" ? customFolders.actions : undefined}
          trailing={i === 0 ? renderJumps(listSections.slice(1)) : undefined}
        />,
      );
      if (collapsed) {
        return;
      }
      if (section === "custom") {
        out.push(
          <Fragment key="custom-folders">{customFolders.body}</Fragment>,
        );
      }
      if (
        section === "npu" &&
        viewed === RECOMMENDED_TAB &&
        npuCatalog &&
        npuNoticeShown(npuCatalog)
      ) {
        out.push(<NpuSetupNotice key="npu-setup" catalog={npuCatalog} />);
      }
      for (const row of shownRows) {
        if (row.section === section) {
          out.push(renderRow(row, indexOf.get(row.key) ?? 0));
        }
      }
    });
    return out;
  };

  const formatGroup = (value: FormatFilter, withMedia: boolean) => (
    <>
      <DropdownMenuLabel className={MENU_LABEL}>
        {t("composerModelPicker.filter.format")}
      </DropdownMenuLabel>
      <DropdownMenuRadioGroup
        value={value}
        onValueChange={(next) => setFormatFilter(next as FormatFilter)}
      >
        {(Object.keys(FORMAT_FILTER_LABEL) as FormatFilter[])
          .filter(
            (key) =>
              (key !== "npu" || npuCatalog !== null) &&
              (key !== "media" || withMedia),
          )
          .map((key) => (
            <DropdownMenuRadioItem
              key={key}
              value={key}
              className={cn(MENU_ITEM, "gap-1.5")}
            >
              {FORMAT_DOT[key] ? (
                <span
                  className={cn(
                    "size-[calc(5px*var(--ui-space-scale,1))] shrink-0 rounded-full",
                    FORMAT_DOT[key],
                  )}
                />
              ) : null}
              {t(FORMAT_FILTER_LABEL[key])}
            </DropdownMenuRadioItem>
          ))}
      </DropdownMenuRadioGroup>
    </>
  );
  const viewedTab = tabs.find((t) => t.value === viewed);
  const connectedRowCount = externalModels?.length ?? 0;
  // Only when the tab changes, so a sideways scroll of the user's own is left alone.
  // biome-ignore lint/correctness/useExhaustiveDependencies: `viewed` is the trigger; the DOM holds the selection.
  useEffect(() => {
    tabStrip
      ?.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]')
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [tabStrip, viewed]);
  const connectionId = viewed.startsWith(EXT_PREFIX)
    ? viewed.slice(EXT_PREFIX.length)
    : null;

  return (
    <Popover open={open} onOpenChange={onOpenChange}>
      <Tooltip
        delayDuration={400}
        open={chipTipOpen}
        onOpenChange={(next) =>
          setChipTipOpen(next && chipTip && !chipIconOnly())
        }
      >
        <TooltipTrigger asChild={true}>
          <PopoverTrigger asChild={true}>
            <button
              ref={triggerRef}
              type="button"
              onPointerDown={(event) => {
                touchPress.current = !open && event.pointerType === "touch";
              }}
              className={cn(
                "unsloth-thinking-pill composer-model-chip group/chip",
                !(chosenName || modelLoading || pending) &&
                  "composer-model-chip-empty",
                monoIcons && "picker-mono",
              )}
              data-pill-label={chipLabel}
              data-pill-detail={chipDetail}
              data-tour={pane ? undefined : "chat-model-selector"}
              aria-label={
                reasoningChip
                  ? t("composerModelPicker.chip.ariaLabelWithReasoning", {
                      model: chosenVariant ? `${chipLabel} · ${chosenVariant}` : chipLabel,
                      reasoning: reasoningChip,
                    })
                  : t("composerModelPicker.chip.ariaLabel", {
                      model: chosenVariant ? `${chipLabel} · ${chosenVariant}` : chipLabel,
                    })
              }
            >
              {modelLoading || pending ? (
                <Spinner className="size-[calc(14px*var(--ui-space-scale,1))] shrink-0" />
              ) : chosenName && chosenEjectable ? (
                <Hint label={t("composerModelPicker.chip.ejectModel")}>
                  {/* biome-ignore lint/a11y/useKeyWithClickEvents: mouse-only shortcut; keyboard and screen readers eject from the panel. */}
                  <span
                    aria-hidden={true}
                    data-eject-hit={true}
                    onPointerDown={(event) => event.stopPropagation()}
                    onClick={(event) => {
                      event.stopPropagation();
                      if (chosen) {
                        eject(chosen);
                      } else if (checkpoint) {
                        source?.eject();
                      }
                    }}
                    className={cn(
                      "grid h-[calc(18px*var(--ui-space-scale,1))] shrink-0 cursor-pointer place-items-center rounded-full transition-colors hover:bg-[rgb(0_0_0_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] [@media(hover:none)]:pointer-events-none",
                      // No logo: the eject slot is zero-width until hover (-mr cancels the gap).
                      hasRowMark(chosenMark)
                        ? "-m-0.5 w-[calc(18px*var(--ui-space-scale,1))]"
                        : "-my-0.5 -mr-1.5 w-0 overflow-hidden group-hover/chip:-mx-0.5 group-hover/chip:w-[calc(18px*var(--ui-space-scale,1))]",
                    )}
                  >
                    <span className="col-start-1 row-start-1 grid place-items-center group-hover/chip:invisible">
                      <span className="composer-chip-mark flex shrink-0">
                        <RowMark row={chosenMark} />
                      </span>
                    </span>
                    <HugeiconsIcon
                      icon={RemoveCircleIcon}
                      strokeWidth={1.75}
                      className="invisible col-start-1 row-start-1 size-[calc(14px*var(--ui-space-scale,1))] composer-eject-tone group-hover/chip:visible"
                    />
                  </span>
                </Hint>
              ) : chosenName ? (
                <span className="composer-chip-mark flex shrink-0">
                  <RowMark row={chosenMark} />
                </span>
              ) : null}
              <span className="unsloth-thinking-label composer-model-chip-name truncate">
                {chipLabel}
              </span>
              {chosenVariant ? (
                <span className="unsloth-thinking-label composer-model-chip-detail max-w-[45%] shrink-0 truncate">
                  {chosenVariant}
                </span>
              ) : null}
              {(chosenName || modelLoading || pending) && !pane ? null : (
                <HugeiconsIcon
                  icon={ChevronDownStandardIcon}
                  strokeWidth={1.75}
                  className="size-[calc(14px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground"
                />
              )}
              {loraChip}
              {reasoningChip ? (
                <span className="unsloth-thinking-label composer-model-chip-detail shrink-0">
                  {reasoningChip}
                </span>
              ) : null}
            </button>
          </PopoverTrigger>
        </TooltipTrigger>
        <TooltipContent
          side="top"
          className="tooltip-compact flex items-center gap-1.5"
        >
          {effortTip ? t("composerModelPicker.chip.selectEffort") : chipDetail}
          {effortTip && modelPickerShortcut ? (
            <ShortcutKbd>
              {modelPickerShortcut}
            </ShortcutKbd>
          ) : null}
        </TooltipContent>
      </Tooltip>
      {/* No collision flip: a height change must not move the panel across the composer. */}
      <PopoverContent
        side={openSide}
        avoidCollisions={false}
        collisionPadding={PICKER_EDGE}
        align={align}
        alignOffset={alignOffset}
        ref={setPanel}
        sideOffset={dropsDown ? dropOffset : PICKER_GAP}
        data-composer-model-picker=""
        style={
          {
            "--picker-zoom-out": pickerZoomOutState,
            "--picker-min-base": `${pickerMinBase}px`,
            ...(pickerSize.scale !== 100 && {
              "--picker-element-scale": pickerSize.scale / 100,
            }),
            ...(pickerSize.width !== null && {
              "--composer-picker-w": `min(calc(${pickerSize.width}px * var(--picker-zoom-out, 1)), calc(100vw - 32px))`,
            }),
            ...(pickerSize.height !== null && {
              "--composer-picker-min-h": `min(calc(${pickerSize.height}px * var(--picker-zoom-out, 1)), var(--picker-floor, calc(100dvh - 16px)))`,
            }),
          } as CSSProperties
        }
        data-tour="chat-model-selector-popover"
        data-list-last={
          isExpanded && !hasFoot && !configTarget ? "" : undefined
        }
        data-run-settings={configTarget ? "" : undefined}
        data-picker-scaled={pickerSize.scale === 100 ? undefined : ""}
        aria-label={
          configTarget
            ? t("composerModelPicker.row.runSettingsFor", { name: configTarget.displayName })
            : undefined
        }
        className={cn(
          monoIcons && "picker-mono",
          "unsloth-plus-menu composer-model-picker relative w-(--composer-picker-w) gap-0 overflow-hidden p-2",
          openSide !== "bottom" &&
            "[--picker-floor:var(--radix-popover-content-available-height)]",
          configTarget || isExpanded
            ? "h-(--composer-picker-min-h) max-h-[var(--picker-floor,calc(100dvh-16px))]"
            : "max-h-[var(--picker-floor,calc(100dvh-16px))]",
          configTarget &&
            pickerSize.height === null &&
            "has-[[role=switch][aria-checked=true][data-advanced-settings-switch]]:h-[calc(640px*var(--ui-space-scale,1))]",
        )}
        onOpenAutoFocus={(event) => {
          const byTouch = touchPress.current;
          touchPress.current = false;
          // Radix would focus the first tab and flash its tooltip.
          event.preventDefault();
          if (isExpanded && !(byTouch && smallScreen)) {
            requestAnimationFrame(() => searchRef.current?.focus());
          }
        }}
      >
        {configTarget ? (
          <>
            <div
              ref={settingsRef}
              className="composer-run-settings min-h-0 overflow-x-hidden overflow-y-auto overscroll-none pr-[var(--run-settings-pad-r)] pl-[var(--run-settings-pad-l)] [--run-settings-pad-l:calc(22px*var(--ui-space-scale,1))] [--run-settings-pad-r:calc(22px*var(--ui-space-scale,1))]"
            >
              <ModelConfigPage
                key={modelConfigInstanceKey(
                  configTarget.configId ?? configTarget.id,
                  configTarget.ggufVariant,
                  configResident ? (source?.activeModelConfig ?? null) : null,
                )}
                target={configTarget}
                onBack={
                  configStandalone ? undefined : () => setConfigTarget(null)
                }
                focusField={configFocus ?? undefined}
                onRun={(config, isDiffusion) => {
                  supersede();
                  source?.onPick(configTarget.configId ?? configTarget.id, {
                    ...configTarget.meta,
                    config,
                    isDiffusion,
                    forceReload: true,
                  });
                  onOpenChange(false);
                }}
                loadedConfig={
                  configResident ? (source?.activeModelConfig ?? null) : null
                }
                loadedContextLength={
                  configResident ? (source?.loadedContextLength ?? null) : null
                }
                initialConfig={
                  pane?.config &&
                  modelConfigTargetIsResident({
                    target: configTarget,
                    selectedId: pane.id,
                    activeGgufVariant: pane.ggufVariant,
                    loaded: true,
                  })
                    ? pane.config
                    : null
                }
              />
            </div>
            <ListScrollbar
              target={settingsRef}
              edge={true}
              stopAt="[data-pinned-footer]"
            />
          </>
        ) : isExpanded ? (
          <>
            <div className="relative flex shrink-0 items-center gap-1">
              <div
                ref={setTabStrip}
                role="tablist"
                aria-label={t("composerModelPicker.tabs.listLabel")}
                className="composer-tab-strip flex min-w-0 flex-1 items-center gap-1 overflow-x-auto"
                onWheel={(event) => {
                  // A mouse wheel scrolls the tabs sideways; a trackpad already does.
                  if (Math.abs(event.deltaY) > Math.abs(event.deltaX)) {
                    event.currentTarget.scrollLeft += event.deltaY;
                  }
                }}
              >
                {tabs.map((t) => (
                  <TabButton
                    key={t.value}
                    tab={t}
                    shown={viewed === t.value}
                    onSelect={() => setTab(t.value)}
                    dragging={draggingTab}
                    onDragTab={setDraggingTab}
                    drop={tabDrop}
                    onDropTarget={setTabDrop}
                    onDropTab={moveTab}
                  />
                ))}
              </div>
              {(!pane || pane.loaded) &&
              (chosenEjectable || loadedModels.length > 0) &&
              !pending &&
              !modelLoading ? (
                <Button
                  variant="destructive"
                  size="xs"
                  aria-label={
                    ejectsAll
                      ? t("composerModelPicker.eject.allModels")
                      : chosenEjectable && !chosenName
                        ? t("composerModelPicker.chip.ejectModel")
                        : t("composerModelPicker.eject.named", {
                            name: chosenEjectable
                              ? (chosenName ?? "")
                              : modelDisplayName(loadedModels[0]?.id ?? "model"),
                          })
                  }
                  onClick={() => {
                    if (ejectsAll) {
                      source?.ejectAll();
                    } else if (!chosenEjectable && loadedModels[0]) {
                      source?.eject(
                        loadedModels[0].checkpoint ?? loadedModels[0].id,
                      );
                    } else if (chosen) {
                      eject(chosen);
                    } else {
                      source?.eject();
                    }
                  }}
                  className="ml-auto h-[calc(26px*var(--ui-space-scale,1))] max-md:h-8"
                >
                  <HugeiconsIcon
                    icon={RemoveCircleIcon}
                    strokeWidth={1.75}
                    className="size-[calc(14px*var(--ui-space-scale,1))]"
                  />
                  {ejectsAll ? t("composerModelPicker.eject.all") : t("composerModelPicker.row.eject")}
                </Button>
              ) : null}
              {chosenName && !noThinking && !smallScreen ? (
                <Hint label={t("composerModelPicker.sectionHeader.collapse")}>
                  <button
                    type="button"
                    aria-label={t("composerModelPicker.collapseList")}
                    aria-expanded={true}
                    onClick={() => toggleExpanded(false)}
                    className="grid size-[calc(26px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground max-md:size-9"
                  >
                    <HugeiconsIcon
                      icon={ChevronDownStandardIcon}
                      strokeWidth={1.5}
                      className="size-4 translate-x-[-0.4px] translate-y-[-0.4px] rotate-180"
                    />
                  </button>
                </Hint>
              ) : null}
            </div>
            <div className="mt-2 flex h-[calc(32px*var(--ui-space-scale,1))] shrink-0 items-center gap-2 rounded-full bg-muted pr-2 pl-3">
              <HugeiconsIcon
                icon={Search01Icon}
                strokeWidth={1.75}
                className="size-4 shrink-0 text-muted-foreground"
              />
              <SearchField
                inputRef={searchRef}
                value={query}
                onCommit={setQuery}
                onNavKey={onSearchNavKey}
                placeholder={
                  viewed === RECOMMENDED_TAB
                    ? t("composerModelPicker.search.discover")
                    : viewed === FAVORITES_TAB
                      ? t("composerModelPicker.search.favorites")
                      : viewed === DEVICE_TAB
                        ? t("composerModelPicker.search.onDevice")
                        : viewed === CONNECTED_TAB
                          ? t("composerModelPicker.search.connected")
                          : t("composerModelPicker.search.named", {
                              name: viewedTab?.label ?? "",
                            })
                }
                aria-label={t("composerModelPicker.search.ariaLabel")}
                aria-controls="composer-model-picker-list"
                aria-activedescendant={
                  highlight && active >= 0 && active < shownRows.length
                    ? `${OPTION_ID}-${active}`
                    : undefined
                }
                data-model-picker-search-input=""
                className="min-w-0 flex-1 bg-transparent text-ui-14 outline-none placeholder:text-muted-foreground"
              />
              {viewed === DEVICE_TAB ? (
                <NonModalDropdownMenu
                  align="end"
                  className="composer-filter-menu w-auto min-w-[calc(140px*var(--ui-space-scale,1))]"
                  trigger={(ref) => (
                    <button
                      ref={ref}
                      type="button"
                      aria-label={t("composerModelPicker.sort.ariaLabel", {
                        sort: t(DEVICE_SORT_LABEL[deviceSort]),
                        direction: t(
                          deviceSortDesc
                            ? "composerModelPicker.sort.descending"
                            : "composerModelPicker.sort.ascending",
                        ),
                        format: t(FORMAT_FILTER_LABEL[deviceFormat]),
                      })}
                      className="relative grid size-[calc(24px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground data-[state=open]:bg-sidebar-accent max-md:size-8"
                    >
                      <HugeiconsIcon
                        icon={FilterMailIcon}
                        strokeWidth={1.75}
                        // Lifts the glyph's ink 0.5px to centre.
                        className="size-4 -translate-y-[0.5px]"
                      />
                      {deviceFormat !== "all" ? (
                        <span className="absolute top-0.5 right-0.5 size-1.5 rounded-full bg-primary" />
                      ) : null}
                    </button>
                  )}
                >
                  <DropdownMenuLabel className={MENU_LABEL}>
                    {t("composerModelPicker.sort.label")}
                  </DropdownMenuLabel>
                  {/* As Library's columns: choosing the active sort again flips it. */}
                  <DropdownMenuRadioGroup value={deviceSort}>
                    {(Object.keys(DEVICE_SORT_LABEL) as DeviceSort[]).map(
                      (key) => {
                        const Arrow = deviceSortDesc
                          ? ArrowDownIcon
                          : ArrowUpIcon;
                        const order = DEVICE_SORT_ORDER[key];
                        const hint =
                          key === deviceSort
                            ? deviceSortDesc
                              ? order.desc
                              : order.asc
                            : DEVICE_SORT_DESC[key]
                              ? order.desc
                              : order.asc;
                        return (
                          <Hint key={key} label={t(hint)} side="left">
                            <DropdownMenuRadioItem
                              value={key}
                              className={cn(
                                MENU_ITEM,
                                "[&_[data-slot=dropdown-menu-radio-item-indicator]]:hidden",
                              )}
                              onSelect={(event) => {
                                if (key === deviceSort) {
                                  event.preventDefault();
                                  setDeviceSortDesc((desc) => !desc);
                                  return;
                                }
                                setDeviceSort(key);
                                setDeviceSortDesc(DEVICE_SORT_DESC[key]);
                              }}
                            >
                              {t(DEVICE_SORT_LABEL[key])}
                              {key === deviceSort ? (
                                <span className="absolute right-[calc(5px*var(--ui-space-scale,1))] grid size-[calc(24px*var(--ui-space-scale,1))] place-items-center rounded-full transition-colors hover:bg-[rgb(0_0_0_/_calc(0.08*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]">
                                  <Arrow className="size-3.5" strokeWidth={2} />
                                  <span className="sr-only">
                                    {t(
                                      deviceSortDesc
                                        ? "composerModelPicker.sort.descending"
                                        : "composerModelPicker.sort.ascending",
                                    )}
                                  </span>
                                </span>
                              ) : null}
                            </DropdownMenuRadioItem>
                          </Hint>
                        );
                      },
                    )}
                  </DropdownMenuRadioGroup>
                  <DropdownMenuSeparator />
                  {formatGroup(deviceFormat, hasGenerationModels)}
                </NonModalDropdownMenu>
              ) : null}
              {viewed === CONNECTED_TAB && connectedRowCount > 0 ? (
                <NonModalDropdownMenu
                  align="end"
                  className="composer-filter-menu w-auto min-w-[calc(140px*var(--ui-space-scale,1))]"
                  trigger={(ref) => (
                    <button
                      ref={ref}
                      type="button"
                      aria-label={t("composerModelPicker.sort.ariaLabel", {
                        sort: t(CONNECTED_SORT_LABEL[connectedSort]),
                        direction: t("composerModelPicker.sort.ascending"),
                        format: t(CONNECTED_MODALITY_LABEL[connectedModality]),
                      })}
                      className="relative grid size-[calc(24px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground data-[state=open]:bg-sidebar-accent max-md:size-8"
                    >
                      <HugeiconsIcon
                        icon={FilterMailIcon}
                        strokeWidth={1.75}
                        className="size-4 -translate-y-[0.5px]"
                      />
                      {connectedModality !== "all" ? (
                        <span className="absolute top-0.5 right-0.5 size-1.5 rounded-full bg-primary" />
                      ) : null}
                    </button>
                  )}
                >
                  <DropdownMenuLabel className={MENU_LABEL}>
                    {t("composerModelPicker.sort.label")}
                  </DropdownMenuLabel>
                  <DropdownMenuRadioGroup
                    value={connectedSort}
                    onValueChange={(next) =>
                      setConnectedSort(next as ConnectedSort)
                    }
                  >
                    {(Object.keys(CONNECTED_SORT_LABEL) as ConnectedSort[]).map(
                      (key) => (
                        <DropdownMenuRadioItem
                          key={key}
                          value={key}
                          className={MENU_ITEM}
                        >
                          {t(CONNECTED_SORT_LABEL[key])}
                        </DropdownMenuRadioItem>
                      ),
                    )}
                  </DropdownMenuRadioGroup>
                  <DropdownMenuSeparator />
                  <DropdownMenuLabel className={MENU_LABEL}>
                    {t("composerModelPicker.filter.modality")}
                  </DropdownMenuLabel>
                  <DropdownMenuRadioGroup
                    value={connectedModality}
                    onValueChange={(next) =>
                      setConnectedModality(next as ConnectedModality)
                    }
                  >
                    {(
                      Object.keys(
                        CONNECTED_MODALITY_LABEL,
                      ) as ConnectedModality[]
                    ).map((key) => (
                      <DropdownMenuRadioItem
                        key={key}
                        value={key}
                        className={MENU_ITEM}
                      >
                        {t(CONNECTED_MODALITY_LABEL[key])}
                      </DropdownMenuRadioItem>
                    ))}
                  </DropdownMenuRadioGroup>
                </NonModalDropdownMenu>
              ) : null}
              {source && viewed === CONNECTED_TAB ? (
                <Hint label={t("composerModelPicker.connections.hint")}>
                  <button
                    type="button"
                    aria-label={t("composerModelPicker.connections.open")}
                    onClick={() => {
                      setOpen(false);
                      useSettingsDialogStore
                        .getState()
                        .openDialog("connections");
                    }}
                    className="grid size-[calc(24px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground max-md:size-8"
                  >
                    <HugeiconsIcon
                      icon={CloudIcon}
                      strokeWidth={1.75}
                      className="size-4"
                    />
                  </button>
                </Hint>
              ) : null}
              {viewed === RECOMMENDED_TAB ? (
                <NonModalDropdownMenu
                  align="end"
                  className="composer-filter-menu w-auto min-w-[calc(140px*var(--ui-space-scale,1))]"
                  trigger={(ref) => (
                    <button
                      ref={ref}
                      type="button"
                      aria-label={t(
                        fitOnDeviceOnly
                          ? "composerModelPicker.filter.ariaLabelFit"
                          : "composerModelPicker.filter.ariaLabel",
                        { format: t(FORMAT_FILTER_LABEL[formatFilter]) },
                      )}
                      className="relative grid size-[calc(24px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground data-[state=open]:bg-sidebar-accent max-md:size-8"
                    >
                      <HugeiconsIcon
                        icon={FilterMailIcon}
                        strokeWidth={1.75}
                        className="size-4 -translate-y-[0.5px]"
                      />
                      {fitOnDeviceOnly || formatFilter !== "all" ? (
                        <span className="absolute top-0.5 right-0.5 size-1.5 rounded-full bg-primary" />
                      ) : null}
                    </button>
                  )}
                >
                  {formatGroup(formatFilter, false)}
                  <DropdownMenuSeparator />
                  <Hint
                    label={t("composerModelPicker.filter.fitOnlyHint")}
                    side="left"
                  >
                    <DropdownMenuItem
                      role="menuitemcheckbox"
                      aria-checked={fitOnDeviceOnly}
                      onSelect={(event) => {
                        event.preventDefault();
                        setFitOnDeviceOnly(!fitOnDeviceOnly);
                      }}
                      className={cn(MENU_ITEM, "gap-1.5 pr-2.5 pl-1.5")}
                    >
                      <span
                        aria-hidden={true}
                        className={cn(
                          "grid size-[calc(11px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full border",
                          fitOnDeviceOnly
                            ? "border-primary bg-primary !text-primary-foreground"
                            : "border-[color-mix(in_oklab,var(--foreground)_calc(30%*var(--contrast-edge-gain,1)),transparent)]",
                        )}
                      >
                        {fitOnDeviceOnly ? (
                          <HugeiconsIcon
                            icon={Tick02Icon}
                            strokeWidth={2.5}
                            // !, on every element: the menu item's hover rule recolours each descendant.
                            className="size-2 !text-primary-foreground [&_*]:!text-primary-foreground"
                          />
                        ) : null}
                      </span>
                      {t("composerModelPicker.filter.fitOnly")}
                    </DropdownMenuItem>
                  </Hint>
                </NonModalDropdownMenu>
              ) : null}
              {source && connectionId ? (
                <Hint label={t("composerModelPicker.connections.settings")}>
                  <button
                    type="button"
                    aria-label={t("composerModelPicker.connections.openNamed", {
                      name: viewedTab?.label ?? "",
                    })}
                    onClick={() => {
                      setOpen(false);
                      useSettingsDialogStore
                        .getState()
                        .openConnectionSettings(connectionId);
                    }}
                    className="grid size-[calc(24px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground max-md:size-8"
                  >
                    <HugeiconsIcon
                      icon={CloudIcon}
                      strokeWidth={1.75}
                      className="size-4"
                    />
                  </button>
                </Hint>
              ) : source &&
                viewed !== DEVICE_TAB &&
                viewed !== RECOMMENDED_TAB &&
                viewed !== CONNECTED_TAB ? (
                <Hint label={t("composerModelPicker.hub.hint")}>
                  <button
                    type="button"
                    aria-label={t("composerModelPicker.hub.open")}
                    onClick={() => {
                      setOpen(false);
                      void navigate({
                        to: "/hub",
                        search: { tab: "downloaded" },
                      });
                    }}
                    className="grid size-[calc(24px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground max-md:size-8"
                  >
                    <HugeiconsIcon
                      icon={DashboardCircleIcon}
                      strokeWidth={1.75}
                      className="size-4"
                    />
                  </button>
                </Hint>
              ) : null}
            </div>
            <div
              ref={attachList}
              id="composer-model-picker-list"
              data-model-picker-list=""
              onMouseLeave={() => setHighlight(false)}
              // biome-ignore lint/a11y/useSemanticElements: a <select> cannot hold each row's buttons.
              role="listbox"
              tabIndex={-1}
              aria-label={viewedTab?.label}
              className="composer-model-list flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto overflow-x-hidden pt-[calc(9px*var(--ui-space-scale,1))] pb-[calc(14px*var(--ui-space-scale,1))]"
            >
              {renderList()}
              {viewed === RECOMMENDED_TAB && hubSearch.hasMore ? (
                <div
                  ref={hubSentinelRef}
                  className="flex h-[calc(30px*var(--ui-space-scale,1))] shrink-0 items-center justify-center"
                >
                  {hubSearch.isLoadingMore ? (
                    <Spinner className="size-[calc(14px*var(--ui-space-scale,1))] text-muted-foreground" />
                  ) : null}
                </div>
              ) : null}
            </div>
            <ListScrollbar target={listRef} />
          </>
        ) : (
          <div className="group/collapsed flex h-[calc(32px*var(--ui-space-scale,1))] w-full shrink-0 items-center max-md:h-10">
            <button
              type="button"
              aria-expanded={false}
              aria-label={t("composerModelPicker.showAll", { name: chosenName })}
              onClick={expand}
              // 1px up, matching the gap above the first control below the line.
              className="flex min-w-0 flex-1 items-center gap-2.5 self-stretch pr-3 pb-[calc(2px*var(--ui-space-scale,1))] pl-3 text-left text-ui-14"
            >
              {pending || modelLoading ? (
                <Spinner className="size-[calc(14px*var(--ui-space-scale,1))] shrink-0" />
              ) : (
                <RowMark row={chosenMark} />
              )}
              <span className="truncate">{chosenName}</span>
              {chosenVariant ? (
                <span className="max-w-[45%] shrink-0 truncate text-ui-12 text-muted-foreground">
                  {chosenVariant}
                </span>
              ) : null}
              {!pending && chosenLoaded ? (
                <Hint label={t("composerModelPicker.status.loaded")}>
                  <span className="size-[calc(6px*var(--ui-space-scale,1))] shrink-0 rounded-full bg-status-success" />
                </Hint>
              ) : null}
            </button>
            {!pending && chosenEjectable && !modelLoading ? (
              <Button
                variant="destructive"
                size="xs"
                aria-label={t("composerModelPicker.eject.named", { name: chosenName })}
                onClick={() => (chosen ? eject(chosen) : source?.eject())}
                className="h-[calc(26px*var(--ui-space-scale,1))] max-md:h-8"
              >
                <HugeiconsIcon
                  icon={RemoveCircleIcon}
                  strokeWidth={1.75}
                  className="size-[calc(14px*var(--ui-space-scale,1))]"
                />
                {t("composerModelPicker.row.eject")}
              </Button>
            ) : null}
            <button
              type="button"
              tabIndex={-1}
              aria-hidden={true}
              onClick={expand}
              className="ml-1 grid size-[calc(26px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full text-muted-foreground transition-colors group-hover/collapsed:text-foreground hover:bg-sidebar-accent max-md:size-9"
            >
              <HugeiconsIcon
                icon={ChevronDownStandardIcon}
                strokeWidth={1.5}
                className="size-4 translate-x-[-0.4px] translate-y-[0.4px]"
              />
            </button>
          </div>
        )}
        {hasFoot && !configTarget ? (
          <div
            className={cn(
              "flex shrink-0 flex-col gap-0.5",
              isExpanded
                ? "border-t border-border pt-[calc(5px*var(--ui-space-scale,1))]"
                : "mt-[calc(6px*var(--ui-space-scale,1))] border-t border-border pt-[calc(4px*var(--ui-space-scale,1))]",
            )}
          >
            {showThinkingSwitch ? (
              <SwitchRow
                label={t("composerModelPicker.chip.thinking")}
                hint={
                  reasoning.lockedOn
                    ? t("composerModelPicker.foot.alwaysOn")
                    : reasoning.disabled
                      ? t("composerModelPicker.foot.loadFirst")
                      : undefined
                }
                checked={reasoning.enabled}
                disabled={reasoning.lockedOn || reasoning.disabled}
                onChange={reasoning.setEnabled}
              />
            ) : null}
            {showPreserve ? (
              <SwitchRow
                label={t("composerModelPicker.foot.preserveThinking")}
                checked={reasoning.preserve}
                disabled={reasoning.disabled}
                onChange={reasoning.setPreserve}
              />
            ) : null}
            {showFastSwitch ? (
              <SwitchRow
                label={t("composerModelPicker.foot.fastMode")}
                checked={reasoning.fast}
                onChange={reasoning.setFast}
              />
            ) : null}
            {showEffort ? (
              <div className="px-3 pt-0.5 pb-1.5">
                <EffortSlider
                  title={t("composerModelPicker.foot.effort")}
                  hint={
                    <>
                      {t("composerModelPicker.chip.selectEffort")}
                      {modelPickerShortcut ? (
                        <ShortcutKbd>{modelPickerShortcut}</ShortcutKbd>
                      ) : null}
                    </>
                  }
                  accessory={
                    reasoning.supportsFast ? (
                      <Hint
                        label={reasoning.codexFast
                          ? t("composerModelPicker.foot.codexFastHint")
                          : t("composerModelPicker.foot.fastMode")}
                      >
                        <button
                          type="button"
                          role="switch"
                          aria-checked={reasoning.fast}
                          aria-label={t("composerModelPicker.foot.fastMode")}
                          onClick={() => reasoning.setFast(!reasoning.fast)}
                          className={cn(
                            "grid size-[calc(32px*var(--ui-space-scale,1))] shrink-0 place-items-center rounded-full transition-colors hover:bg-sidebar-accent",
                            reasoning.fast
                              ? "text-primary"
                              : "text-muted-foreground hover:text-foreground",
                          )}
                        >
                          <HugeiconsIcon
                            icon={FlashIcon}
                            strokeWidth={1.75}
                            className={cn(
                              "size-4",
                              reasoning.fast && "[&_path]:fill-current",
                            )}
                          />
                        </button>
                      </Hint>
                    ) : undefined
                  }
                  levels={reasoning.levels}
                  value={reasoning.value}
                  onChange={reasoning.setValue}
                  disabled={reasoning.disabled}
                />
              </div>
            ) : null}
            {ownsReasoning && reasoning.thinksWithTools ? (
              <p className="px-3 pb-1.5 text-ui-12 text-muted-foreground">
                {t("composerModelPicker.foot.inklingTools")}
              </p>
            ) : null}
          </div>
        ) : null}
        {open && tagUpdateInfo && !tagUpdateInfo.disabled ? (
          <UpdateConfirmDialog
            open={true}
            onOpenChange={(next) => {
              if (!next) {
                setTagUpdate(null);
              }
            }}
            title={tagUpdateInfo.title}
            description={tagUpdateInfo.description}
            updating={false}
            onConfirm={() => {
              setTagUpdate(null);
              void Promise.resolve()
                .then(tagUpdateInfo.onConfirm)
                .catch((err) => {
                  toast.error(
                    err instanceof Error
                      ? err.message
                      : t("composerModelPicker.toasts.updateFailed"),
                  );
                });
            }}
          />
        ) : null}
      </PopoverContent>
      {connectedSettings && pageActive
        ? renderConnectedSettings(connectedSettings.row, connectedSettings.view)
        : null}
      <TransportConflictDialog
        conflict={updateConflict}
        onCancel={() => {
          if (updateConflictKey) {
            downloadManager.cancelConflict(updateConflictKey);
          }
          setUpdateConflictKey(null);
        }}
        onKeepTransport={() => {
          if (updateConflictKey) {
            downloadManager.resumeConflict(updateConflictKey);
          }
          setUpdateConflictKey(null);
        }}
        onSwitchTransport={() => {
          if (updateConflictKey) {
            downloadManager.restartConflict(updateConflictKey);
          }
          setUpdateConflictKey(null);
        }}
      />
    </Popover>
  );
});
