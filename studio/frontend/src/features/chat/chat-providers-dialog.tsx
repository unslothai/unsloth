// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { visibleInterval } from "@/lib/visible-interval";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { CustomIconPicker } from "@/components/custom-icon-picker";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import { Label } from "@/components/ui/label";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { openExternalLink } from "@/lib/open-link";
import {
  ArrowUpRight01Icon,
  Refresh01Icon,
  ViewIcon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  ArrowLeftIcon,
} from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { Fragment, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { toast } from "sonner";
import {
  type ProviderIconShape,
  useProviderIcon,
  useProviderIconShape,
  useProviderIconsStore,
} from "./stores/provider-icons-store";
import { useIsAccountOwner, useLoginMode } from "@/features/auth";
import { useSettingsDialogStore } from "@/features/settings";
import { useT } from "@/i18n";
import { ApiProviderLogo } from "./api-provider-logo";
import { ConnectionGallery, buildConnectionGallery } from "./connection-gallery";
import { ConnectionModelList } from "./connection-model-list";
import { ConnectionRow, ConnectionStatusLine } from "./connection-row";
import {
  type ConnectionCheck,
  checkFailureDetail,
  connectionStatus,
  formatCheckedAgo,
  splashResponseNames,
  suggestedModelIds,
} from "./connection-status";
import {
  isOlderModel,
  modelCatalogVersion,
  resolveModelCatalogEntry,
  subscribeModelCatalog,
} from "./model-catalog";

import { connectionModelLabel, useClaudeAgentModelNames } from "./claude-agent";
import { ClaudeAgentSetup, ClaudeExperimentalBadge } from "./claude-agent-status";
import { ManagedEngineHint, isManagedEngineType } from "./managed-engine-hint";
import { GitHubCopilotConnect } from "./github-copilot-connect";
import { OpenAICodexConnect } from "./openai-codex-connect";
import {
  type CodexSubscriptionModels,
  type ProviderAuthStatus,
  type ConnectionApiType,
  type ProviderRegistryEntry,
  createProviderConfig,
  deleteProviderConfig,
  fetchCodexSubscriptionModels,
  listProviderModels,
  listProviderRegistry,
  testProviderConnection,
  updateProviderConfig,
} from "./api/providers-api";

import {
  type CustomReasoningConfig,
  normalizeCustomReasoningConfig,
} from "./custom-reasoning";
import { normalizeProviderBaseUrl } from "./provider-base-url";
import { resolveProviderCredentialEdit } from "./provider-credential-edit";
import {
  externalMaxTokensUnboundedAtMax,
  getExternalMinOutputTokens,
} from "./provider-capabilities";
import type { ExternalProviderConfig } from "./external-providers";
import {
  CLAUDE_AGENT_PROVIDER_TYPE,
  CUSTOM_PROVIDER_PRESETS,
  allowsManualModelIdsWithCatalog,
  buildExternalModelId,
  customProviderBaseUrlPlaceholder,
  customProviderDisplayName,
  customProviderModelIdsPlaceholder,
  customProviderApiKeyUrl,
  customProviderDefaultBaseUrl,
  connectionCheckNeedsModel,
  isCloudPresetProviderType,
  FIRST_TOKEN_TIMEOUT_MAX_MINUTES,
  PROVIDER_MAX_OUTPUT_TOKENS_MIN,
  connectionApiFields,
  getExternalProviderApiKey,
  connectionPickerValue,
  isCustomProviderType,
  isOpenCodeProviderType,
  OPENCODE_PLANS,
  isDecisionConnection,
  LEGACY_CUSTOM_PROVIDER_TYPE,
  REMOTE_UNSLOTH_PROVIDER_TYPE,
  newConnectionRequestType,
  CUSTOM_PROVIDER_DISPLAY_NAME,
  getProviderModelCapabilities,
  learnCatalogModelCapabilities,
  NEW_MODEL_CHECK_INTERVALS,
  isNewModelCheckInterval,
  newModelCheckOf,
  type NewModelCheckInterval,
  providerModelSupportsStudioTools,
  setProviderModelCapabilities,
  removeExternalProviderApiKey,
  supportsProviderMaxOutputTokens,
  supportsProviderReasoningToggle,
  supportsRemoteModelCatalog,
  toExternalBackendProviderType,
} from "./external-providers";
import { clearDeletedProviderSelection } from "./stores/chat-runtime-store";
import { useConnectionChecksStore } from "./stores/connection-checks-store";
import { learnServedWindows } from "./served-windows";
import {
  providerSavesInFlight,
  useExternalProvidersStore,
} from "./stores/external-providers-store";
import {
  autoTickLimit,
  autoTicksNewlyListedModels,
  codexCapabilitiesWithPlanModels,
  MAX_AUTO_TICKED_MODELS,
  pruneProviderModelIds,
  refreshModelsDevCatalog,
  refreshProviderModelCatalogs,
  syncExternalProvidersFromBackend,
  withNewlyListedModels,
  withNewlyOfferedCodexModels,
} from "./sync-external-providers";
import { extraHeadersToDraft, parseExtraHeadersDraft } from "./extra-headers";
import {
  AUTO_COMPACT_PERCENT_DEFAULT,
  AUTO_COMPACT_PERCENT_MAX,
  AUTO_COMPACT_PERCENT_MIN,
  AUTO_COMPACT_PERCENT_STEP,
  formatAutoCompactPercent,
  normalizeAutoCompactPercent,
  normalizeAutoCompactPercentByModel,
  normalizeCompactionMode,
  parseAutoCompactPercent,
  parseAutoCompactPercentByModel,
  type ProviderCompactionMode,
} from "./utils/auto-compaction";
import { applyTemporaryChatDefault } from "./utils/temporary-chat-default";
import { SettingsSection } from "@/features/settings/components/settings-section";
import {
  compactHaystackHasTerms,
  compactSearchHaystack,
  compactSearchTerms,
} from "@/lib/search-match";
import {
  learnModelDisplayNames,
  providerModelDisplayName,
  useModelDisplayNamesVersion,
} from "./model-display-names";

const PROVIDER_FORM_EASE: [number, number, number, number] = [
  0.165, 0.84, 0.44, 1,
];
const PROVIDER_FORM_DURATION = 0.2;
const NEW_MODEL_CHECK_LABELS: Record<NewModelCheckInterval, string> = {
  launch: "Every launch",
  daily: "Daily",
  weekly: "Weekly",
  off: "Off",
};
const CUSTOM_PROVIDER_MISSING_KEY_MESSAGE =
  "No API key found. Add a valid API key for this provider.";
const HIDDEN_PROVIDER_TYPES = new Set(["qwen", "opencode_go"]);

// Ends the open provider menu just above this item so the rows from it on need a scroll.
function capProviderMenuAtItem(item: HTMLElement | null) {
  const content = item?.closest<HTMLElement>("[data-slot=select-content]");
  if (!item || !content) return;
  // offsetTop chain, not getBoundingClientRect: the open animation scales the menu.
  let top = 0;
  for (
    let node: HTMLElement | null = item;
    node && node !== content;
    node = node.offsetParent as HTMLElement | null
  ) {
    top += node.offsetTop;
  }
  top += Number.parseFloat(getComputedStyle(content).paddingBottom) || 0;
  content.style.maxHeight = `min(var(--radix-select-content-available-height), ${top}px)`;
}

/** Fades the picker's top or bottom edge while more rows lie beyond it. */
function fadeProviderMenuEdges(content: HTMLElement | null) {
  const viewport = content?.querySelector<HTMLElement>("[data-radix-select-viewport]");
  if (!viewport) return;
  const update = () => {
    const above = viewport.scrollTop > 1;
    const below = viewport.scrollTop + viewport.clientHeight < viewport.scrollHeight - 1;
    const mask = `linear-gradient(to bottom, ${above ? "transparent" : "#000"} 0, #000 28px, #000 calc(100% - 28px), ${below ? "transparent" : "#000"} 100%)`;
    viewport.style.maskImage = mask;
    viewport.style.setProperty("-webkit-mask-image", mask);
  };
  update();
  // The menu is capped after mount, so measure again once that lands.
  const frame = requestAnimationFrame(update);
  viewport.addEventListener("scroll", update, { passive: true });
  return () => {
    cancelAnimationFrame(frame);
    viewport.removeEventListener("scroll", update);
  };
}

function hasPublicModelCatalog(providerType: string | null | undefined): boolean {
  return providerType === "openrouter";
}

/** Once a provider has listed its models, the registry's suggestions only order that list. */
export function liveModelSeeds(seeds: string[], live: string[]): string[] {
  if (live.length === 0) return seeds;
  return seeds.filter((id) => live.includes(id));
}

export function withSavedModelIds(catalog: string[], saved: string[]): string[] {
  return [...catalog, ...saved.filter((id) => !catalog.includes(id))];
}

/** Listed ids stay ticked; typed ids also stay in the manual box, so an endpoint that lists only loaded models cannot drop them. */
export function splitSavedModelIds(
  models: string[],
  catalog: string[],
  typed: string[],
): { selected: string[]; manual: string[] } {
  const listed = new Set(catalog);
  const manual = new Set(typed);
  return {
    selected: models.filter((id) => listed.has(id)),
    manual: models.filter((id) => !listed.has(id) || manual.has(id)),
  };
}

/** A ticked id first, then a typed id the endpoint lists (loaded), then any typed id. */
export function probeModelId(
  selected: string[],
  manualText: string,
  catalog: string[],
): string | null {
  const typed = parseManualModelIds(manualText);
  return selected[0] ?? typed.find((id) => catalog.includes(id)) ?? typed[0] ?? null;
}

function parseManualModelIds(text: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of text.split(/[\n,]+/)) {
    const id = raw.trim();
    if (!id || seen.has(id)) continue;
    seen.add(id);
    out.push(id);
  }
  return out;
}

/** Unticking a listed id that was typed removes it from the manual box too, or it would stay enabled. */
export function uncheckModelIds(
  selected: string[],
  manualText: string,
  drop: ReadonlySet<string>,
): { selected: string[]; manualText: string } {
  const typed = parseManualModelIds(manualText);
  return {
    selected: selected.filter((id) => !drop.has(id)),
    manualText: typed.some((id) => drop.has(id))
      ? typed.filter((id) => !drop.has(id)).join("\n")
      : manualText,
  };
}

const EMPTY_CATALOG_HINTS: Record<string, { title: string; description: string }> =
  {
    ollama: {
      title: "No local Ollama models found.",
      description:
        "Run `ollama pull <model>` in a terminal, then reload — or enter a model ID manually below.",
    },
    llama_cpp: {
      title: "No llama.cpp models found.",
      description:
        "Ensure llama-server is running with models loaded, then reload — or enter model IDs manually below.",
    },
    sglang: {
      title: "No SGLang models found.",
      description:
        "Ensure the SGLang server is running, then reload — or enter model IDs manually below.",
    },
    splash: {
      title: "No Splash models found.",
      description: "Check that your Splash server is running, then reload or enter a model ID below.",
    },
    vllm: {
      title: "No vLLM models found.",
      description:
        "Ensure the vLLM server is running and models are loaded, then reload — or enter model IDs manually below.",
    },
  };

const SYSTEM_ONE_EMPTY_CATALOG_HINT = {
  title: "No decision models found on this server.",
  description:
    "Type the model name in the box below. For another Unsloth server, type default.",
};

function emptyCatalogHint(providerType: string): {
  title: string;
  description: string;
} {
  return (
    EMPTY_CATALOG_HINTS[providerType] ?? {
      title: "No models returned by this provider.",
      description: "Enter model IDs manually below, or check the server.",
    }
  );
}

function shouldAppendOpenAiVersionPath(providerType: string): boolean {
  return (
    providerType === "ollama" ||
    providerType === "llama_cpp" ||
    providerType === "vllm" ||
    providerType === "sglang" ||
    providerType === "splash" ||
    providerType === REMOTE_UNSLOTH_PROVIDER_TYPE ||
    providerType === LEGACY_CUSTOM_PROVIDER_TYPE
  );
}

function shouldShowProviderApiType(providerType: string): boolean {
  return providerType === LEGACY_CUSTOM_PROVIDER_TYPE;
}

type FormCheck =
  | { state: "checking" }
  | { state: "ok"; message: string }
  | { state: "error"; message: string; auth: boolean };

// Shorter than this is still being typed, not pasted.
const MIN_AUTO_CHECK_KEY_LENGTH = 16;
const AUTO_CHECK_DELAY_MS = 700;
// Not a model ID any provider uses; Radix Select needs a non-empty value.
const AUTO_COMPACT_ALL_MODELS = "\u0000all-models";
const CONNECTION_CHECK_TTL_MS = 10 * 60 * 1000;
const KEY_REJECTED_PATTERN = /rejected the API key|refused the API key/i;
// Their /models answers without auth (backend _KEY_CHECKED_PROVIDERS), so listing proves nothing about a key.
const KEY_CHECKED_SEPARATELY = new Set(["openrouter", "huggingface", "vercel"]);

/** The backend's list order: own connections by age, then the ones the owner shared. */
function byListOrder(a: ExternalProviderConfig, b: ExternalProviderConfig): number {
  return (
    Number(a.sharedByOwner === true) - Number(b.sharedByOwner === true) || a.createdAt - b.createdAt
  );
}

function endpointHost(baseUrl: string): string {
  try {
    return new URL(baseUrl).host;
  } catch {
    return baseUrl;
  }
}

function formatModelSummary(
  providerType: string,
  models: string[],
  claudeAgentNames: Record<string, string>,
): string {
  if (models.length === 0) {
    return "No models enabled";
  }
  const visible = models
    .slice(0, 4)
    .map((model) => connectionModelLabel(providerType, model, claudeAgentNames));
  const remaining = models.length - visible.length;
  return `${visible.join(", ")}${remaining > 0 ? ` +${remaining}` : ""}`;
}

interface ChatProvidersSettingsProps {
  providers: ExternalProviderConfig[];
  onProvidersChange: (providers: ExternalProviderConfig[]) => void;
  /** Open this connection's edit form on arrival; ignored until `providers` has the id. */
  openProviderId?: string | null;
  onOpenProviderConsumed?: () => void;
  onClose?: () => void;
}

export { codexCapabilitiesWithPlanModels };

export function resolveCodexPickerModels(
  savedModels: string[],
  listed: CodexSubscriptionModels | null,
): { catalog: string[]; selected: string[] } {
  // Only the plan's own catalog can retire a slug; without it the saved models stand.
  const planListed = listed?.source === "subscription" && listed.models.length > 0;
  if (!planListed) {
    const catalog = [...new Set(savedModels)];
    return { catalog, selected: catalog };
  }
  const offeredIds = listed.models.map((model) => model.id);
  // "Hide" retires from the picker, not from use; only slugs the plan no longer returns retire.
  const known = new Set((listed.known ?? listed.models).map((model) => model.id));
  const selected =
    savedModels.length > 0 ? savedModels.filter((model) => known.has(model)) : offeredIds;
  const catalog = [...new Set([...offeredIds, ...selected])];
  return { catalog, selected };
}

type FirstTokenMode = "settings" | "custom" | "unlimited";

export function ChatProvidersSettings({
  providers,
  onProvidersChange,
  openProviderId = null,
  onOpenProviderConsumed,
  onClose,
}: ChatProvidersSettingsProps) {
  const providersRef = useRef(providers);
  // Re-render when a listing learns model names.
  useModelDisplayNamesVersion();
  const seededProviderTypeRef = useRef<string | null>(null);
  const seededModelsRef = useRef<string[]>([]);
  // One object per automatic load: a reopened form reuses the key, never the request.
  const autoLoadedCatalogRef = useRef<{ key: string } | null>(null);
  const [page, setPage] = useState<"list" | "form">("list");
  const t = useT();
  const navigate = useNavigate();
  const [providerType, setProviderType] = useState<string>("");
  const [apiKey, setApiKey] = useState("");
  const [showApiKey, setShowApiKey] = useState(false);

  const [clearApiKeyRequested, setClearApiKeyRequested] = useState(false);
  const [baseUrlDraft, setBaseUrlDraft] = useState("");
  const [apiType, setApiType] = useState<ConnectionApiType>("chat_completions");
  const [maxOutputTokensDraft, setMaxOutputTokensDraft] = useState("");
  const [firstTokenModeDraft, setFirstTokenModeDraft] =
    useState<FirstTokenMode>("settings");
  const [firstTokenMinutesDraft, setFirstTokenMinutesDraft] = useState("");
  // A pre-percent token limit, kept until a percent replaces it.
  const [legacyAutoCompactTokens, setLegacyAutoCompactTokens] = useState<
    number | null
  >(null);
  const [autoCompactPercentDraft, setAutoCompactPercentDraft] = useState("");
  const [autoCompactByModelDraft, setAutoCompactByModelDraft] = useState<
    Record<string, string>
  >({});
  // Which model the slider edits; "" is the setting for all models.
  const [autoCompactScope, setAutoCompactScope] = useState("");
  const [compactionModeDraft, setCompactionModeDraft] =
    useState<ProviderCompactionMode>("summary");
  const [extraHeadersDraft, setExtraHeadersDraft] = useState("");
  const [editingBackendProviderType, setEditingBackendProviderType] = useState<
    string | null
  >(null);
  const [editingProviderId, setEditingProviderId] = useState<string | null>(
    null,
  );
  const [registry, setRegistry] = useState<ProviderRegistryEntry[]>([]);
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [responseNames, setResponseNames] = useState<ReadonlyMap<string, string>>();
  const [selectedModelIds, setSelectedModelIds] = useState<string[]>([]);
  const [providersReady, setProvidersReady] = useState(false);
  const [syncingProviders, setSyncingProviders] = useState(false);
  const [registryLoading, setRegistryLoading] = useState(false);
  const [modelsLoading, setModelsLoading] = useState(false);
  // Kept apart from modelsLoading: an automatic catalog load must not hold up saving.
  const [catalogAutoLoad, setCatalogAutoLoad] = useState<{ key: string } | null>(null);
  const codexCatalogRequestRef = useRef(0);
  const [mutatingProvider, setMutatingProvider] = useState(false);
  const disabledProviders = useExternalProvidersStore((s) => s.disabledProviders);
  const setDisabledProviders = useExternalProvidersStore((s) => s.setDisabledProviders);
  const checks = useConnectionChecksStore((s) => s.checks);
  const checkingIds = useConnectionChecksStore((s) => s.checking);
  const [formCheck, setFormCheck] = useState<FormCheck | null>(null);
  const formCheckRequestRef = useRef(0);
  const checkedKeyRef = useRef("");
  const [testingDraft, setTestingDraft] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [now, setNow] = useState(() => Date.now());
  // Re-render when a catalog refresh lands, so the freshness line follows it.
  useSyncExternalStore(subscribeModelCatalog, modelCatalogVersion);
  const [pendingDeleteProvider, setPendingDeleteProvider] =
    useState<ExternalProviderConfig | null>(null);
  const [manualModelIds, setManualModelIds] = useState("");
  const [modelSearchQuery, setModelSearchQuery] = useState("");
  const [customProviderName, setCustomProviderName] = useState(
    CUSTOM_PROVIDER_DISPLAY_NAME,
  );
  const [isReasoningModel, setIsReasoningModel] = useState(false);
  const [reasoningConfig, setReasoningConfig] = useState<CustomReasoningConfig | null>(null);
  const [autoReloadModels, setAutoReloadModels] = useState(false);
  const [sharedDraft, setSharedDraft] = useState(false);
  const [requestUsage, setRequestUsage] = useState(false);
  const [remoteToolsOnly, setRemoteToolsOnly] = useState(false);
  const isRemoteUnsloth = providerType === REMOTE_UNSLOTH_PROVIDER_TYPE;
  const remoteToolsRef = useRef<HTMLButtonElement | null>(null);
  const showRemoteTools = useSettingsDialogStore(
    (s) => s.scrollTarget === "connections-remote-tools",
  );
  useEffect(() => {
    if (!showRemoteTools || page !== "form" || !isRemoteUnsloth || !advancedOpen) return;
    const frame = window.requestAnimationFrame(() => {
      remoteToolsRef.current?.scrollIntoView({ block: "center" });
      remoteToolsRef.current?.focus({ preventScroll: true });
      useSettingsDialogStore.getState().consumeScrollTarget("connections-remote-tools");
    });
    return () => window.cancelAnimationFrame(frame);
  }, [showRemoteTools, page, isRemoteUnsloth, advancedOpen]);
  const isAccountOwner = useIsAccountOwner();
  const loginMode = useLoginMode();
  const modelFieldsAtOpenRef = useRef<string | null>(null);
  const reduceMotion = useReducedMotion();
  const connectionsEnabled = useExternalProvidersStore(
    (s) => s.connectionsEnabled,
  );
  const setConnectionsEnabled = useExternalProvidersStore(
    (s) => s.setConnectionsEnabled,
  );
  const [newModelCheckDraft, setNewModelCheckDraft] =
    useState<NewModelCheckInterval>("daily");
  const isCustomProvider = isCustomProviderType(providerType);
  const decisionsOnly = isDecisionConnection({
    providerType,
    decisionsOnly: apiType === "systemone",
  });
  // a connection being created has no stored type yet, so only the UI type can decide
  const supportsMaxOutputTokens = supportsProviderMaxOutputTokens(
    providerType,
    editingProviderId ? editingBackendProviderType : null,
  ) && !decisionsOnly;
  const supportsAutoCompactTokens =
    Boolean(providerType) && providerType !== "github_copilot" && !decisionsOnly;
  const supportsFirstTokenWait =
    supportsAutoCompactTokens &&
    providerType !== "openai_codex" &&
    providerType !== REMOTE_UNSLOTH_PROVIDER_TYPE;
  const autoCompactModels = useMemo(
    () => [...new Set([...selectedModelIds, ...parseManualModelIds(manualModelIds)])],
    [selectedModelIds, manualModelIds],
  );
  const autoCompactModel = autoCompactModels.includes(autoCompactScope)
    ? autoCompactScope
    : null;
  const autoCompactModelWindow = autoCompactModel
    ? (resolveModelCatalogEntry(providerType, autoCompactModel)?.contextLength ??
      null)
    : null;
  const readPercent = (draft: string): number | null => {
    try {
      return parseAutoCompactPercent(draft);
    } catch {
      return null;
    }
  };
  const allModelsPercent =
    readPercent(autoCompactPercentDraft) ?? AUTO_COMPACT_PERCENT_DEFAULT;
  const autoCompactDraft = autoCompactModel
    ? (autoCompactByModelDraft[autoCompactModel] ?? "")
    : autoCompactPercentDraft;
  const autoCompactPercent = readPercent(autoCompactDraft) ?? allModelsPercent;
  const setAutoCompactDraft = (value: string) =>
    autoCompactModel
      ? setAutoCompactByModelDraft((drafts) => ({
          ...drafts,
          [autoCompactModel]: value,
        }))
      : setAutoCompactPercentDraft(value);
  const autoCompactOverrideCount = autoCompactModels.filter(
    (model) => (autoCompactByModelDraft[model] ?? "").trim() !== "",
  ).length;
  const showReasoningToggle = supportsProviderReasoningToggle(providerType);
  // Legacy OpenAI rows also appear as Custom in the UI, but must not gain this opt-in.
  const isCustomReasoningConnection =
    providerType === LEGACY_CUSTOM_PROVIDER_TYPE &&
    (!editingProviderId || editingBackendProviderType === "custom");
  const showCustomReasoning =
    isCustomReasoningConnection && apiType === "chat_completions";
  // Unsloth runs Search, Tools, MCP and RAG on this machine for any provider advertising the
  // capability, with no extra opt-in. Say so where the connection is created: tool results
  // also travel back to the provider as the next turn's input.
  const runsStudioToolsLocally =
    !decisionsOnly &&
    providerModelSupportsStudioTools(
      toExternalBackendProviderType(providerType),
      null,
    ) === true;

  const chooseProviderType = (value: string) => {
    if (editingProviderId) return;
    if (!(isOpenCodeProviderType(providerType) && isOpenCodeProviderType(value))) {
      setApiKey("");
    }
    formCheckRequestRef.current += 1;
    // The retired load no longer owns the form, so it will not clear this itself.
    setModelsLoading(false);
    checkedKeyRef.current = "";
    setFormCheck(null);
    setProviderType(value);
    setReasoningConfig(null);
    setResponseNames(undefined);
    setAvailableModels([]);
    setSelectedModelIds([]);
    setManualModelIds("");
    setModelSearchQuery("");
    setShowOlderModels(false);
    if (isCustomProviderType(value)) {
      setCustomProviderName(customProviderDisplayName(value));
    }
  };

  const registryByType = useMemo(
    () => new Map(registry.map((entry) => [entry.provider_type, entry])),
    [registry],
  );
  // Decision-only connections (TypeSafe, Liquid AI) sit last, below the menu's fold.
  const menuRegistry = useMemo(() => {
    const visible = registry.filter(
      (entry) => !HIDDEN_PROVIDER_TYPES.has(entry.provider_type),
    );
    const isDecision = (entry: ProviderRegistryEntry) =>
      isDecisionConnection({ providerType: entry.provider_type });
    return [
      ...visible.filter((entry) => !isDecision(entry)),
      ...visible.filter(isDecision),
    ];
  }, [registry]);
  // The form's picker lists what the gallery lists, in the same groups.
  const pickerGroups = useMemo(
    () => buildConnectionGallery(menuRegistry),
    [menuRegistry],
  );
  const selectedProviderContract = registryByType.get(
    toExternalBackendProviderType(providerType),
  );
  const isCodexSubscription = selectedProviderContract?.auth_kind === "chatgpt_oauth";
  const isCopilotSubscription = selectedProviderContract?.auth_kind === "github_oauth";
  const usesOAuth = isCodexSubscription || isCopilotSubscription;
  const isClaudeAgent = providerType === CLAUDE_AGENT_PROVIDER_TYPE;
  const claudeAgentOff =
    registryByType.get(CLAUDE_AGENT_PROVIDER_TYPE)?.available_but_off === true;
  const claudeAgentNames = useClaudeAgentModelNames((state) => state.names);
  const modelIdsEditable =
    selectedProviderContract?.model_ids_editable !== false;
  const showApiKeyField = !usesOAuth && !isClaudeAgent;
  const isCuratedModelList = useMemo(() => {
    return registryByType.get(providerType)?.model_list_mode === "curated";
  }, [registryByType, providerType]);
  const isManualModelList =
    (isCustomProvider && !supportsRemoteModelCatalog(providerType)) ||
    (isCuratedModelList && modelIdsEditable);

  const modelsPanelKey = isCustomProvider
    ? providerType || "custom"
    : isCuratedModelList
      ? "curated"
      : "remote";
  const remoteAllowsManual = allowsManualModelIdsWithCatalog(providerType);
  const typedModelIds = useMemo(
    () => (remoteAllowsManual ? parseManualModelIds(manualModelIds) : []),
    [remoteAllowsManual, manualModelIds],
  );
  const checkedModelIds = useMemo(
    () => [...new Set([...selectedModelIds, ...typedModelIds])],
    [selectedModelIds, typedModelIds],
  );
  const formModelCount =
    isManualModelList || remoteAllowsManual
      ? new Set([...selectedModelIds, ...parseManualModelIds(manualModelIds)])
          .size
      : selectedModelIds.length;
  const modelStatusLabel =
    !isManualModelList &&
    !remoteAllowsManual &&
    availableModels.length === 0
      ? "No models loaded"
      : `${formModelCount} ${formModelCount === 1 ? "model" : "models"} selected`;
  const showModelsBody =
    isManualModelList ||
    remoteAllowsManual ||
    availableModels.length > 0;
  const missingModelCatalogBaseUrl =
    supportsRemoteModelCatalog(providerType) && baseUrlDraft.trim().length === 0;
  // A switched-off connection is still editable, so lookups cover both lists.
  const allProviders = useMemo(
    () => [...providers, ...disabledProviders],
    [providers, disabledProviders],
  );
  const storedIcon = useProviderIcon(editingProviderId);
  // undefined = unchanged, null = default; written on save.
  const [iconDraft, setIconDraft] = useState<string | null | undefined>(undefined);
  const shownIcon = iconDraft === undefined ? (storedIcon ?? null) : iconDraft;
  const storedShape = useProviderIconShape(editingProviderId);
  const [shapeDraft, setShapeDraft] = useState<ProviderIconShape | undefined>(undefined);
  const shownShape = shapeDraft ?? storedShape;
  const editingProvider = editingProviderId
    ? allProviders.find((provider) => provider.id === editingProviderId)
    : undefined;
  const editingProviderHasSavedKey = Boolean(editingProvider?.hasApiKey);
  const copilotModel = editingProvider?.models[0];
  const copilotNeedsSignIn = isCopilotSubscription && editingProvider?.authStatus !== "connected";
  const copilotChatEnabled = Boolean(copilotModel) && connectionsEnabled &&
    providers.some((provider) => provider.id === editingProviderId);
  const showShareToggle =
    isAccountOwner &&
    !usesOAuth &&
    (loginMode === "multi" || editingProvider?.shared === true);
  const selectedProviderLabel = isCustomProviderType(providerType)
    ? customProviderDisplayName(providerType)
    : selectedProviderContract?.display_name;
  // A saved connection reads as its name; only an unsaved draft is "New".
  const formTitle = editingProviderId
    ? editingProvider?.name || selectedProviderLabel || "Edit"
    : selectedProviderLabel
      ? `New ${selectedProviderLabel}`
      : "New";
  const missingModelCatalogApiKey =
    !usesOAuth &&
    !isCustomProvider &&
    !isCuratedModelList &&
    !hasPublicModelCatalog(providerType) &&
    apiKey.trim().length === 0 &&
    !(editingProviderHasSavedKey && !clearApiKeyRequested);
  const autoLoadCatalogKey =
    page === "form" && hasPublicModelCatalog(providerType)
      ? `${editingProviderId ?? "new"}:${providerType}`
      : null;
  const catalogAutoLoading =
    catalogAutoLoad !== null && catalogAutoLoad.key === autoLoadCatalogKey;
  const loadModelsDisabled =
    modelsLoading ||
    catalogAutoLoading ||
    mutatingProvider ||
    isManualModelList ||
    missingModelCatalogBaseUrl ||
    missingModelCatalogApiKey ||
    copilotNeedsSignIn;
  const loadModelsTitle =
    isManualModelList && isCustomProvider
      ? "This provider uses manual model IDs"
      : providerType === "openai_codex"
        ? "Load the models this ChatGPT plan can reach"
        : isCuratedModelList
          ? "Full catalog is not fetched for this provider"
        : missingModelCatalogBaseUrl
          ? "Enter a Base URL before loading models"
          : missingModelCatalogApiKey
            ? "Enter an API key before loading models"
            : copilotNeedsSignIn
              ? "Connect with GitHub before loading models"
              : undefined;
  const [showOlderModels, setShowOlderModels] = useState(false);
  const catalogVersion = useSyncExternalStore(subscribeModelCatalog, modelCatalogVersion);
  const filteredAvailableModels = useMemo(() => {
    const terms = compactSearchTerms(modelSearchQuery);
    if (terms.length > 0) {
      // A search reaches the folded older models too.
      return availableModels.filter((model) =>
        compactHaystackHasTerms(
          compactSearchHaystack(model, providerModelDisplayName(providerType, model)),
          terms,
        ),
      );
    }
    if (showOlderModels) return availableModels;
    const selected = new Set(checkedModelIds);
    return availableModels.filter(
      (model) => selected.has(model) || !isOlderModel(providerType, model),
    );
  }, [availableModels, modelSearchQuery, providerType, showOlderModels, checkedModelIds, catalogVersion]);
  const olderModelCount = useMemo(() => {
    const selected = new Set(checkedModelIds);
    return availableModels.filter(
      (model) => !selected.has(model) && isOlderModel(providerType, model),
    ).length;
  }, [availableModels, providerType, checkedModelIds, catalogVersion]);
  const keyOptional = isCustomProvider && !isCloudPresetProviderType(providerType);
  const apiKeyUrl =
    customProviderApiKeyUrl(providerType) ?? selectedProviderContract?.api_key_url ?? null;
  // Without a key field the rejection has nowhere to show but the Models strip.
  const keyRejected = formCheck?.state === "error" && formCheck.auth && showApiKeyField;
  const canTestDraft =
    !usesOAuth &&
    Boolean(providerType) &&
    (keyOptional ||
      apiKey.trim().length > 0 ||
      (editingProviderHasSavedKey && !clearApiKeyRequested));

  useEffect(() => {
    providersRef.current = providers;
  }, [providers]);

  useEffect(() => {
    if (!autoLoadCatalogKey) return;
    const autoLoad = { key: autoLoadCatalogKey };
    autoLoadedCatalogRef.current = autoLoad;
    void loadModels({ autoLoad });
    // Leaving the form or unmounting retires the request, so its response cannot write stale state.
    return () => {
      if (autoLoadedCatalogRef.current === autoLoad) autoLoadedCatalogRef.current = null;
    };
  }, [autoLoadCatalogKey]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const key = apiKey.trim();
    if (
      page !== "form" ||
      !showApiKeyField ||
      isManualModelList ||
      isCuratedModelList ||
      missingModelCatalogBaseUrl ||
      key.length < MIN_AUTO_CHECK_KEY_LENGTH ||
      key === checkedKeyRef.current
    ) {
      return;
    }
    // An endpoint edit can retire a check before the debounce timer fires.
    const request = formCheckRequestRef.current;
    const timer = window.setTimeout(() => {
      if (request !== formCheckRequestRef.current) return;
      void loadModels({ keepSelection: true });
    }, AUTO_CHECK_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [apiKey, page, providerType]); // eslint-disable-line react-hooks/exhaustive-deps

  // The list and the form share one scroller; each opens at its top, not where the other was left.
  const pageTopRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    pageTopRef.current?.scrollIntoView({ block: "start" });
  }, [page]);

  useEffect(() => {
    if (page !== "list") return;
    setNow(Date.now());
    return visibleInterval(() => setNow(Date.now()), 30_000);
  }, [page]);

  useEffect(() => {
    if (page !== "list" || !providersReady || !connectionsEnabled) return;
    const { checks: known } = useConnectionChecksStore.getState();
    for (const provider of providers) {
      const last = known[provider.id];
      if (last && Date.now() - last.checkedAt < CONNECTION_CHECK_TTL_MS) continue;
      void checkConnection(provider, { interactive: false });
    }
  }, [page, providersReady, connectionsEnabled, providers]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    let active = true;
    void refreshModelsDevCatalog()
      .then(async (refreshed) => {
        if (!refreshed) return;
        const registryRows = await listProviderRegistry();
        if (active) setRegistry(registryRows.filter((entry) => !entry.hidden));
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const entry = registryByType.get(providerType);
    // A refreshed registry replaces only a list still showing its suggestions.
    if (entry && availableModels === seededModelsRef.current) seedModels(entry);
  }, [registryByType]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!providerType || editingProviderId) return;
    if (seededProviderTypeRef.current === providerType) return;
    seededProviderTypeRef.current = providerType;
    setMaxOutputTokensDraft("");
    setFirstTokenModeDraft("settings");
    setFirstTokenMinutesDraft("");
    setLegacyAutoCompactTokens(null);
    setAutoCompactPercentDraft("");
    setAutoCompactByModelDraft({});
    setAutoCompactScope("");
    setCompactionModeDraft("summary");
    setExtraHeadersDraft("");
    setApiType("chat_completions");
    setReasoningConfig(null);
    setRequestUsage(false);
    setEditingBackendProviderType(null);
    const entry = registryByType.get(providerType);
    if (!entry) {
      if (isCustomProviderType(providerType)) {
        setCustomProviderName(customProviderDisplayName(providerType));
        setBaseUrlDraft(customProviderDefaultBaseUrl(providerType));
      }
      return;
    }
    seedModels(entry);
    setSelectedModelIds([]);
    setManualModelIds("");
    setModelSearchQuery("");
    setBaseUrlDraft("");
  }, [providerType, editingProviderId, registryByType]);

  const totalModels = useMemo(
    () =>
      providers.reduce((count, provider) => count + provider.models.length, 0),
    [providers],
  );

  useEffect(() => {
    let isMounted = true;
    const syncFromBackend = async ({
      showSpinner = true,
    }: { showSpinner?: boolean } = {}) => {
      if (showSpinner) {
        setRegistryLoading(true);
        setSyncingProviders(true);
      }
      let syncSucceeded = false;
      try {
        const [registryRows, syncedProviders] = await Promise.all([
          listProviderRegistry(),
          syncExternalProvidersFromBackend(providersRef.current),
        ]);
        if (!isMounted) return;
        syncSucceeded = true;
        const selectableRegistry = registryRows.filter((entry) => !entry.hidden);
        setRegistry(selectableRegistry);
        setProviderType((current) => {
          if (
            current &&
            (isCustomProviderType(current) ||
              registryRows.some((entry) => entry.provider_type === current))
          ) {
            return current;
          }
          return registryRows[0]?.provider_type ?? "";
        });
        // Trust the backend: an empty array means all were removed, possibly in another tab.
        onProvidersChange(syncedProviders);
        setProvidersReady(true);
      } catch (error) {
        if (showSpinner) {
          const message =
            error instanceof Error ? error.message : "Unknown error";
          toast.error(`Failed to load providers: ${message}`);
        }
        // Ready even on failure, or the deep link stays dead offline.
        if (isMounted) setProvidersReady(true);
      } finally {
        if (isMounted && showSpinner) {
          setRegistryLoading(false);
          setSyncingProviders(false);
        }
      }
      return syncSucceeded;
    };
    void syncFromBackend();
    const handleVisibilityChange = () => {
      if (typeof document === "undefined" || document.hidden) return;
      void syncFromBackend({ showSpinner: false });
    };
    if (typeof window !== "undefined") {
      window.addEventListener("focus", handleVisibilityChange);
      document.addEventListener("visibilitychange", handleVisibilityChange);
    }
    return () => {
      isMounted = false;
      if (typeof window !== "undefined") {
        window.removeEventListener("focus", handleVisibilityChange);
        document.removeEventListener("visibilitychange", handleVisibilityChange);
      }
    };
  }, [onProvidersChange]);

  function seedModels(entry: ProviderRegistryEntry) {
    seededModelsRef.current = [...entry.default_models];
    setAvailableModels(seededModelsRef.current);
  }

  function resetForm() {
    // Every form transition retires the in-flight Codex request; its shared spinner blocks the next form.
    codexCatalogRequestRef.current += 1;
    setModelsLoading(false);
    setEditingProviderId(null);
    setIconDraft(undefined);
    setShapeDraft(undefined);
    setApiKey("");

    setClearApiKeyRequested(false);
    setShowApiKey(false);
    setBaseUrlDraft("");
    setMaxOutputTokensDraft("");
    setFirstTokenModeDraft("settings");
    setFirstTokenMinutesDraft("");
    setLegacyAutoCompactTokens(null);
    setAutoCompactPercentDraft("");
    setAutoCompactByModelDraft({});
    setAutoCompactScope("");
    setCompactionModeDraft("summary");
    setExtraHeadersDraft("");
    setApiType("chat_completions");
    setReasoningConfig(null);
    setEditingBackendProviderType(null);
    setResponseNames(undefined);
    setAvailableModels([]);
    setSelectedModelIds([]);
    setManualModelIds("");
    setModelSearchQuery("");
    setShowOlderModels(false);
    setCustomProviderName(customProviderDisplayName(providerType));
    setIsReasoningModel(false);
    setAutoReloadModels(false);
    setNewModelCheckDraft("daily");
    setSharedDraft(false);
    setRequestUsage(false);
    setRemoteToolsOnly(false);
    modelFieldsAtOpenRef.current = null;
    formCheckRequestRef.current += 1;
    checkedKeyRef.current = "";
    setFormCheck(null);
    setTestingDraft(false);
    setAdvancedOpen(false);
  }

  function openAddProvider(presetType?: string) {
    resetForm();
    const type = presetType ?? providerType;
    if (presetType) {
      setProviderType(presetType);
      setCustomProviderName(customProviderDisplayName(presetType));
    }
    setBaseUrlDraft(customProviderDefaultBaseUrl(type));
    const entry = type ? registryByType.get(type) : null;
    if (entry) seedModels(entry);
    setPage("form");
  }

  async function startCopilotChat() {
    if (!editingProviderId || !copilotModel || !copilotChatEnabled) return;
    const newChat = crypto.randomUUID();
    useExternalProvidersStore.getState().setChatModelRequest({
      checkpoint: buildExternalModelId(editingProviderId, copilotModel),
      newChat,
    });
    applyTemporaryChatDefault();
    await navigate({ to: "/chat", search: { new: newChat } });
    if (onClose) onClose();
    else useSettingsDialogStore.getState().closeDialog();
  }

  function closeForm() {
    resetForm();
    setPage("list");
  }

  function uncheckModels(drop: ReadonlySet<string>) {
    const next = uncheckModelIds(
      selectedModelIds,
      remoteAllowsManual ? manualModelIds : "",
      drop,
    );
    setSelectedModelIds(next.selected);
    if (remoteAllowsManual) setManualModelIds(next.manualText);
  }

  function toggleModel(modelId: string) {
    if (checkedModelIds.includes(modelId)) {
      uncheckModels(new Set([modelId]));
    } else {
      setSelectedModelIds((prev) => [...prev, modelId]);
    }
  }

  function selectAllModels() {
    setSelectedModelIds((prev) => [
      ...new Set([...prev, ...filteredAvailableModels]),
    ]);
  }

  function clearModelSelection() {
    uncheckModels(new Set(filteredAvailableModels));
  }

  function parseBaseUrlForProvider(
    input: string,
    required: boolean,
    providerTypeForUrl: string,
  ): string | null {
    const trimmed = input.trim();
    if (!trimmed) {
      if (required) {
        throw new Error("Base URL is required for this provider.");
      }
      return null;
    }
    const baseUrl = normalizeProviderBaseUrl(trimmed, {
      appendOpenAiVersionPath: shouldAppendOpenAiVersionPath(providerTypeForUrl),
    });
    return apiType === "systemone"
      ? (baseUrl?.replace(/\/systemone$/, "") ?? null)
      : baseUrl;
  }

  function parseFirstTokenMinutes(): number | null {
    if (firstTokenModeDraft !== "custom") return firstTokenModeDraft === "unlimited" ? 0 : null;
    const trimmed = firstTokenMinutesDraft.trim();
    const value = Number(trimmed);
    if (!/^\d+$/.test(trimmed) || value < 1 || value > FIRST_TOKEN_TIMEOUT_MAX_MINUTES) {
      throw new Error(t("settings.chat.firstTokenRange"));
    }
    return value;
  }

  function parseMaxOutputTokens(input: string): number | null {
    const trimmed = input.trim();
    if (!trimmed) return null;
    if (!/^\d+$/.test(trimmed)) {
      throw new Error("Max Tokens limit must be an integer.");
    }
    const value = Number(trimmed);
    if (!Number.isSafeInteger(value)) {
      throw new Error("Max Tokens limit must be a safe integer.");
    }
    // getExternalMaxOutputTokens raises a sub-floor cap anyway, so say so instead of storing it
    const floor = Math.max(
      PROVIDER_MAX_OUTPUT_TOKENS_MIN,
      getExternalMinOutputTokens(providerType),
    );
    if (value < floor) {
      throw new Error(
        `Max Tokens limit must be at least ${floor.toLocaleString()}.`,
      );
    }
    return value;
  }

  async function loadModels({
    autoLoad,
    keepSelection = providerType === "splash",
  }: {
    autoLoad?: { key: string };
    /** Keep explicit selections when a refresh omits a model or its type changes. */
    keepSelection?: boolean;
  } = {}): Promise<{ listed: string[]; ticked: string[] } | null> {
    const silent = autoLoad !== undefined;
    if (!providerType) {
      toast.error("Choose a provider first.");
      return null;
    }
    if (isCustomProvider && !supportsRemoteModelCatalog(providerType)) {
      toast.info("This provider uses manual model IDs.");
      return null;
    }
    if (providerType === "openai_codex") {
      if (!editingProviderId) {
        toast.info("Connect this ChatGPT subscription to load the models it can reach.");
        return null;
      }
      const provider = providersRef.current.find(
        (candidate) => candidate.id === editingProviderId,
      );
      setModelsLoading(true);
      // Live checkboxes: a reload re-reads the catalog without reverting unsaved edits.
      const applied = await applyCodexSubscriptionModels(
        editingProviderId,
        selectedModelIds,
        provider?.authStatus,
        true,
      ).catch(() => true);
      // Only the request that still owns the form clears the shared flag.
      if (applied) setModelsLoading(false);
      return null;
    }
    if (copilotNeedsSignIn) {
      toast.info("Sign in with GitHub first.");
      return null;
    }
    if (isCuratedModelList) {
      toast.info(
        "This provider has a very large model catalog. Use the suggestions and add model IDs manually — full list is not fetched.",
      );
      return null;
    }
    if (
      !isCustomProvider &&
      !hasPublicModelCatalog(providerType) &&
      !apiKey.trim() &&
      !editingProviderHasSavedKey
    ) {
      toast.error("Add an API key first.");
      return null;
    }
    if (
      !usesOAuth &&
      editingProvider?.hasApiKey &&
      !apiKey.trim() &&
      baseUrlDraft.trim() !== editingProvider.baseUrl
    ) {
      // The saved key only goes to the saved server, so the backend would list that server's models.
      toast.info("Save the new Base URL first, then load its models.");
      return null;
    }
    const typedKey = apiKey.trim();
    const sendsKey =
      typedKey.length > 0 || (editingProviderHasSavedKey && !clearApiKeyRequested);
    // Leaving or switching the form bumps this, so a late answer cannot write into another connection's form.
    const request = silent ? 0 : ++formCheckRequestRef.current;
    const owned = () => silent || request === formCheckRequestRef.current;
    if (silent) setCatalogAutoLoad(autoLoad);
    else {
      checkedKeyRef.current = typedKey;
      setModelsLoading(true);
      setFormCheck({ state: "checking" });
    }
    try {
      // Auto-loads can run before the form drops the previous provider's key and Base URL.
      const baseUrl = silent
        ? editingProvider?.baseUrl || null
        : parseBaseUrlForProvider(
            baseUrlDraft,
            supportsRemoteModelCatalog(providerType),
            providerType,
          );
      const backendProviderType =
        toExternalBackendProviderType(providerType) ?? providerType;
      if (!silent && typedKey && KEY_CHECKED_SEPARATELY.has(backendProviderType)) {
        const keyTest = await testProviderConnection({
          providerType: backendProviderType,
          providerId: editingProviderId,
          apiKey: typedKey,
          baseUrl,
          extraHeaders: parseExtraHeadersDraft(extraHeadersDraft),
        });
        if (!owned()) return null;
        if (!keyTest.success) throw new Error(checkFailureDetail(keyTest.message));
      }
      const models = await listProviderModels({
        providerType: backendProviderType,
        providerId: editingProviderId,
        apiKey: silent ? "" : typedKey,
        baseUrl,
        apiType: providerType === LEGACY_CUSTOM_PROVIDER_TYPE ? apiType : undefined,
        extraHeaders: parseExtraHeadersDraft(extraHeadersDraft),
      });
      if (silent && autoLoadedCatalogRef.current !== autoLoad) return null;
      if (!owned()) return null;
      // The picker keeps only ids, so per-model capabilities are learned here or lost.
      learnCatalogModelCapabilities(providerType, models, baseUrl);
      learnModelDisplayNames(providerType, models);
      if (editingProviderId) learnServedWindows({ id: editingProviderId, baseUrl }, models);
      const names = providerType === "splash" ? splashResponseNames(models) : undefined;
      setResponseNames(names);
      const registryDefaults = supportsRemoteModelCatalog(providerType)
        ? []
        : liveModelSeeds(
            registryByType.get(providerType)?.default_models ?? [],
            models.map((model) => model.id.trim()),
          );
      const modelIds = pruneProviderModelIds(providerType, [
        ...new Set(
          [
            ...registryDefaults,
            ...models.map((model) => model.id.trim()),
          ].filter((id) => id.length > 0),
        ),
      ]);
      let ticked: string[] = [];
      // OpenRouter routing variants (:nitro, :floor) are valid ids that /models never lists.
      if (silent || hasPublicModelCatalog(providerType)) {
        setAvailableModels(withSavedModelIds(modelIds, selectedModelIds));
      } else {
        setAvailableModels(
          keepSelection ? withSavedModelIds(modelIds, selectedModelIds) : modelIds,
        );
        const kept = keepSelection
          ? selectedModelIds
          : selectedModelIds.filter((id) => modelIds.includes(id));
        // A new connection starts with the provider's newest models ticked. Gateways list too many to guess.
        if (
          !editingProviderId &&
          kept.length === 0 &&
          (autoTicksNewlyListedModels({ providerType }) ||
            supportsRemoteModelCatalog(providerType))
        ) {
          const candidates = names ? modelIds.filter((id) => !names.has(id)) : modelIds;
          ticked = suggestedModelIds(registryDefaults, candidates);
        }
        const suggested = ticked;
        setSelectedModelIds((prev) => {
          const stillListed = keepSelection ? prev : prev.filter((id) => modelIds.includes(id));
          return stillListed.length === 0 && suggested.length > 0 ? suggested : stillListed;
        });
      }
      if (!silent && modelIds.length === 0) {
        const hint =
          providerType === LEGACY_CUSTOM_PROVIDER_TYPE && apiType === "systemone"
            ? SYSTEM_ONE_EMPTY_CATALOG_HINT
            : emptyCatalogHint(providerType);
        setFormCheck(null);
        toast.info(hint.title, { description: hint.description });
      } else if (!silent) {
        const count = `${modelIds.length} ${modelIds.length === 1 ? "model" : "models"} available`;
        setFormCheck({
          state: "ok",
          message: [
            sendsKey && !usesOAuth ? "Key accepted" : "Connected",
            count,
            ticked.length > 0 ? `${ticked.length} suggested ticked` : "",
          ]
            .filter(Boolean)
            .join(" · "),
        });
      }
      if (editingProviderId) {
        const record = providersRef.current.find(
          (provider) => provider.id === editingProviderId,
        );
        // Only the saved key and endpoint list the saved connection.
        const listedSavedConnection =
          silent || (!apiKey.trim() && baseUrlDraft.trim() === (record?.baseUrl ?? ""));
        const fresh =
          record &&
          listedSavedConnection &&
          autoTicksNewlyListedModels(record) &&
          newModelCheckOf(record) !== "off"
            ? withNewlyListedModels(record.models, record.availableModels ?? [], modelIds, {
                maxAdded: autoTickLimit(record.id, MAX_AUTO_TICKED_MODELS),
              })
            : null;
        if (fresh && fresh.added.length > 0) {
          const { added } = fresh;
          setSelectedModelIds((prev) => [...new Set([...prev, ...added])]);
        }
        const persisted =
          fresh !== null &&
          (await updateProviderConfig(editingProviderId, {
            models: fresh.models,
            availableModels: fresh.availableModels,
          }).then(
            () => true,
            () => false,
          ));
        const next = providersRef.current.map((provider) =>
          provider.id !== editingProviderId
            ? provider
            : persisted && fresh
              ? { ...provider, models: fresh.models, availableModels: fresh.availableModels }
              : { ...provider, availableModels: modelIds },
        );
        providersRef.current = next;
        onProvidersChange(next);
      }
      if (!silent) setModelSearchQuery("");
      return { listed: modelIds, ticked };
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown error";
      if (!silent && owned()) {
        setFormCheck({ state: "error", message, auth: KEY_REJECTED_PATTERN.test(message) });
      }
      return null;
    } finally {
      if (silent) setCatalogAutoLoad((current) => (current === autoLoad ? null : current));
      else if (owned()) setModelsLoading(false);
    }
  }

  async function testDraftConnection() {
    if (!providerType || testingDraft) return;
    if (
      editingProvider?.hasApiKey &&
      !apiKey.trim() &&
      baseUrlDraft.trim() !== editingProvider.baseUrl
    ) {
      // The saved key only goes to the saved server, so the check would answer for that one.
      toast.info("Save the new Base URL first, then test it.");
      return;
    }
    const request = ++formCheckRequestRef.current;
    setTestingDraft(true);
    setFormCheck({ state: "checking" });
    try {
      const result = await testProviderConnection({
        providerType: toExternalBackendProviderType(providerType) ?? providerType,
        providerId: editingProviderId,
        apiKey: apiKey.trim(),
        baseUrl: parseBaseUrlForProvider(baseUrlDraft, isCustomProvider, providerType),
        apiType: providerType === LEGACY_CUSTOM_PROVIDER_TYPE ? apiType : undefined,
        extraHeaders: parseExtraHeadersDraft(extraHeadersDraft),
        modelId:
          providerType === LEGACY_CUSTOM_PROVIDER_TYPE ||
          decisionsOnly ||
          connectionCheckNeedsModel(
            providerType,
            parseBaseUrlForProvider(baseUrlDraft, isCustomProvider, providerType),
          )
            ? probeModelId(selectedModelIds, manualModelIds, availableModels)
            : null,
      });
      if (request !== formCheckRequestRef.current) return;
      setFormCheck(
        result.success
          ? { state: "ok", message: result.message }
          : {
              state: "error",
              message: checkFailureDetail(result.message),
              auth: result.error_kind === "auth",
            },
      );
    } catch (error) {
      if (request !== formCheckRequestRef.current) return;
      const message = error instanceof Error ? error.message : "Unknown error";
      setFormCheck({ state: "error", message, auth: KEY_REJECTED_PATTERN.test(message) });
    } finally {
      setTestingDraft(false);
    }
  }

  async function ensureCodexProvider(): Promise<string> {
    if (editingProviderId) return editingProviderId;
    const backendProviderType = toExternalBackendProviderType(providerType);
    const entry = registryByType.get(backendProviderType);
    if (entry?.auth_kind !== "chatgpt_oauth") {
      throw new Error("This provider does not support subscription authorization.");
    }

    setMutatingProvider(true);
    try {
      const created = await createProviderConfig({
        providerType: backendProviderType,
        displayName: entry.display_name,
        baseUrl: null,
      });
      const provider: ExternalProviderConfig = {
        id: created.id,
        providerType: created.provider_type,
        name: created.display_name,
        baseUrl: created.base_url ?? "",
        ...connectionApiFields(created.api_type),
        models: [],
        availableModels: [],
        hasApiKey: created.has_api_key,
        authKind: created.auth_kind,
        authStatus: created.auth_status,
        createdAt: Number.isFinite(Date.parse(created.created_at))
          ? Date.parse(created.created_at)
          : Date.now(),
        updatedAt: Number.isFinite(Date.parse(created.updated_at))
          ? Date.parse(created.updated_at)
          : Date.now(),
      };
      const nextProviders = [
        ...providersRef.current.filter((current) => current.id !== created.id),
        provider,
      ];
      providersRef.current = nextProviders;
      onProvidersChange(nextProviders);
      void refreshProviderModelCatalogs([provider]);
      setEditingProviderId(created.id);
      return created.id;
    } finally {
      setMutatingProvider(false);
    }
  }


  async function addProvider() {
    if (!providerType) {
      toast.error("Choose a provider first.");
      return;
    }
    const backendProviderType = toExternalBackendProviderType(providerType);
    const selectedRegistryEntry = registryByType.get(backendProviderType);
    const displayName = isCustomProvider
      ? customProviderName.trim() || customProviderDisplayName(providerType)
      : (selectedRegistryEntry?.display_name ?? providerType);
    if (
      !keyOptional &&
      selectedRegistryEntry?.auth_kind !== "chatgpt_oauth" &&
      selectedRegistryEntry?.auth_kind !== "github_oauth" &&
      !isClaudeAgent &&
      !apiKey.trim()
    ) {
      toast.error("API key is required.");
      return;
    }
    const curated = selectedRegistryEntry?.model_list_mode === "curated";
    const manualOnly =
      (isCustomProvider && !supportsRemoteModelCatalog(providerType)) ||
      (curated && selectedRegistryEntry?.model_ids_editable !== false);
    const remoteAllowsManual = allowsManualModelIdsWithCatalog(providerType);
    const manualIds = parseManualModelIds(manualModelIds);
    const allowManual = manualOnly || remoteAllowsManual;
    const modelsToSave = pruneProviderModelIds(
      providerType,
      allowManual
      ? [
          ...new Set([
            ...selectedModelIds,
            ...manualIds,
          ]),
        ]
      : [...selectedModelIds],
    );
    const manualModelsToSave = remoteAllowsManual
      ? manualIds.filter((id) => modelsToSave.includes(id))
      : [];
    if (manualOnly) {
      if (modelsToSave.length === 0) {
        toast.error("Add at least one model ID.");
        return;
      }
    } else if (modelsToSave.length === 0) {
      // Nothing chosen yet: list what the key or server offers and tick the suggestions, so one more click adds it.
      const canList =
        !isCuratedModelList &&
        (!supportsRemoteModelCatalog(providerType) || baseUrlDraft.trim().length > 0);
      const loaded = canList ? await loadModels() : null;
      if (loaded && loaded.ticked.length > 0) {
        toast.info("Review the ticked models, then add the provider.");
      } else if (loaded || !canList) {
        toast.error(remoteAllowsManual ? "Add at least one model ID." : "Select at least one model.");
      }
      return;
    }
    setMutatingProvider(true);
    try {
      const baseUrl = parseBaseUrlForProvider(
        baseUrlDraft,
        isCustomProvider,
        providerType,
      );
      const maxOutputTokens = supportsMaxOutputTokens
        ? parseMaxOutputTokens(maxOutputTokensDraft)
        : undefined;
      const firstTokenTimeoutMinutes = supportsFirstTokenWait
        ? (parseFirstTokenMinutes() ?? undefined)
        : undefined;
      const autoCompactPercent = supportsAutoCompactTokens
        ? parseAutoCompactPercent(autoCompactPercentDraft)
        : null;
      const autoCompactPercentByModel = supportsAutoCompactTokens
        ? parseAutoCompactPercentByModel(autoCompactByModelDraft, modelsToSave)
        : {};
      const extraHeaders = parseExtraHeadersDraft(extraHeadersDraft);
      const created = await createProviderConfig({
        providerType: backendProviderType,
        displayName,
        baseUrl,
        apiType: providerType === LEGACY_CUSTOM_PROVIDER_TYPE ? apiType : undefined,
        models: modelsToSave,
        manualModels: manualModelsToSave,
        availableModels: manualOnly
          ? []
          : pruneProviderModelIds(providerType, availableModels),
        maxOutputTokens,
        firstTokenTimeoutMinutes,
        autoCompactPercent: autoCompactPercent ?? undefined,
        ...(Object.keys(autoCompactPercentByModel).length > 0
          ? { autoCompactPercentByModel }
          : {}),
        ...(supportsAutoCompactTokens && compactionModeDraft !== "summary"
          ? { compactionMode: compactionModeDraft }
          : {}),
        reasoningConfig: isCustomReasoningConnection
          ? (showCustomReasoning ? reasoningConfig : null)
          : undefined,
        extraHeaders,
        ...(showShareToggle && sharedDraft ? { shared: true } : {}),
        ...(showCustomReasoning && requestUsage ? { requestUsage: true } : {}),
        ...(isRemoteUnsloth && remoteToolsOnly ? { remoteToolsOnly: true } : {}),
        apiKey: apiKey.trim(),

      });
      const createdAt = Number.isFinite(Date.parse(created.created_at))
        ? Date.parse(created.created_at)
        : Date.now();
      const updatedAt = Number.isFinite(Date.parse(created.updated_at))
        ? Date.parse(created.updated_at)
        : Date.now();
      const uiProviderType = isCustomProvider
        ? providerType
        : created.provider_type;
      const provider: ExternalProviderConfig = {
        id: created.id,
        providerType: uiProviderType,
        backendProviderType: created.provider_type,
        name: created.display_name,
        baseUrl: created.base_url ?? "",
        ...connectionApiFields(created.api_type),
        models: modelsToSave,
        manualModels: manualModelsToSave,
        availableModels: manualOnly
          ? []
          : pruneProviderModelIds(providerType, availableModels),
        maxOutputTokens: created.max_output_tokens ?? undefined,
        firstTokenTimeoutMinutes: created.first_token_timeout_minutes ?? undefined,
        autoCompactTokens: created.auto_compact_tokens ?? undefined,
        autoCompactPercent: normalizeAutoCompactPercent(created.auto_compact_percent),
        autoCompactPercentByModel: normalizeAutoCompactPercentByModel(
          created.auto_compact_percent_by_model,
        ),
        compactionMode: normalizeCompactionMode(created.compaction_mode),
        extraHeaders: created.extra_headers ?? extraHeaders,
        reasoningConfig: created.provider_type === "custom"
          ? normalizeCustomReasoningConfig(created.reasoning_config)
          : undefined,
        requestUsage: created.provider_type === "custom"
          ? created.request_usage === true
          : undefined,
        remoteToolsOnly: created.remote_tools_only === true,

        hasApiKey: created.has_api_key,
        shared: created.shared === true,

        authKind: created.auth_kind,
        authStatus: created.auth_status,
        autoReloadModels:
          uiProviderType === "llama_cpp" ? autoReloadModels : undefined,
        newModelCheck: newModelCheckDraft,
        isReasoningModel: supportsProviderReasoningToggle(uiProviderType)
          ? isReasoningModel
          : undefined,
        createdAt,
        updatedAt,
      };
      onProvidersChange([
        ...useExternalProvidersStore.getState().providers.filter((p) => p.id !== created.id),
        provider,
      ]);
      void refreshProviderModelCatalogs([provider]);
      if (iconDraft) useProviderIconsStore.getState().setIcon(created.id, iconDraft);
      if (shapeDraft) useProviderIconsStore.getState().setShape(created.id, shapeDraft);
      resetForm();
        setPage("list");
      toast.success(
        "Provider added.",
        isDecisionConnection(provider)
          ? {
              action: {
                label: "Use it for the Decision API",
                onClick: () =>
                  useSettingsDialogStore.getState().openDialog("api-keys", {
                    scrollTarget: "api-keys-decision-api",
                  }),
              },
            }
          : undefined,
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown error";
      toast.error(`Failed to add provider: ${message}`);
    } finally {
      setMutatingProvider(false);
    }
  }

  async function saveProviderEdits() {
    if (!editingProviderId) return;
    const existing = allProviders.find(
      (provider) => provider.id === editingProviderId,
    );
    if (!existing) {
      toast.error("Provider not found.");
      return;
    }
    const isEditingCustomProvider =
      isCustomProviderType(existing.providerType);
    const credentialEdit = resolveProviderCredentialEdit(
      Boolean(
        existing.hasApiKey ||
          (!existing.hasApiKey && getExternalProviderApiKey(existing.id).trim()),
      ),
      apiKey,
      clearApiKeyRequested,
    );
    const editingContract = registryByType.get(
      toExternalBackendProviderType(existing.providerType),
    );
    const isEditingOAuthProvider = existing.authKind === "chatgpt_oauth" || existing.authKind === "github_oauth";
    if (
      (!isEditingCustomProvider || isCloudPresetProviderType(existing.providerType)) &&
      !isEditingOAuthProvider &&
      credentialEdit.action === "missing"
    ) {
      toast.error("API key is required.");
      return;
    }
    const entry = registryByType.get(existing.providerType);
    const curated = entry?.model_list_mode === "curated";
    const manualOnly =
      (isEditingCustomProvider &&
        !supportsRemoteModelCatalog(existing.providerType)) ||
      (curated && editingContract?.model_ids_editable !== false);
    const remoteAllowsManual = allowsManualModelIdsWithCatalog(
      existing.providerType,
    );
    const manualIds = parseManualModelIds(manualModelIds);
    const allowManual = manualOnly || remoteAllowsManual;
    const modelsToSave = pruneProviderModelIds(
      existing.providerType,
      allowManual
      ? [
          ...new Set([
            ...selectedModelIds,
            ...manualIds,
          ]),
        ]
      : [...selectedModelIds],
    );
    if (manualOnly) {
      if (modelsToSave.length === 0) {
        toast.error("Add at least one model ID.");
        return;
      }
    } else if (remoteAllowsManual) {
      if (modelsToSave.length === 0) {
        toast.error("Add at least one model ID.");
        return;
      }
    } else {
      if (availableModels.length === 0) {
        toast.error(
          "Load available models first, then choose which to enable.",
        );
        return;
      }
      if (selectedModelIds.length === 0) {
        toast.error("Select at least one model.");
        return;
      }
    }
    // Untouched model fields are left out of the save, so an auto reload landing before or during it stands.
    const keepSavedModels =
      existing.providerType === "llama_cpp" &&
      modelFieldsAtOpenRef.current ===
        JSON.stringify([selectedModelIds, manualIds, availableModels]);
    const availableModelsToSave = manualOnly
      ? []
      : pruneProviderModelIds(existing.providerType, availableModels);
    const manualModelsToSave = remoteAllowsManual
      ? manualIds.filter((id) => modelsToSave.includes(id))
      : [];
    setMutatingProvider(true);
    providerSavesInFlight.add(editingProviderId);
    try {
      const baseUrl = parseBaseUrlForProvider(
        baseUrlDraft,
        isEditingCustomProvider,
        existing.providerType,
      );
      const maxOutputTokens = supportsMaxOutputTokens
        ? parseMaxOutputTokens(maxOutputTokensDraft)
        : undefined;
      // null clears the column back to the Settings limit.
      const firstTokenTimeoutMinutes = supportsFirstTokenWait
        ? parseFirstTokenMinutes()
        : undefined;
      const autoCompactPercent = supportsAutoCompactTokens
        ? parseAutoCompactPercent(autoCompactPercentDraft)
        : undefined;
      const autoCompactPercentByModel = supportsAutoCompactTokens
        ? parseAutoCompactPercentByModel(
            autoCompactByModelDraft,
            keepSavedModels ? existing.models : modelsToSave,
          )
        : undefined;
      const extraHeaders = parseExtraHeadersDraft(extraHeadersDraft);
      const updated = await updateProviderConfig(editingProviderId, {
        displayName: isEditingCustomProvider
          ? customProviderName.trim() ||
            customProviderDisplayName(existing.providerType)
          : existing.name,
        baseUrl,
        apiType: providerType === LEGACY_CUSTOM_PROVIDER_TYPE ? apiType : undefined,
        models: keepSavedModels ? undefined : modelsToSave,
        availableModels: keepSavedModels ? undefined : availableModelsToSave,
        manualModels: keepSavedModels ? undefined : manualModelsToSave,
        maxOutputTokens,
        firstTokenTimeoutMinutes,
        autoCompactPercent,
        autoCompactPercentByModel,
        ...(autoCompactPercent != null ? { autoCompactTokens: null } : {}),
        // null clears the column back to the default summary.
        compactionMode: supportsAutoCompactTokens
          ? (compactionModeDraft === "summary" ? null : compactionModeDraft)
          : undefined,
        reasoningConfig: isCustomReasoningConnection
          ? (showCustomReasoning ? reasoningConfig : null)
          : undefined,
        extraHeaders,
        ...(showShareToggle && sharedDraft !== (existing.shared === true)
          ? { shared: sharedDraft }
          : {}),
        ...(showCustomReasoning && requestUsage !== (existing.requestUsage === true)
          ? { requestUsage }
          : {}),
        ...(isRemoteUnsloth && remoteToolsOnly !== (existing.remoteToolsOnly === true)
          ? { remoteToolsOnly }
          : {}),
        ...(credentialEdit.action === "replace"
          ? { apiKey: credentialEdit.apiKey }
          : credentialEdit.action === "clear"
            ? { clearApiKey: true }
            : {}),
      });

      if (
        credentialEdit.action === "replace" ||
        credentialEdit.action === "clear"
      ) {
        removeExternalProviderApiKey(editingProviderId);
      }
      const updatedAt = Number.isFinite(Date.parse(updated.updated_at))
        ? Date.parse(updated.updated_at)
        : Date.now();
      const editedProvider: ExternalProviderConfig = {
        ...existing,
        backendProviderType: updated.provider_type,
        name: updated.display_name,
        baseUrl: updated.base_url ?? "",
        ...connectionApiFields(updated.api_type),
        models: keepSavedModels
          ? (updated.models?.length ? updated.models : existing.models)
          : modelsToSave,
        availableModels: keepSavedModels
          ? (updated.available_models?.length ? updated.available_models : existing.availableModels)
          : availableModelsToSave,
        manualModels: updated.manual_models ?? manualModelsToSave,
        maxOutputTokens: updated.max_output_tokens ?? undefined,
        firstTokenTimeoutMinutes: updated.first_token_timeout_minutes ?? undefined,
        autoCompactTokens: updated.auto_compact_tokens ?? undefined,
        autoCompactPercent: normalizeAutoCompactPercent(updated.auto_compact_percent),
        autoCompactPercentByModel: normalizeAutoCompactPercentByModel(
          updated.auto_compact_percent_by_model,
        ),
        compactionMode: normalizeCompactionMode(updated.compaction_mode),
        extraHeaders: updated.extra_headers ?? extraHeaders,
        reasoningConfig: updated.provider_type === "custom"
          ? normalizeCustomReasoningConfig(updated.reasoning_config)
          : undefined,
        requestUsage: updated.provider_type === "custom"
          ? updated.request_usage === true
          : undefined,
        remoteToolsOnly: updated.remote_tools_only === true,

        hasApiKey: updated.has_api_key,
        shared: updated.shared === true,
        autoReloadModels:
          existing.providerType === "llama_cpp" ? autoReloadModels : undefined,
        newModelCheck: newModelCheckDraft,
        isReasoningModel: supportsProviderReasoningToggle(
          existing.providerType,
        )
          ? isReasoningModel
          : undefined,
        updatedAt,
      };
      // Live store, not the render snapshot: auto reload may have written during the await.
      const store = useExternalProvidersStore.getState();
      const withEdit = (rows: ExternalProviderConfig[]) =>
        rows.map((provider) => (provider.id === editingProviderId ? editedProvider : provider));
      if (store.disabledProviders.some((provider) => provider.id === editingProviderId)) {
        setDisabledProviders(withEdit(store.disabledProviders));
      } else {
        onProvidersChange(withEdit(store.providers));
      }
      void refreshProviderModelCatalogs([editedProvider]);
      // The key or endpoint may have changed, so the old answer no longer stands.
      useConnectionChecksStore.getState().clearCheck(editingProviderId);
      if (iconDraft !== undefined) {
        useProviderIconsStore.getState().setIcon(editingProviderId, iconDraft);
      }
      if (shapeDraft) useProviderIconsStore.getState().setShape(editingProviderId, shapeDraft);
      toast.success("Provider updated.");
      resetForm();
        setPage("list");
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown error";
      toast.error(`Failed to update provider: ${message}`);
    } finally {
      providerSavesInFlight.delete(editingProviderId);
      setMutatingProvider(false);
    }
  }

  async function applyCodexSubscriptionModels(
    providerId: string,
    savedModels: string[],
    authStatus: ProviderAuthStatus | undefined,
    refresh = false,
  ): Promise<boolean> {
    const request = ++codexCatalogRequestRef.current;
    let listed: CodexSubscriptionModels | null = null;
    if (authStatus === "connected") {
      try {
        listed = await fetchCodexSubscriptionModels(providerId, { refresh });
      } catch {
        // The form must still open when upstream is unreachable.
      }
    }
    if (request !== codexCatalogRequestRef.current) {
      // The form moved to another connection; applying would save these models onto it.
      return false;
    }
    const capabilities = codexCapabilitiesWithPlanModels(
      registryByType.get("openai_codex"),
      listed,
      getProviderModelCapabilities("openai_codex"),
    );
    if (capabilities) setProviderModelCapabilities("openai_codex", capabilities);
    if (listed?.source === "subscription") {
      learnModelDisplayNames("openai_codex", listed.known ?? listed.models);
    }
    if (listed?.source === "reauthorization_required") {
      void syncExternalProvidersFromBackend(providersRef.current)
        .then((synced) => {
          providersRef.current = synced;
          onProvidersChange(synced);
        })
        .catch(() => undefined);
    }
    const picker = resolveCodexPickerModels(savedModels, listed);
    if (refresh && listed?.source !== "subscription") {
      setAvailableModels((previous) => [...new Set([...picker.catalog, ...previous])]);
      setManualModelIds("");
      return true;
    }
    setAvailableModels(picker.catalog);
    const record = providersRef.current.find((provider) => provider.id === providerId);
    const fresh =
      record && newModelCheckOf(record) !== "off"
      ? withNewlyOfferedCodexModels(
          record.models,
          record.availableModels ?? [],
          listed,
          autoTickLimit(record.id),
        )
      : null;
    const added = fresh?.added ?? [];
    if (refresh) {
      const offered = new Set(picker.catalog);
      setSelectedModelIds((previous) => [
        ...new Set([...previous.filter((id) => offered.has(id)), ...added]),
      ]);
    } else {
      setSelectedModelIds([...new Set([...picker.selected, ...added])]);
    }
    setManualModelIds("");
    if (fresh) {
      const { models, availableModels } = fresh;
      await updateProviderConfig(providerId, { models, availableModels });
      const saved = providersRef.current.map((provider) =>
        provider.id === providerId ? { ...provider, models, availableModels } : provider,
      );
      providersRef.current = saved;
      onProvidersChange(saved);
    } else if (!refresh && savedModels.length === 0 && picker.selected.length > 0) {
      const models = pruneProviderModelIds("openai_codex", picker.selected);
      const availableModels = pruneProviderModelIds("openai_codex", picker.catalog);
      await updateProviderConfig(providerId, { models, availableModels });
      const saved = providersRef.current.map((provider) =>
        provider.id === providerId ? { ...provider, models, availableModels } : provider,
      );
      providersRef.current = saved;
      onProvidersChange(saved);
    }
    return true;
  }

  async function editProvider(provider: ExternalProviderConfig) {
    if (provider.sharedByOwner) {
      toast.info("This provider is shared by the owner. Only they can change it.");
      return;
    }
    // Switching connections retires an in-flight catalog request, including on the branches
    // below that never reach applyCodexSubscriptionModels.
    codexCatalogRequestRef.current += 1;
    setModelsLoading(false);
    setEditingProviderId(provider.id);
    setIconDraft(undefined);
    setShapeDraft(undefined);
    setPage("form");
    setProviderType(provider.providerType);
    setCustomProviderName(
      provider.name || customProviderDisplayName(provider.providerType),
    );
    const legacyKey = provider.hasApiKey ? "" : getExternalProviderApiKey(provider.id);
    setApiKey(legacyKey);

    setClearApiKeyRequested(false);
    setShowApiKey(false);
    setBaseUrlDraft(provider.baseUrl);
    setResponseNames(undefined);
    setAutoReloadModels(provider.autoReloadModels === true);
    setNewModelCheckDraft(newModelCheckOf(provider));
    setSharedDraft(provider.shared === true);
    setRequestUsage(provider.requestUsage === true);
    setRemoteToolsOnly(provider.remoteToolsOnly === true);
    modelFieldsAtOpenRef.current = null;
    formCheckRequestRef.current += 1;
    // A browser-held key prefilled into the field was not typed, so opening the form does not check it.
    checkedKeyRef.current = legacyKey.trim();
    setFormCheck(null);
    // Folded settings that are in use must not hide behind the fold.
    setAdvancedOpen(
      provider.maxOutputTokens != null ||
        provider.firstTokenTimeoutMinutes != null ||
        Object.keys(provider.extraHeaders ?? {}).length > 0 ||
        provider.reasoningConfig?.enabled === true ||
        provider.isReasoningModel === true ||
        provider.requestUsage === true ||
        provider.remoteToolsOnly === true ||
        provider.autoReloadModels === true ||
        newModelCheckOf(provider) !== "daily",
    );
    setApiType(
      provider.decisionsOnly ? "systemone" : (provider.apiType ?? "chat_completions"),
    );
    setReasoningConfig(
      provider.providerType === LEGACY_CUSTOM_PROVIDER_TYPE &&
      provider.backendProviderType === "custom" &&
      !provider.decisionsOnly &&
      (provider.apiType ?? "chat_completions") === "chat_completions"
        ? (normalizeCustomReasoningConfig(provider.reasoningConfig) ?? null)
        : null,
    );
    // Seeded at the floor: parseMaxOutputTokens throws below it, so a row stored under one would
    // fail every unrelated edit. The resolver already reads it as the floor.
    setMaxOutputTokensDraft(
      provider.maxOutputTokens == null
        ? ""
        : Math.max(
            provider.maxOutputTokens,
            getExternalMinOutputTokens(provider.providerType),
          ).toString(),
    );
    setLegacyAutoCompactTokens(provider.autoCompactTokens ?? null);
    const firstTokenMinutes = provider.firstTokenTimeoutMinutes;
    setFirstTokenModeDraft(
      firstTokenMinutes == null ? "settings" : firstTokenMinutes === 0 ? "unlimited" : "custom",
    );
    setFirstTokenMinutesDraft(firstTokenMinutes ? String(firstTokenMinutes) : "");
    setAutoCompactPercentDraft(
      provider.autoCompactPercent == null
        ? ""
        : formatAutoCompactPercent(provider.autoCompactPercent),
    );
    setAutoCompactByModelDraft(
      Object.fromEntries(
        Object.entries(provider.autoCompactPercentByModel ?? {}).map(
          ([model, percent]) => [model, formatAutoCompactPercent(percent)],
        ),
      ),
    );
    setAutoCompactScope("");
    setCompactionModeDraft(provider.compactionMode ?? "summary");
    setExtraHeadersDraft(extraHeadersToDraft(provider.extraHeaders));
    setEditingBackendProviderType(provider.backendProviderType ?? null);
    setModelSearchQuery("");
    setShowOlderModels(false);
    setIsReasoningModel(
      supportsProviderReasoningToggle(provider.providerType)
        ? provider.isReasoningModel === true
        : false,
    );
    if (
      isCustomProviderType(provider.providerType) &&
      !supportsRemoteModelCatalog(provider.providerType)
    ) {
      setAvailableModels([]);
      setSelectedModelIds([]);
      setManualModelIds(provider.models.join("\n"));
      return;
    }
    if (
      supportsRemoteModelCatalog(provider.providerType) ||
      isDecisionConnection({ providerType: provider.providerType })
    ) {
      const cachedCatalog = provider.availableModels ?? [];
      const catalogModels = pruneProviderModelIds(provider.providerType, [
        ...new Set(
          cachedCatalog
            .map((model) => model.trim())
            .filter((model) => model.length > 0),
        ),
      ]);
      setAvailableModels(catalogModels);
      const { selected, manual } = splitSavedModelIds(
        provider.models,
        catalogModels,
        provider.manualModels ?? [],
      );
      setSelectedModelIds(selected);
      setManualModelIds(manual.join("\n"));
      modelFieldsAtOpenRef.current = JSON.stringify([selected, manual, catalogModels]);
      return;
    }
    if (provider.authKind === "chatgpt_oauth") {
      setModelsLoading(true);
      const applied = await applyCodexSubscriptionModels(
        provider.id,
        provider.models,
        provider.authStatus,
      ).catch(() => true);
      if (applied) setModelsLoading(false);
      return;
    }
    const entry = registryByType.get(provider.providerType);
    if (entry?.model_list_mode === "curated") {
      const defaults = new Set(entry.default_models);
      const inDefaults = provider.models.filter((m) => defaults.has(m));
      const custom = provider.models.filter((m) => !defaults.has(m));
      setAvailableModels([...entry.default_models]);
      setSelectedModelIds(inDefaults);
      setManualModelIds(custom.join("\n"));
    } else {
      const cachedCatalog = provider.availableModels ?? [];
      const shortlist = liveModelSeeds(
        entry?.default_models ?? [],
        cachedCatalog,
      );
      const mergedModels = pruneProviderModelIds(provider.providerType, [
        ...new Set(
          [...shortlist, ...cachedCatalog, ...provider.models]
            .map((model) => model.trim())
            .filter((model) => model.length > 0),
        ),
      ]);
      setAvailableModels(mergedModels);
      setSelectedModelIds(
        provider.models.filter((model) => mergedModels.includes(model)),
      );
      setManualModelIds("");
    }
  }

  // Wait for backend data before opening a connection's form.
  const openedProviderRef = useRef<string | null>(null);
  useEffect(() => {
    if (!openProviderId) {
      openedProviderRef.current = null;
      return;
    }
    if (!providersReady) return;
    if (openedProviderRef.current === openProviderId) return;
    const newType = newConnectionRequestType(openProviderId);
    if (newType !== null) {
      if (newType && registry.length === 0) return;
      openedProviderRef.current = openProviderId;
      // No provider named: the list page is where the gallery of them is.
      if (registryByType.has(newType) || isCustomProviderType(newType)) openAddProvider(newType);
      else closeForm();
      onOpenProviderConsumed?.();
      return;
    }
    const provider = allProviders.find(
      (candidate) => candidate.id === openProviderId,
    );
    if (!provider) return;
    openedProviderRef.current = openProviderId;
    void editProvider(provider);
    onOpenProviderConsumed?.();
    // editProvider is redeclared each render; the latch above is what fires this once per id.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [openProviderId, providers, providersReady, onOpenProviderConsumed, registry]);

  async function refreshAfterClaudeAgentTurnedOn() {
    const [registryRows, synced] = await Promise.all([
      listProviderRegistry(),
      syncExternalProvidersFromBackend(providersRef.current),
    ]);
    setRegistry(registryRows.filter((entry) => !entry.hidden));
    providersRef.current = synced;
    onProvidersChange(synced);
  }

  async function saveClaudeAgent(models: string[], maxTokensDraft: string) {
    const parseTime = (value: string) =>
      Number.isFinite(Date.parse(value)) ? Date.parse(value) : Date.now();
    setMutatingProvider(true);
    try {
      const maxOutputTokens = parseMaxOutputTokens(maxTokensDraft);
      const store = useExternalProvidersStore.getState();
      const existingDisabled = editingProviderId
        ? store.disabledProviders.find((provider) => provider.id === editingProviderId)
        : undefined;
      const existing = editingProviderId
        ? (store.providers.find((provider) => provider.id === editingProviderId) ??
          existingDisabled)
        : undefined;
      if (editingProviderId && !existing) throw new Error("Provider not found.");
      let saved: ExternalProviderConfig;
      if (existing) {
        const updated = await updateProviderConfig(existing.id, {
          models,
          availableModels: [],
          maxOutputTokens,
        });
        saved = {
          ...existing,
          models,
          availableModels: [],
          maxOutputTokens: updated.max_output_tokens ?? undefined,
          updatedAt: parseTime(updated.updated_at),
        };
      } else {
        const created = await createProviderConfig({
          providerType: CLAUDE_AGENT_PROVIDER_TYPE,
          displayName:
            registryByType.get(CLAUDE_AGENT_PROVIDER_TYPE)?.display_name ??
            t("claudeAgent.title"),
          baseUrl: null,
          models,
          availableModels: [],
          maxOutputTokens,
          apiKey: "",
        });
        saved = {
          id: created.id,
          providerType: CLAUDE_AGENT_PROVIDER_TYPE,
          backendProviderType: created.provider_type,
          name: created.display_name,
          baseUrl: "",
          ...connectionApiFields(created.api_type),
          models,
          availableModels: [],
          maxOutputTokens: created.max_output_tokens ?? undefined,
          extraHeaders: created.extra_headers ?? {},
          hasApiKey: created.has_api_key,
          shared: false,
          authKind: created.auth_kind,
          authStatus: created.auth_status,
          createdAt: parseTime(created.created_at),
          updatedAt: parseTime(created.updated_at),
        };
      }
      const after = useExternalProvidersStore.getState();
      if (existingDisabled) {
        // A switched-off row stays editable, so it is updated where it lives.
        setDisabledProviders(
          after.disabledProviders.map((provider) =>
            provider.id === saved.id ? saved : provider,
          ),
        );
      } else {
        const current = after.providers;
        onProvidersChange(
          existing
            ? current.map((provider) => (provider.id === saved.id ? saved : provider))
            : [...current.filter((provider) => provider.id !== saved.id), saved],
        );
      }
      toast.success(existing ? "Provider updated." : "Claude Agent connected.");
      resetForm();
      setPage("list");
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown error";
      toast.error(`Failed to save provider: ${message}`);
    } finally {
      setMutatingProvider(false);
    }
  }

  async function deleteProvider(providerId: string) {
    setMutatingProvider(true);
    try {
      await deleteProviderConfig(providerId);
      removeExternalProviderApiKey(providerId);
      useProviderIconsStore.getState().forget(providerId);
      useConnectionChecksStore.getState().clearCheck(providerId);
      const store = useExternalProvidersStore.getState();
      if (store.disabledProviders.some((provider) => provider.id === providerId)) {
        setDisabledProviders(
          store.disabledProviders.filter((provider) => provider.id !== providerId),
        );
      } else {
        onProvidersChange(store.providers.filter((provider) => provider.id !== providerId));
      }
      clearDeletedProviderSelection(providerId);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown error";
      toast.error(`Failed to delete provider: ${message}`);
    } finally {
      setMutatingProvider(false);
    }
  }

  async function checkConnection(
    provider: ExternalProviderConfig,
    { interactive }: { interactive: boolean },
  ) {
    const checksStore = useConnectionChecksStore.getState();
    if (checksStore.checking[provider.id]) return;
    if (provider.authKind === "chatgpt_oauth") {
      if (provider.authStatus === "connected") {
        checksStore.setCheck(provider.id, {
          ok: true,
          message: "ChatGPT subscription is connected.",
          checkedAt: Date.now(),
        });
      } else if (interactive) {
        await editProvider(provider);
        toast.info("Authorize this ChatGPT subscription.");
      }
      return;
    }
    if (provider.authKind === "github_oauth" && provider.authStatus !== "connected") {
      if (interactive) await editProvider(provider);
      return;
    }
    const savedKey = provider.hasApiKey
      ? ""
      : getExternalProviderApiKey(provider.id).trim();
    if (
      !savedKey &&
      !provider.hasApiKey &&
      provider.providerType !== CLAUDE_AGENT_PROVIDER_TYPE &&
      !supportsRemoteModelCatalog(provider.providerType)
    ) {
      if (!interactive) return;
      await editProvider(provider);
      toast.info(
        isCustomProviderType(provider.providerType)
          ? CUSTOM_PROVIDER_MISSING_KEY_MESSAGE
          : `No API key for ${provider.name}. Add one in Model providers and save.`,
      );
      return;
    }
    checksStore.setChecking(provider.id, true);
    try {
      const result = await testProviderConnection({
        providerType:
          toExternalBackendProviderType(provider.providerType) ??
          provider.providerType,
        providerId: provider.id,
        apiKey: savedKey,
        baseUrl: provider.baseUrl || null,
        apiType: provider.decisionsOnly ? "systemone" : provider.apiType,
        extraHeaders: provider.extraHeaders,
        modelId:
          provider.providerType === LEGACY_CUSTOM_PROVIDER_TYPE ||
          isDecisionConnection(provider) ||
          connectionCheckNeedsModel(provider.providerType, provider.baseUrl)
            ? (provider.models[0] ?? null)
            : null,
      });
      checksStore.setCheck(provider.id, {
        ok: result.success,
        message: result.message,
        // Older backends send no kind; a rejected key is still worth naming.
        kind:
          result.error_kind ??
          (!result.success && KEY_REJECTED_PATTERN.test(result.message) ? "auth" : null),
        checkedAt: Date.now(),
      });
      if (interactive && !result.success) toast.error(result.message);
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown error";
      checksStore.setCheck(provider.id, { ok: false, message, checkedAt: Date.now() });
      if (interactive) toast.error(`Test failed: ${message}`);
    } finally {
      checksStore.setChecking(provider.id, false);
    }
  }

  function checkAllConnections() {
    for (const provider of providers) {
      void checkConnection(provider, { interactive: false });
    }
  }

  async function setProviderEnabled(provider: ExternalProviderConfig, enabled: boolean) {
    setMutatingProvider(true);
    try {
      await updateProviderConfig(provider.id, { isEnabled: enabled });
      const store = useExternalProvidersStore.getState();
      const others = (rows: ExternalProviderConfig[]) =>
        rows.filter((row) => row.id !== provider.id);
      if (enabled) {
        setDisabledProviders(others(store.disabledProviders));
        onProvidersChange([...others(store.providers), provider].sort(byListOrder));
      } else {
        onProvidersChange(others(store.providers));
        setDisabledProviders([...others(store.disabledProviders), provider]);
        useConnectionChecksStore.getState().clearCheck(provider.id);
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : "Unknown error";
      toast.error(`Failed to turn ${enabled ? "on" : "off"} ${provider.name}: ${message}`);
    } finally {
      setMutatingProvider(false);
    }
  }

  const modelChecklist = (clearsTypedIds: boolean) => (
    <ConnectionModelList
      providerType={providerType}
      panelKey={modelsPanelKey}
      models={filteredAvailableModels}
      responseNames={responseNames}
      totalCount={availableModels.length}
      selectedIds={checkedModelIds}
      query={modelSearchQuery}
      onQueryChange={setModelSearchQuery}
      olderCount={olderModelCount}
      showOlder={showOlderModels}
      onShowOlderChange={setShowOlderModels}
      onToggle={toggleModel}
      onSelectAll={selectAllModels}
      onClear={() => {
        clearModelSelection();
        if (clearsTypedIds && !modelSearchQuery.trim()) setManualModelIds("");
      }}
    />
  );

  if (page === "form") {
    const advancedSettings = !isCopilotSubscription && (
      <Collapsible
        open={advancedOpen}
        onOpenChange={setAdvancedOpen}
        className="overflow-hidden"
      >
        <CollapsibleTrigger className="group/advanced flex items-center gap-1 rounded-md py-2 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring">
          Advanced settings
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            className="size-3.5 -rotate-90 transition-transform group-data-[state=open]/advanced:rotate-0"
          />
        </CollapsibleTrigger>
        <CollapsibleContent>
        <div>
          {isRemoteUnsloth ? (
            <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-[minmax(0,1fr)_auto]">
              <div className="flex min-w-0 flex-col gap-0.5">
                <Label
                  htmlFor="provider-remote-tools-only"
                  className="text-sm font-medium"
                >
                  {t("settings.apiKeys.remoteToolsOnly.label")}
                </Label>
                <p
                  id="provider-remote-tools-only-help"
                  className="text-xs leading-snug text-muted-foreground"
                >
                  {t("settings.apiKeys.remoteToolsOnly.description")}
                </p>
              </div>
              <Switch
                className="mt-[var(--ui-title-cap-inset)] justify-self-end"
                ref={remoteToolsRef}
                id="provider-remote-tools-only"
                checked={remoteToolsOnly}
                onCheckedChange={setRemoteToolsOnly}
                aria-describedby="provider-remote-tools-only-help"
              />
            </div>
          ) : null}
          {supportsMaxOutputTokens ? (
            <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
              <div className="flex min-w-0 flex-col gap-0.5">
                <Label
                  htmlFor="provider-max-output-tokens"
                  className="text-sm font-medium"
                >
                  Max Tokens limit
                </Label>
                <p
                  id="provider-max-output-tokens-help"
                  className="text-xs leading-snug text-muted-foreground"
                >
                  {externalMaxTokensUnboundedAtMax(providerType, null)
                    ? "Caps Max Tokens for this provider. Blank lets Max use whatever the model's context window leaves after the prompt."
                    : "Caps Max Tokens for this provider. Blank uses the model's published output limit, or 32,768 when it has none."}
                </p>
              </div>
              <div className="mt-[var(--ui-title-cap-inset)] flex min-w-0 flex-col gap-1.5 @max-[520px]:mt-0">
                {/* Text, not type=number: that blanks "131,072" and silently clears the override. */}
                <Input
                  id="provider-max-output-tokens"
                  type="text"
                  inputMode="numeric"
                  autoComplete="off"
                  spellCheck={false}
                  value={maxOutputTokensDraft}
                  onChange={(event) =>
                    setMaxOutputTokensDraft(event.target.value)
                  }
                  placeholder="Model's limit"
                  aria-describedby="provider-max-output-tokens-help provider-max-output-tokens-warning"
                  className="h-9 text-sm"
                />
                <p
                  id="provider-max-output-tokens-warning"
                  className="text-xs leading-snug text-amber-700 dark:text-amber-400"
                >
                  Requests may fail if the provider rejects this value.
                </p>
              </div>
            </div>
          ) : null}
          {supportsFirstTokenWait ? (
            <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
              <div className="flex min-w-0 flex-col gap-0.5">
                <Label
                  htmlFor="provider-first-token-wait"
                  className="text-sm font-medium"
                >
                  {t("settings.chat.firstTokenLabel")}
                </Label>
                <p
                  id="provider-first-token-wait-help"
                  className="text-xs leading-snug text-muted-foreground"
                >
                  {t("settings.apiKeys.firstTokenWait.description")}
                </p>
              </div>
              <div className="mt-[var(--ui-title-cap-inset)] flex min-w-0 flex-wrap items-center gap-2 @max-[520px]:mt-0">
                <Select
                  value={firstTokenModeDraft}
                  onValueChange={(value) =>
                    setFirstTokenModeDraft(value as FirstTokenMode)
                  }
                >
                  <SelectTrigger
                    id="provider-first-token-wait"
                    aria-describedby="provider-first-token-wait-help"
                    className="h-9 min-w-0 flex-1 text-sm"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="settings">
                      {t("settings.apiKeys.firstTokenWait.useSettings")}
                    </SelectItem>
                    <SelectItem value="custom">
                      {t("settings.chat.firstTokenCustom")}
                    </SelectItem>
                    <SelectItem value="unlimited">
                      {t("settings.chat.firstTokenUnlimited")}
                    </SelectItem>
                  </SelectContent>
                </Select>
                {firstTokenModeDraft === "custom" ? (
                  <>
                    <Input
                      type="text"
                      inputMode="numeric"
                      autoComplete="off"
                      value={firstTokenMinutesDraft}
                      onChange={(event) => setFirstTokenMinutesDraft(event.target.value)}
                      aria-label={t("settings.chat.firstTokenMinutes")}
                      placeholder="60"
                      className="h-9 w-24 text-sm"
                    />
                    <p className="basis-full text-xs text-muted-foreground">
                      {t("settings.chat.firstTokenRange")}
                    </p>
                  </>
                ) : null}
              </div>
            </div>
          ) : null}

          {providerType !== "openai_codex" ? (
            <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
              <div className="flex min-w-0 flex-col gap-0.5">
                <Label
                  htmlFor="provider-extra-headers"
                  className="text-sm font-medium"
                >
                  Extra headers
                </Label>
                <p
                  id="provider-extra-headers-help"
                  className="text-xs leading-snug text-muted-foreground"
                >
                  One per line, as Name: value. {"{{CHAT_SESSION_ID}}"} is the open chat.
                </p>
              </div>
              <Textarea
                id="provider-extra-headers"
                value={extraHeadersDraft}
                onChange={(event) => setExtraHeadersDraft(event.target.value)}
                placeholder={"X-Title: Unsloth\nX-Session-Id: {{CHAT_SESSION_ID}}"}
                aria-describedby="provider-extra-headers-help"
                className="min-h-20 font-mono text-xs md:text-xs"
              />
            </div>
          ) : null}

          {providerType === "llama_cpp" ? (
            <div className="flex items-start justify-between gap-4 py-3">
              <div className="space-y-1">
                <Label
                  htmlFor="provider-auto-reload-models"
                  className="text-sm font-medium"
                >
                  Reload models automatically on connect
                </Label>
                <p
                  id="provider-auto-reload-models-help"
                  className="text-xs text-muted-foreground"
                >
                  Refresh once on connect and after a disconnect while Unsloth is open.
                  New model IDs are enabled automatically. Saved in this browser.
                </p>
              </div>
              <Switch
                className="mt-[var(--ui-title-cap-inset)]"
                id="provider-auto-reload-models"
                checked={autoReloadModels}
                onCheckedChange={setAutoReloadModels}
                aria-describedby="provider-auto-reload-models-help"
              />
            </div>
          ) : null}
          {providerType === "openai_codex" ||
          autoTicksNewlyListedModels({ providerType }) ? (
            <div className="flex items-start justify-between gap-4 py-3">
              <div className="space-y-1">
                <Label
                  htmlFor="provider-new-model-check"
                  className="text-sm font-medium"
                >
                  Check for new models
                </Label>
                <p
                  id="provider-new-model-check-help"
                  className="text-xs text-muted-foreground"
                >
                  {newModelCheckDraft === "off"
                    ? "New models stay unticked."
                    : "New models are ticked for you. Saved in this browser."}
                </p>
              </div>
              <Select
                value={newModelCheckDraft}
                onValueChange={(value) => {
                  if (isNewModelCheckInterval(value)) setNewModelCheckDraft(value);
                }}
              >
                <SelectTrigger
                  id="provider-new-model-check"
                  className="mt-[var(--ui-title-cap-inset)] w-36 shrink-0"
                  aria-describedby="provider-new-model-check-help"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {NEW_MODEL_CHECK_INTERVALS.map((interval) => (
                    <SelectItem key={interval} value={interval}>
                      {NEW_MODEL_CHECK_LABELS[interval]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          ) : null}

          {showCustomReasoning ? (
            <>
              <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
                <div className="flex min-w-0 flex-col gap-0.5">
                  <Label htmlFor="provider-reasoning-support" className="text-sm font-medium">
                    Reasoning support
                  </Label>
                  <p id="provider-reasoning-support-help" className="text-xs leading-snug text-muted-foreground">
                    Turn on only if this endpoint accepts reasoning controls.
                  </p>
                </div>
                <label htmlFor="provider-reasoning-support" className="flex cursor-pointer items-center gap-2 text-sm">
                  <Checkbox
                    id="provider-reasoning-support"
                    checked={reasoningConfig?.enabled === true}
                    aria-describedby="provider-reasoning-support-help"
                    onCheckedChange={(checked) => setReasoningConfig({
                      enabled: checked === true,
                      style: reasoningConfig?.style ?? "reasoning_effort",
                    })}
                  />
                  Enable reasoning controls
                </label>
              </div>
              {reasoningConfig?.enabled ? (
                <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
                  <div className="flex min-w-0 flex-col gap-0.5">
                    <Label htmlFor="provider-reasoning-style" className="text-sm font-medium">
                      Reasoning parameter style
                    </Label>
                    <p className="text-xs leading-snug text-muted-foreground">
                      The request format your endpoint supports.
                    </p>
                  </div>
                  <div className="mt-[var(--ui-title-cap-inset)] flex min-w-0 flex-col gap-1.5 @max-[520px]:mt-0">
                    <Select
                      value={reasoningConfig.style}
                      onValueChange={(style) => setReasoningConfig({
                        enabled: true,
                        style: style as CustomReasoningConfig["style"],
                      })}
                    >
                      <SelectTrigger id="provider-reasoning-style" className="h-9 w-full text-sm" aria-describedby="provider-reasoning-style-help">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="reasoning_effort">reasoning_effort</SelectItem>
                        <SelectItem value="reasoning">reasoning (enabled / effort)</SelectItem>
                        <SelectItem value="thinking">thinking (enabled / disabled)</SelectItem>
                        <SelectItem value="chat_template_kwargs.enable_thinking">chat_template_kwargs.enable_thinking</SelectItem>
                      </SelectContent>
                    </Select>
                    <p id="provider-reasoning-style-help" className="text-xs leading-snug text-muted-foreground">
                      {reasoningConfig.style === "reasoning_effort"
                        ? 'Thinking off sends reasoning_effort: "none".'
                        : reasoningConfig.style === "reasoning"
                          ? "Thinking off sends reasoning: { enabled: false }."
                          : reasoningConfig.style === "thinking"
                            ? 'Thinking off sends thinking: { type: "disabled" }.'
                            : "Thinking off sends chat_template_kwargs: { enable_thinking: false }."}
                    </p>
                  </div>
                </div>
              ) : null}
            </>
          ) : null}
          {showCustomReasoning ? (
            <div className="flex items-start justify-between gap-4 py-3">
              <div className="flex min-w-0 flex-col gap-0.5">
                <Label
                  htmlFor="provider-request-usage"
                  className="text-sm font-medium"
                >
                  {t("settings.apiKeys.requestUsage.label")}
                </Label>
                <p
                  id="provider-request-usage-help"
                  className="text-xs leading-snug text-muted-foreground"
                >
                  {t("settings.apiKeys.requestUsage.description")}
                </p>
              </div>
              <Switch
                className="mt-[var(--ui-title-cap-inset)]"
                id="provider-request-usage"
                checked={requestUsage}
                onCheckedChange={setRequestUsage}
                aria-describedby="provider-request-usage-help"
              />
            </div>
          ) : null}
          {showReasoningToggle ? (
            <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-center gap-4 py-3 @max-[520px]:grid-cols-1">
              <div className="flex min-w-0 flex-col gap-0.5">
                <Label
                  htmlFor="provider-is-reasoning"
                  className="text-sm font-medium"
                >
                  Unrecognized reasoning model
                </Label>
                <p className="text-xs leading-snug text-muted-foreground">
                  Known models like Qwen3 and gpt-oss are detected
                  automatically. Turn on to show a Thinking switch for any
                  other model.
                </p>
              </div>
              <label
                htmlFor="provider-is-reasoning"
                className="flex cursor-pointer items-center gap-2 text-sm"
              >
                <Checkbox
                  id="provider-is-reasoning"
                  checked={isReasoningModel}
                  onCheckedChange={(checked) =>
                    setIsReasoningModel(checked === true)
                  }
                />
                Show a Thinking switch
              </label>
            </div>
          ) : null}
        </div>
        </CollapsibleContent>
      </Collapsible>
    );

    return (
      <div ref={pageTopRef} className="@container -mt-3 flex shrink-0 flex-col gap-2">
        <header className="flex items-center gap-2 pr-8 group-data-stacked/settings:pr-0">
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            className="-ml-2 size-8"
            onClick={closeForm}
            aria-label="Back to providers"
            title="Back to providers"
          >
            <ArrowLeftIcon className="size-4" />
          </Button>
          <div className="flex min-w-0 items-center gap-2 leading-none">
            <span className="text-xs font-medium text-muted-foreground">
              Model providers
            </span>
            <span className="size-1 rounded-full bg-muted-foreground/35" />
            <span
              className="truncate text-xs font-medium text-muted-foreground"
              title={formTitle}
            >
              {formTitle}
            </span>
          </div>
        </header>

        <div className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-col gap-3">
          <section>
            <div>
              <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-center gap-4 pt-3 pb-4 @max-[520px]:grid-cols-1">
                <div className="flex min-w-0 items-center gap-4">
                  {providerType ? (
                    <CustomIconPicker
                      src={shownIcon}
                      shape={shownShape}
                      onSrc={setIconDraft}
                      onShape={setShapeDraft}
                      label="Change provider icon"
                      fallback={
                        <ApiProviderLogo
                          providerType={providerType}
                          name={customProviderName || editingProvider?.name || selectedProviderLabel || undefined}
                          customSrc={null}
                          className="size-10"
                        />
                      }
                    />
                  ) : null}
                <div className="flex min-w-0 flex-col gap-0.5">
                  <Label
                    htmlFor="provider-preset"
                    className="text-sm font-medium"
                  >
                    Connection
                  </Label>
                  <p className="text-xs leading-snug text-muted-foreground">
                    {isClaudeAgent
                      ? t("claudeAgent.intro")
                      : "A provider or your own server."}
                  </p>
                </div>
                </div>
                <Select
                  value={connectionPickerValue(providerType)}
                  onValueChange={chooseProviderType}
                >
                  <SelectTrigger
                    id="provider-preset"
                    className="h-9 w-full text-sm"
                    disabled={editingProviderId != null}
                  >
                    <SelectValue placeholder="Choose a provider" />
                  </SelectTrigger>
                  {/* No scroll chevrons: the list scrolls by wheel, trackpad and keyboard. */}
                  <SelectContent
                    ref={fadeProviderMenuEdges}
                    className="[&_[data-slot=select-scroll-down-button]]:hidden [&_[data-slot=select-scroll-up-button]]:hidden"
                  >
                    {pickerGroups.map((group, groupIndex) => (
                      <Fragment key={group.id}>
                        {groupIndex > 0 ? <SelectSeparator className="mx-2" /> : null}
                        <SelectGroup aria-label={group.label}>
                          {group.id === "popular" ? null : (
                            <SelectLabel>{group.label}</SelectLabel>
                          )}
                          {group.items.map((item, itemIndex) => (
                            <SelectItem
                              key={item.providerType}
                              value={item.providerType}
                              className="rounded-full"
                              ref={
                                group.id === "even-more" && itemIndex === 0
                                  ? capProviderMenuAtItem
                                  : undefined
                              }
                            >
                              <span className="flex min-w-0 items-center gap-2">
                                <ApiProviderLogo
                                  providerType={item.providerType}
                                  className="size-4"
                                  title={item.name}
                                />
                                <span className="truncate">{item.name}</span>
                                {item.providerType === CLAUDE_AGENT_PROVIDER_TYPE ? (
                                  <ClaudeExperimentalBadge />
                                ) : null}
                              </span>
                            </SelectItem>
                          ))}
                        </SelectGroup>
                      </Fragment>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              {editingProviderId == null && isManagedEngineType(providerType) ? (
                <ManagedEngineHint engine={providerType} />
              ) : null}

              {isClaudeAgent ? null : (<>
              {isOpenCodeProviderType(providerType) ? (
                <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
                  <div className="flex min-w-0 flex-col gap-0.5">
                    <Label htmlFor="provider-opencode-plan" className="text-sm font-medium">
                      Plan
                    </Label>
                    <p className="text-xs leading-snug text-muted-foreground">
                      The same OpenCode key works for both.
                    </p>
                  </div>
                  <Select value={providerType} onValueChange={chooseProviderType}>
                    <SelectTrigger
                      id="provider-opencode-plan"
                      className="mt-[var(--ui-title-cap-inset)] h-9 w-full text-sm @max-[520px]:mt-0"
                      disabled={editingProviderId != null}
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {OPENCODE_PLANS.map((plan) => (
                        <SelectItem key={plan.providerType} value={plan.providerType}>
                          {plan.label}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              ) : null}

              {showApiKeyField ? (
                <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
                  <div className="flex min-w-0 flex-col gap-0.5">
                    <Label
                      htmlFor="provider-api-key"
                      className="text-sm font-medium"
                    >
                      API key {keyOptional ? "(optional)" : ""}
                    </Label>
                    <p className="text-xs leading-snug text-muted-foreground">
                      {editingProviderHasSavedKey
                        ? "Saved securely. Leave blank to keep it."
                        : "Saved securely."}
                    </p>
                    {apiKeyUrl ? (
                      <button
                        type="button"
                        onClick={() => openExternalLink(apiKeyUrl)}
                        className="inline-flex w-fit items-center gap-0.5 rounded-sm text-xs text-control-accent underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                      >
                        Get an API key
                        <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
                      </button>
                    ) : null}
                  </div>
                  <div className="mt-[var(--ui-title-cap-inset)] min-w-0 @max-[520px]:mt-0">
                    {/* Own box, so the eye stays centred on the input when messages render below it. */}
                    <div className="relative">
                    <Input
                      id="provider-api-key"
                      type={showApiKey ? "text" : "password"}
                      data-own-reveal
                      data-reload-snapshot-sensitive
                      value={apiKey}
                      onChange={(event) => {
                        setApiKey(event.target.value);
                        if (event.target.value.trim()) setClearApiKeyRequested(false);
                      }}
                      placeholder={
                        editingProviderHasSavedKey
                          ? "Leave blank to keep saved key"
                          : "Enter API key"
                      }
                      aria-invalid={keyRejected || undefined}
                      aria-describedby={keyRejected ? "provider-api-key-error" : undefined}
                      className="h-9 pr-9 text-sm"
                    />
                    <button
                      type="button"
                      onClick={() => setShowApiKey((visible) => !visible)}
                      className="absolute top-1/2 right-1.5 flex size-5 -translate-y-1/2 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                      aria-label={showApiKey ? "Hide API key" : "Show API key"}
                      aria-pressed={showApiKey}
                    >
                      {showApiKey ? (
                        <HugeiconsIcon icon={ViewIcon} className="size-3.5" />
                      ) : (
                        <HugeiconsIcon icon={ViewOffSlashIcon} className="size-3.5" />
                      )}
                    </button>
                    </div>
                    {editingProviderHasSavedKey ? (
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        className="mt-1 h-7 px-2 text-xs"
                        onClick={() => {
                          setApiKey("");
                          setClearApiKeyRequested((requested) => !requested);
                        }}
                      >
                        {clearApiKeyRequested ? "Keep saved key" : "Remove saved key"}
                      </Button>
                    ) : null}
                    {clearApiKeyRequested ? (
                      <p className="mt-1 text-xs text-destructive">
                        The saved key will be removed when you save this provider.
                      </p>
                    ) : null}
                    {keyRejected ? (
                      <p
                        id="provider-api-key-error"
                        role="alert"
                        className="mt-1 text-xs text-destructive"
                      >
                        {formCheck?.state === "error" ? formCheck.message : null} Check
                        that the whole key was pasted.
                      </p>
                    ) : null}

                  </div>
                </div>
              ) : null}

              {isCustomProvider ? (
                <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-center gap-4 py-3 @max-[520px]:grid-cols-1">
                  <Label
                    htmlFor="provider-custom-name"
                    className="text-sm font-medium"
                  >
                    Connection name
                  </Label>
                  <Input
                    id="provider-custom-name"
                    type="text"
                    value={customProviderName}
                    onChange={(event) =>
                      setCustomProviderName(event.target.value)
                    }
                    placeholder={CUSTOM_PROVIDER_DISPLAY_NAME}
                    className="h-9 text-sm"
                  />
                </div>
              ) : null}

              {shouldShowProviderApiType(providerType) ? (
                <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
                  <div className="flex min-w-0 flex-col gap-0.5">
                    <Label htmlFor="provider-api-type" className="text-sm font-medium">
                      API type
                    </Label>
                    <p className="text-xs leading-snug text-muted-foreground">
                      The endpoint your models support.
                    </p>
                  </div>
                  <Select
                    value={apiType}
                    onValueChange={(value) => {
                      setApiType(value as ConnectionApiType);
                      if (value !== "chat_completions") setReasoningConfig(null);
                    }}
                  >
                    <SelectTrigger
                      id="provider-api-type"
                      className="mt-[var(--ui-title-cap-inset)] h-9 w-full text-sm @max-[520px]:mt-0"
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="chat_completions">OpenAI Chat Completions</SelectItem>
                      <SelectItem value="responses">OpenAI Responses</SelectItem>
                      <SelectItem value="systemone">System One (decisions)</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              ) : null}
              {isCustomProvider &&
              selectedProviderContract?.base_url_editable !== false ? (
                <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
                  <div className="flex min-w-0 flex-col gap-0.5">
                    <Label
                      htmlFor="provider-base-url"
                      className="text-sm font-medium"
                    >
                      Base URL
                    </Label>
                    <p className="text-xs leading-snug text-muted-foreground">
                      {decisionsOnly
                        ? "Up to the version, such as /v1. Unsloth adds /systemone."
                        : "OpenAI-compatible endpoint."}
                    </p>
                  </div>
                  <Input
                    id="provider-base-url"
                    type="text"
                    value={baseUrlDraft}
                    onChange={(event) => {
                      setBaseUrlDraft(event.target.value);
                      if (providerType === "splash") {
                        // Retire any listing for the previous server, keeping explicitly saved IDs.
                        formCheckRequestRef.current += 1;
                        setModelsLoading(false);
                        setFormCheck(null);
                        setResponseNames(undefined);
                        if (!editingProviderId) setSelectedModelIds([]);
                        setAvailableModels(editingProviderId ? selectedModelIds : []);
                      }
                    }}
                    placeholder={customProviderBaseUrlPlaceholder(providerType)}
                    className="mt-[var(--ui-title-cap-inset)] h-9 text-sm @max-[520px]:mt-0"
                  />
                </div>
              ) : null}

              {showShareToggle ? (
                <div className="flex items-start justify-between gap-4 py-3">
                  <div className="space-y-1">
                    <Label
                      htmlFor="provider-shared"
                      className="text-sm font-medium"
                    >
                      Share with all accounts
                    </Label>
                    <p
                      id="provider-shared-help"
                      className="text-xs text-muted-foreground"
                    >
                      Other accounts can chat with its models using your saved
                      key, but cannot see the key or change the connection. Model
                      access in Settings &gt; Accounts limits which models each
                      account sees.
                    </p>
                  </div>
                  <Switch
                    className="mt-[var(--ui-title-cap-inset)]"
                    id="provider-shared"
                    checked={sharedDraft}
                    onCheckedChange={setSharedDraft}
                    aria-describedby="provider-shared-help"
                  />
                </div>
              ) : null}
              </>)}
            </div>
          </section>

          {isClaudeAgent ? (
            <ClaudeAgentSetup
              key={editingProviderId ?? "new"}
              savedModels={editingProvider ? editingProvider.models : null}
              savedMaxOutputTokens={maxOutputTokensDraft}
              off={claudeAgentOff}
              saving={mutatingProvider}
              onTurnedOn={refreshAfterClaudeAgentTurnedOn}
              onSave={(models, maxTokens) => void saveClaudeAgent(models, maxTokens)}
              onCancel={closeForm}
            />
          ) : (<>
          {supportsAutoCompactTokens ? (
            <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
              <div className="flex min-w-0 flex-col gap-0.5">
                <Label
                  htmlFor="provider-auto-compact-tokens"
                  className="text-sm font-medium"
                >
                  Auto-compact at
                </Label>
                <p
                  id="provider-auto-compact-tokens-help"
                  className="text-xs leading-snug text-muted-foreground"
                >
                  {compactionModeDraft !== "summary"
                    ? "How full the model's context window gets before the oldest messages are dropped."
                    : "How full the model's context window gets before older messages are summarized."}{" "}
                  Default {AUTO_COMPACT_PERCENT_DEFAULT}%.
                </p>
                <p
                  id="provider-auto-compact-tokens-note"
                  className="mt-1 text-xs leading-snug text-muted-foreground"
                >
                  {providerType === "anthropic"
                    ? "Never below 50,000 tokens on this provider. "
                    : ""}
                  {autoCompactModel
                    ? `Blank uses the setting for all models.${
                        autoCompactModelWindow
                          ? ` ${autoCompactPercent}% of this model's ${autoCompactModelWindow.toLocaleString()}-token window is ${Math.floor((autoCompactModelWindow * autoCompactPercent) / 100).toLocaleString()} tokens.`
                          : ""
                      }`
                    : autoCompactOverrideCount > 0
                      ? `${autoCompactOverrideCount === 1 ? "1 model has its own setting" : `${autoCompactOverrideCount} models have their own settings`}.`
                      : autoCompactModels.length > 0
                        ? "Pick a model in the menu to give it its own setting."
                        : ""}
                  {!autoCompactModel &&
                  legacyAutoCompactTokens != null &&
                  !autoCompactPercentDraft.trim()
                    ? ` Saved earlier as ${legacyAutoCompactTokens.toLocaleString()} tokens; picking a percent replaces it.`
                    : ""}
                </p>
              </div>
              <div className="mt-[var(--ui-title-cap-inset)] flex min-w-0 flex-col gap-1.5 @max-[520px]:mt-0">
                {autoCompactModels.length > 0 ? (
                  <Select
                    value={autoCompactModel ?? AUTO_COMPACT_ALL_MODELS}
                    onValueChange={(value) =>
                      setAutoCompactScope(
                        value === AUTO_COMPACT_ALL_MODELS ? "" : value,
                      )
                    }
                  >
                    <SelectTrigger
                      aria-label="Auto-compact setting for"
                      className="h-9 w-full text-sm"
                    >
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem
                        value={AUTO_COMPACT_ALL_MODELS}
                        className="rounded-full"
                      >
                        All models
                      </SelectItem>
                      {autoCompactModels.map((model) => {
                        const own = readPercent(
                          autoCompactByModelDraft[model] ?? "",
                        );
                        return (
                          <SelectItem
                            key={model}
                            value={model}
                            className="rounded-full"
                          >
                            {own === null ? model : `${model} (${own}%)`}
                          </SelectItem>
                        );
                      })}
                    </SelectContent>
                  </Select>
                ) : null}
                <div className="flex min-w-0 items-center gap-3">
                  <Slider
                    min={AUTO_COMPACT_PERCENT_MIN}
                    max={AUTO_COMPACT_PERCENT_MAX}
                    step={AUTO_COMPACT_PERCENT_STEP}
                    value={[autoCompactPercent]}
                    onValueChange={([percent]) =>
                      setAutoCompactDraft(formatAutoCompactPercent(percent))
                    }
                    aria-label="Auto-compact at"
                    thumbValueText={(percent) => `${percent}% of the context window`}
                    className="min-w-0 flex-1"
                  />
                  <Input
                    id="provider-auto-compact-tokens"
                    type="text"
                    inputMode="numeric"
                    autoComplete="off"
                    spellCheck={false}
                    value={autoCompactDraft}
                    onChange={(event) => setAutoCompactDraft(event.target.value)}
                    placeholder={formatAutoCompactPercent(
                      autoCompactModel ? allModelsPercent : AUTO_COMPACT_PERCENT_DEFAULT,
                    )}
                    aria-describedby="provider-auto-compact-tokens-help provider-auto-compact-tokens-note"
                    className="h-9 w-20 shrink-0 text-sm tabular-nums"
                  />
                </div>
              </div>
            </div>
          ) : null}

          {supportsAutoCompactTokens ? (
            <div className="grid grid-cols-[minmax(140px,1fr)_minmax(0,calc(320px*var(--ui-space-scale,1)))] items-start gap-4 py-3 @max-[520px]:grid-cols-1">
              <div className="flex min-w-0 flex-col gap-0.5">
                <Label
                  htmlFor="provider-compaction-mode"
                  className="text-sm font-medium"
                >
                  When the chat is full
                </Label>
                <p
                  id="provider-compaction-mode-help"
                  className="text-xs leading-snug text-muted-foreground"
                >
                  {compactionModeDraft === "rolling"
                    ? "Just enough of the oldest turns leave the model's context on each message, with no summary call. Search conversation brings them back word for word."
                    : compactionModeDraft === "checkpoint"
                      ? "Everything before the latest turn leaves the model's context at once, as on a local model, with no summary call. Search conversation brings it back word for word."
                      : "The same model writes a summary of the older turns; the recent ones stay as they are."}
                </p>
              </div>
              <Select
                value={compactionModeDraft}
                onValueChange={(value) =>
                  setCompactionModeDraft(
                    normalizeCompactionMode(value) ?? "summary",
                  )
                }
              >
                <SelectTrigger
                  id="provider-compaction-mode"
                  aria-describedby="provider-compaction-mode-help"
                  className="mt-[var(--ui-title-cap-inset)] h-9 w-full text-sm @max-[520px]:mt-0"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="summary">Summarize older turns</SelectItem>
                  <SelectItem value="rolling">Drop oldest turns</SelectItem>
                  <SelectItem value="checkpoint">Reset to latest turn</SelectItem>
                </SelectContent>
              </Select>
            </div>
          ) : null}

          {!isCodexSubscription && advancedSettings}

          {isCopilotSubscription ? (
            <GitHubCopilotConnect
              providerId={editingProviderId}
              authStatus={editingProvider?.authStatus}
              chatEnabled={copilotChatEnabled}
              onStartChat={startCopilotChat}
              onChanged={async (id, connected) => {
                const request = ++codexCatalogRequestRef.current;
                formCheckRequestRef.current += 1;
                setFormCheck(null);
                useConnectionChecksStore.getState().clearCheck(id);
                setModelsLoading(true);
                try {
                  const synced = await syncExternalProvidersFromBackend(providersRef.current);
                  providersRef.current = synced;
                  onProvidersChange(synced);
                  if (request !== codexCatalogRequestRef.current) return;
                  if (!connected) {
                    setAvailableModels([]);
                    setSelectedModelIds([]);
                    return;
                  }

                  setEditingProviderId(id);
                  const disabled = useExternalProvidersStore
                    .getState()
                    .disabledProviders.find((provider) => provider.id === id);
                  if (disabled) {
                    setAvailableModels(
                      withSavedModelIds(disabled.availableModels ?? [], disabled.models),
                    );
                    setSelectedModelIds(disabled.models);
                    return;
                  }
                  const models = await listProviderModels({
                    providerType: "github_copilot",
                    providerId: id,
                    apiKey: "",
                  });
                  if (request !== codexCatalogRequestRef.current) return;
                  const ids = [...new Set(models.map((model) => model.id))];
                  if (ids.length === 0) {
                    throw new Error("GitHub Copilot returned no models for this account.");
                  }
                  const saved = providersRef.current.find((provider) => provider.id === id);
                  const selected = saved?.models.filter((model) => ids.includes(model)) ?? [];
                  const enabled = selected.length ? selected : [ids[0]];
                  await updateProviderConfig(id, { models: enabled, availableModels: ids });
                  const refreshed = await syncExternalProvidersFromBackend(providersRef.current);
                  providersRef.current = refreshed;
                  onProvidersChange(refreshed);
                  if (request !== codexCatalogRequestRef.current) return;
                  setAvailableModels(ids);
                  setSelectedModelIds(enabled);
                } finally {
                  if (request === codexCatalogRequestRef.current) setModelsLoading(false);
                }
              }}
            />
          ) : null}
          {isCodexSubscription ? (
            <OpenAICodexConnect
              providerId={editingProviderId}
              authStatus={editingProvider?.authStatus}
              ensureProvider={ensureCodexProvider}
              onChanged={async () => {
                // Take a fresh generation: sharing one let an in-flight catalog request clear
                // the loading flag and re-enable Save mid-sync.
                const request = ++codexCatalogRequestRef.current;
                const changedProviderId = editingProviderId;
                // Save is gated on this, so nothing is saved before the plan's list is read.
                setModelsLoading(true);
                let owned = true;
                try {
                  const synced = await syncExternalProvidersFromBackend(providersRef.current);
                  providersRef.current = synced;
                  onProvidersChange(synced);
                  if (request !== codexCatalogRequestRef.current) {
                    owned = false;
                    return;
                  }
                  const connected = synced.find(
                    (provider) => provider.id === changedProviderId,
                  );
                  if (connected) {
                    owned = await applyCodexSubscriptionModels(
                      connected.id,
                      connected.models,
                      connected.authStatus,
                    );
                  }
                } catch (error) {
                  owned = request === codexCatalogRequestRef.current;
                  throw error;
                } finally {
                  if (owned) setModelsLoading(false);
                }
              }}
            />
          ) : null}

          <section>
            <AnimatePresence initial={false} mode="wait">
              <motion.div
                key={modelsPanelKey}
                className="origin-top overflow-hidden"
                initial={reduceMotion ? false : { opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={reduceMotion ? undefined : { opacity: 0, height: 0 }}
                transition={{
                  height: {
                    duration: PROVIDER_FORM_DURATION,
                    ease: PROVIDER_FORM_EASE,
                  },
                  opacity: {
                    duration: reduceMotion ? 0 : 0.14,
                    ease: PROVIDER_FORM_EASE,
                  },
                }}
              >
                <div
                  className={`flex flex-wrap items-start justify-between gap-3 py-3`}
                >
                  <div className="flex min-w-0 flex-col gap-0.5">
                    <Label className="text-sm font-medium">Models</Label>
                    <p className="text-xs leading-snug text-muted-foreground">
                      {modelStatusLabel}
                    </p>
                  </div>
                  <div data-title-line-control={true} className="shrink-0">
                    {availableModels.length > 0 ? (
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon-sm"
                        className="size-7 text-muted-foreground hover:text-foreground"
                        disabled={loadModelsDisabled}
                        title={loadModelsTitle ?? "Reload models"}
                        aria-label="Reload models"
                        onClick={() => void loadModels()}
                      >
                        {modelsLoading || catalogAutoLoading ? (
                          <Spinner className="size-4" />
                        ) : (
                          <HugeiconsIcon icon={Refresh01Icon} className="size-4" />
                        )}
                      </Button>
                    ) : (
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        className="shrink-0"
                        disabled={loadModelsDisabled}
                        title={loadModelsTitle}
                        onClick={() => void loadModels()}
                      >
                        {modelsLoading || catalogAutoLoading ? (
                          <>
                            <Spinner className="mr-2 size-3.5" />
                            Loading…
                          </>
                        ) : (
                          "Load available models"
                        )}
                      </Button>
                    )}
                  </div>
                </div>
                {isCodexSubscription && advancedSettings}
                {formCheck && !keyRejected ? (
                  <div
                    role={formCheck.state === "error" ? "alert" : "status"}
                    className="py-2"
                  >
                    <ConnectionStatusLine
                      status={
                        formCheck.state === "checking"
                          ? { tone: "muted", label: "Checking" }
                          : formCheck.state === "ok"
                            ? { tone: "ok", label: formCheck.message }
                            : { tone: "error", label: "Check failed", detail: formCheck.message }
                      }
                    />
                  </div>
                ) : null}
                {isCustomProvider && !supportsRemoteModelCatalog(providerType) ? (
                  <div className="space-y-3 py-3">
                    <div className="space-y-2">
                      <Label
                        htmlFor="provider-manual-models"
                        className="text-sm font-medium"
                      >
                        Model IDs (one per line or comma-separated)
                      </Label>
                      <Textarea
                        id="provider-manual-models"
                        value={manualModelIds}
                        onChange={(event) =>
                          setManualModelIds(event.target.value)
                        }
                        placeholder={customProviderModelIdsPlaceholder(providerType)}
                        rows={5}
                        className="min-h-[calc(100px*var(--ui-space-scale,1))] resize-y font-mono text-sm"
                      />
                    </div>
                  </div>
                ) : isCuratedModelList && (availableModels.length > 0 || modelIdsEditable) ? (
                  <div className="space-y-3 py-3">
                    <p className="text-xs leading-relaxed text-muted-foreground">
                      Select from suggestions below or enter exact model IDs.
                    </p>
                    {availableModels.length > 0 ? modelChecklist(true) : null}
                    {modelIdsEditable ? (
                      <div className="space-y-2">
                        <Label
                          htmlFor="provider-manual-models"
                          className="text-sm font-medium"
                        >
                          Model IDs (one per line or comma-separated)
                        </Label>
                        <Textarea
                          id="provider-manual-models"
                          value={manualModelIds}
                          onChange={(event) => setManualModelIds(event.target.value)}
                          placeholder={"model-id-1\nmodel-id-2"}
                          rows={5}
                          className="min-h-[calc(100px*var(--ui-space-scale,1))] resize-y font-mono text-sm"
                        />
                      </div>
                    ) : null}
                  </div>
                ) : availableModels.length === 0 &&
                  !allowsManualModelIdsWithCatalog(providerType) ? null : (
                  <div className="space-y-3 py-3">
                    {availableModels.length === 0 ? null : modelChecklist(false)}
                    {allowsManualModelIdsWithCatalog(providerType) ? (
                      <div className="space-y-2">
                        <Label
                          htmlFor="provider-manual-models"
                          className="text-sm font-medium"
                        >
                          {availableModels.length === 0
                            ? "Or enter model IDs manually (one per line or comma-separated)"
                            : "Additional model IDs (one per line or comma-separated)"}
                        </Label>
                        <Textarea
                          id="provider-manual-models"
                          value={manualModelIds}
                          onChange={(event) =>
                            setManualModelIds(event.target.value)
                          }
                          placeholder={customProviderModelIdsPlaceholder(
                            providerType,
                          )}
                          rows={4}
                          className="min-h-[calc(80px*var(--ui-space-scale,1))] resize-y font-mono text-sm"
                        />
                      </div>
                    ) : null}
                  </div>
                )}
              </motion.div>
            </AnimatePresence>
          </section>

          {/* -mb-3 trims the settings pane's p-6 so the gap below the last row matches the gap-3 above. */}
          <div
            className={cn(
              "flex flex-wrap items-center justify-end gap-3",
              !runsStudioToolsLocally && "-mb-3",
            )}
          >
            <div className="flex flex-wrap gap-2">
              {usesOAuth ? null : (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  disabled={!canTestDraft || testingDraft || modelsLoading || mutatingProvider}
                  title={
                    canTestDraft
                      ? "Check this connection as typed, before saving"
                      : "Enter an API key first"
                  }
                  onClick={() => void testDraftConnection()}
                >
                  {testingDraft ? <Spinner className="size-3.5" data-icon="inline-start" /> : null}
                  Test connection
                </Button>
              )}
              <Button
                type="button"
                variant="primary"
                size="sm"
                disabled={
                  registryLoading ||
                  syncingProviders ||
                  modelsLoading ||
                  mutatingProvider ||
                  copilotNeedsSignIn
                }
                onClick={() =>
                  editingProviderId
                    ? void saveProviderEdits()
                    : void addProvider()
                }
              >
                {editingProviderId ? "Save provider" : "Add provider"}
              </Button>
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={closeForm}
              >
                Cancel
              </Button>
            </div>
          </div>
          {runsStudioToolsLocally ? (
            <p className="-mb-1 px-1 pt-1.5 text-xs leading-snug text-muted-foreground">
              {!isRemoteUnsloth
                ? "Search, Tools and MCP run on this machine and send results to the provider."
                : remoteToolsOnly
                  ? "Search, Tools and MCP only run on the remote Unsloth."
                  : "Search, Tools and MCP run on the remote Unsloth when it allows them, otherwise on this machine. Change this in Advanced settings."}{" "}
              Risky calls still ask first.
            </p>
          ) : null}
          </>)}
        </div>
      </div>
    );
  }

  const listedProviders = [
    ...providers.map((provider) => ({ provider, enabled: true })),
    ...disabledProviders.map((provider) => ({ provider, enabled: false })),
  ].sort((a, b) => byListOrder(a.provider, b.provider));
  const connectionCount = listedProviders.length;
  const connectedTypes = new Set(
    allProviders.map((provider) => connectionPickerValue(provider.providerType)),
  );
  const checkingAny = providers.some((provider) => checkingIds[provider.id]);
  const oldestCheckAt = providers.reduce<number | null>((oldest, provider) => {
    const at = checks[provider.id]?.checkedAt;
    return at === undefined ? oldest : oldest === null ? at : Math.min(oldest, at);
  }, null);

  return (
    <div ref={pageTopRef} className="settings-page min-h-0">
      <header className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-wrap items-start justify-between gap-3 pe-10 group-data-stacked/settings:pe-0">
        <div className="flex min-w-0 flex-col gap-1">
          <h1 className="text-xl font-semibold font-heading">Model providers</h1>
          <p className="text-xs text-muted-foreground">
            Use cloud providers and your own servers in chat.
            {isAccountOwner && (
              <button
                type="button"
                className="ms-1 underline underline-offset-2 hover:text-foreground"
                onClick={() => {
                  if (onClose) onClose();
                  else useSettingsDialogStore.getState().closeDialog();
                  void navigate({ to: "/api-monitor", hash: "connected-models" });
                }}
              >
                Manage API access
              </button>
            )}
          </p>
        </div>
        {/* Top edge on the h1's cap top (text-xl at leading 1.4; Hellix: 0.322em). */}
        <div className="mt-[calc(var(--text-xl)*0.322)] flex min-w-0 flex-wrap items-center gap-2">
          <label className="flex h-9 shrink-0 items-center gap-4 rounded-full border border-border/60 px-3.5 text-xs font-medium text-foreground">
            <span>Enable model providers</span>
            <Switch
              className="scale-[0.88]"
              checked={connectionsEnabled}
              onCheckedChange={setConnectionsEnabled}
              aria-label="Enable model providers"
              title="Turn model providers on or off in chat. API access is managed separately."
            />
          </label>
        </div>
      </header>

      <div className="max-w-[calc(760px*var(--ui-space-scale,1))]">
        <SettingsSection
          title="Your providers"
          description={`${connectionCount} ${connectionCount === 1 ? "provider" : "providers"} · ${totalModels} ${totalModels === 1 ? "model" : "models"}`}
          action={
            providers.length > 0 ? (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
                disabled={checkingAny || !connectionsEnabled}
                onClick={checkAllConnections}
                title="Check every provider now"
              >
                {checkingAny ? (
                  <Spinner className="size-3.5" data-icon="inline-start" />
                ) : (
                  <HugeiconsIcon icon={Refresh01Icon} data-icon="inline-start" />
                )}
                {checkingAny
                  ? "Checking"
                  : oldestCheckAt === null
                    ? "Check all"
                    : `Checked ${formatCheckedAgo(oldestCheckAt, now)}`}
              </Button>
            ) : undefined
          }
        >
          {listedProviders.length === 0 ? (
            <div className="py-3">
              <div className="flex min-w-0 flex-col gap-0.5">
                <span className="text-sm font-medium text-foreground">
                  No providers yet
                </span>
                <span className="text-xs leading-snug text-muted-foreground">
                  {syncingProviders
                    ? "Loading your providers"
                    : "Pick a provider below."}
                </span>
              </div>
            </div>
          ) : (
            listedProviders.map(({ provider, enabled }) => {
              const registryEntry = registryByType.get(provider.providerType);
              const providerLabel =
                registryEntry?.display_name ??
                customProviderDisplayName(provider.providerType);
              const customEndpoint =
                provider.baseUrl && provider.baseUrl !== registryEntry?.base_url
                  ? endpointHost(provider.baseUrl)
                  : "";
              const source = [
                providerLabel === provider.name ? "" : providerLabel,
                customEndpoint,
              ]
                .filter(Boolean)
                .join(" · ");
              return (
                <ConnectionRow
                  key={provider.id}
                  provider={provider}
                  enabled={enabled}
                  status={connectionStatus(provider, {
                    enabled: enabled && connectionsEnabled,
                    keyOptional:
                      provider.providerType === CLAUDE_AGENT_PROVIDER_TYPE ||
                      (isCustomProviderType(provider.providerType) &&
                        !isCloudPresetProviderType(provider.providerType)) ||
                      getExternalProviderApiKey(provider.id).trim().length > 0,
                    checking: checkingIds[provider.id] === true,
                    check: checks[provider.id],
                    now,
                  })}
                  source={source}
                  modelSummary={formatModelSummary(
                    provider.providerType,
                    provider.models,
                    claudeAgentNames,
                  )}
                  badges={
                    <>
                      <span className="shrink-0 rounded-full border border-control-accent/15 bg-control-accent/8 px-1.5 py-0.5 text-ui-10 leading-none text-control-accent">
                        {provider.models.length}{" "}
                        {provider.models.length === 1 ? "model" : "models"}
                      </span>
                      {isDecisionConnection(provider) ? (
                        <span className="shrink-0 rounded-full border border-control-accent/15 bg-control-accent/8 px-1.5 py-0.5 text-ui-10 leading-none text-control-accent">
                          {t("settings.apiKeys.decisionApi.title")}
                        </span>
                      ) : null}
                      {provider.shared ? (
                        <span className="shrink-0 rounded-full border border-border/70 px-1.5 py-0.5 text-ui-10 leading-none text-muted-foreground">
                          {provider.sharedByOwner ? "Shared by owner" : "Shared"}
                        </span>
                      ) : null}
                    </>
                  }
                  busy={mutatingProvider}
                  checking={checkingIds[provider.id] === true}
                  onEdit={() => void editProvider(provider)}
                  onCheck={() => void checkConnection(provider, { interactive: true })}
                  onDelete={() => setPendingDeleteProvider(provider)}
                  onEnabledChange={(next) => void setProviderEnabled(provider, next)}
                />
              );
            })
          )}
        </SettingsSection>
      </div>

      <div className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-col gap-3 pb-8">
        <ConnectionGallery
          registry={menuRegistry}
          connectedTypes={connectedTypes}
          loading={registryLoading}
          onPick={(type) => openAddProvider(type)}
        />
      </div>
      <AlertDialog
        open={pendingDeleteProvider !== null}
        onOpenChange={(open) => {
          if (!open) setPendingDeleteProvider(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              Delete {pendingDeleteProvider?.name ?? "provider"}?
            </AlertDialogTitle>
            <AlertDialogDescription>
              This removes the connection and its saved API key.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                const provider = pendingDeleteProvider;
                setPendingDeleteProvider(null);
                if (provider) void deleteProvider(provider.id);
              }}
            >
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}

interface ChatProvidersDialogProps extends ChatProvidersSettingsProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function ChatProvidersDialog({
  open,
  onOpenChange,
  providers,
  onProvidersChange,
}: ChatProvidersDialogProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        overlayClassName="bg-black/50"
        className="flex max-h-[90dvh] w-[96vw] flex-col gap-0 overflow-y-auto p-8 sm:max-w-none md:max-w-[calc(44rem*var(--ui-space-scale,1))]"
      >
        <DialogHeader className="sr-only">
          <DialogTitle>Model providers</DialogTitle>
          <DialogDescription>
            Use cloud providers and your own servers in chat.
          </DialogDescription>
        </DialogHeader>
        <ChatProvidersSettings
          providers={providers}
          onProvidersChange={onProvidersChange}
          onClose={() => onOpenChange(false)}
        />
      </DialogContent>
    </Dialog>
  );
}
