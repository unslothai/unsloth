// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type {
  ConnectionApiType,
  ProviderApiType,
  ProviderAuthKind,
  ProviderAuthStatus,
  ProviderConfig,
} from "./api/providers-api";
import { modelCatalogSupportsVision } from "./model-catalog.ts";
import { normalizeProviderBaseUrl } from "./provider-base-url.ts";
import { REMOTE_UNSLOTH_PROVIDER_TYPE } from "./provider-types.ts";
import {
  normalizeAutoCompactTokens,
  normalizeAutoCompactPercent,
  normalizeAutoCompactPercentByModel,
  normalizeCompactionMode,
  type ProviderCompactionMode,
} from "./utils/auto-compaction.ts";
import {
  type CustomReasoningConfig,
  normalizeCustomReasoningConfig,
} from "./custom-reasoning.ts";

export type NewModelCheckInterval = "launch" | "daily" | "weekly" | "off";

export interface ExternalProviderConfig {
  id: string;
  providerType: string;
  name: string;
  baseUrl: string;
  apiType?: ProviderApiType;
  reasoningConfig?: CustomReasoningConfig;
  requestUsage?: boolean;
  remoteToolsOnly?: boolean;
  decisionsOnly?: boolean;
  models: string[];
  availableModels?: string[];
  /** Ids typed into the manual box, kept there whether or not the endpoint lists them. */
  manualModels?: string[];
  /** The type as the backend stores it (may differ from providerType). Absent means unknown. */
  backendProviderType?: string;
  maxOutputTokens?: number;
  /** Tokens after which chats on this connection compact; unset uses 75% of the model's window. */
  autoCompactTokens?: number;
  /** Minutes this connection may wait for its first token (0 = Unlimited); unset uses the Settings limit. */
  firstTokenTimeoutMinutes?: number;
  /** Percent of the model's window; replaces autoCompactTokens. */
  autoCompactPercent?: number;
  autoCompactPercentByModel?: Record<string, number>;
  compactionMode?: ProviderCompactionMode;
  extraHeaders?: Record<string, string>;

  hasApiKey?: boolean;
  shared?: boolean;
  sharedByOwner?: boolean;

  /** Sanitized backend-owned authorization state; never contains OAuth material. */
  authKind?: ProviderAuthKind;
  authStatus?: ProviderAuthStatus;
  enablePromptCaching?: boolean;
  /** Anthropic cache_control.ttl bucket; omitted inherits the 5-minute default. */
  promptCacheTtl?: "5m" | "1h";
  isReasoningModel?: boolean;
  autoReloadModels?: boolean;
  /** Unset = daily. */
  newModelCheck?: NewModelCheckInterval;
  openaiContainerTtlMinutes?: number;
  createdAt: number;
  updatedAt: number;
}

// Gemini excluded: its caching needs a separate cachedContents POST not yet implemented.
const PROMPT_CACHING_PROVIDER_TYPES = new Set(["openai", "anthropic", "openrouter"]);

export function supportsProviderPromptCaching(
  providerType: string | null | undefined,
): boolean {
  return providerType != null && PROMPT_CACHING_PROVIDER_TYPES.has(providerType);
}

const PROMPT_CACHE_TTL_PROVIDER_TYPES = new Set(["anthropic", "openrouter"]);

export function supportsProviderPromptCacheTtl(
  providerType: string | null | undefined,
): boolean {
  return (
    providerType != null && PROMPT_CACHE_TTL_PROVIDER_TYPES.has(providerType)
  );
}

function cacheSettingsApplyToModel(
  providerType: string | null | undefined,
  modelId: string | null | undefined,
): boolean {
  return providerType !== "openrouter" || /^~?anthropic\//i.test(modelId ?? "");
}

export function promptCachingAppliesToModel(
  providerType: string | null | undefined,
  modelId: string | null | undefined,
): boolean {
  return (
    supportsProviderPromptCaching(providerType) &&
    cacheSettingsApplyToModel(providerType, modelId)
  );
}

export function promptCacheTtlAppliesToModel(
  providerType: string | null | undefined,
  modelId: string | null | undefined,
): boolean {
  return (
    supportsProviderPromptCacheTtl(providerType) &&
    cacheSettingsApplyToModel(providerType, modelId)
  );
}

const PROMPT_CACHE_TTL_VALUES = new Set<"5m" | "1h">(["5m", "1h"]);

export function isPromptCacheTtl(value: unknown): value is "5m" | "1h" {
  return typeof value === "string" && PROMPT_CACHE_TTL_VALUES.has(value as "5m" | "1h");
}

// vLLM's OpenAI-compat endpoint does not advertise reasoning per model.
const REASONING_TOGGLE_PROVIDER_TYPES = new Set(["vllm"]);

export function supportsProviderReasoningToggle(
  providerType: string | null | undefined,
): boolean {
  return (
    providerType != null && REASONING_TOGGLE_PROVIDER_TYPES.has(providerType)
  );
}

const DECISION_PROVIDER_TYPES = new Set(["typesafe", "liquid"]);

export function isDecisionConnection(
  provider: Pick<ExternalProviderConfig, "providerType" | "decisionsOnly">,
): boolean {
  return (
    provider.decisionsOnly === true ||
    DECISION_PROVIDER_TYPES.has(provider.providerType)
  );
}

/** Speech, transcription and image pickers: Claude Agent answers chat only. */
export function servesMediaRequests(
  provider: Pick<ExternalProviderConfig, "providerType" | "decisionsOnly">,
): boolean {
  return !isDecisionConnection(provider) && provider.providerType !== "claude_agent";
}

export function connectionApiFields(
  apiType: ConnectionApiType | undefined,
): Pick<ExternalProviderConfig, "apiType" | "decisionsOnly"> {
  return {
    apiType: apiType === "responses" ? "responses" : "chat_completions",
    decisionsOnly: apiType === "systemone",
  };
}

export function parseServerTime(value: string): number {
  const time = Date.parse(value);
  return Number.isFinite(time) ? time : Date.now();
}

/** What a saved connection takes from the server's row as it is, whether added, edited or synced. Models,
 *  headers, reasoning and this browser's own options differ between the three, so they stay with the caller. */
export function savedConnectionFields(row: ProviderConfig) {
  return {
    // Only the stored type decides what the backend accepts (legacy rows differ from the UI type).
    backendProviderType: row.provider_type,
    name: row.display_name,
    baseUrl: row.base_url ?? "",
    ...connectionApiFields(row.api_type),
    maxOutputTokens: row.max_output_tokens ?? undefined,
    autoCompactTokens: row.auto_compact_tokens ?? undefined,
    firstTokenTimeoutMinutes: row.first_token_timeout_minutes ?? undefined,
    autoCompactPercent: normalizeAutoCompactPercent(row.auto_compact_percent),
    autoCompactPercentByModel: normalizeAutoCompactPercentByModel(
      row.auto_compact_percent_by_model,
    ),
    compactionMode: normalizeCompactionMode(row.compaction_mode),
    requestUsage:
      row.provider_type === "custom" ? row.request_usage === true : undefined,
    remoteToolsOnly: row.remote_tools_only === true,
    hasApiKey: row.has_api_key,
    shared: row.shared === true,
    updatedAt: parseServerTime(row.updated_at),
  } satisfies Partial<ExternalProviderConfig>;
}

const NON_VISION_PROVIDER_TYPES = new Set<string>([
  "github_copilot",
  "cohere",
  "mistral",
]);
const VISION_CAPABLE_PROVIDER_TYPES = new Set<string>([
  "openai",
  "anthropic",
  "claude_agent",
  "gemini",
  "minimax",
  "openrouter",
]);

// false = text-only, true = vision, null = unknown (default-allow).
export function providerTypeSupportsVision(
  providerType: string | null | undefined,
): boolean | null {
  if (providerType == null) return null;
  if (NON_VISION_PROVIDER_TYPES.has(providerType)) return false;
  if (VISION_CAPABLE_PROVIDER_TYPES.has(providerType)) return true;
  return null;
}


export type ProviderModelCapability = {
  vision?: boolean;
  studio_tools?: boolean;
  thinking?: boolean;
  thinkingByBaseUrl?: Record<string, boolean>;
  fast?: boolean;
};

const REGISTRY_MODEL_CAPABILITIES = new Map<
  string,
  Record<string, ProviderModelCapability>
>();

const REGISTRY_MODEL_CAPABILITIES_KEY =
  "unsloth_chat_provider_model_capabilities";
let registryCapabilitiesHydrated = false;

function hydrateProviderModelCapabilities(): void {
  if (registryCapabilitiesHydrated) return;
  registryCapabilitiesHydrated = true;
  if (!canUseStorage()) return;
  try {
    const parsed = JSON.parse(
      localStorage.getItem(REGISTRY_MODEL_CAPABILITIES_KEY) ?? "{}",
    ) as Record<string, Record<string, ProviderModelCapability>>;
    for (const [providerType, capabilities] of Object.entries(parsed)) {
      if (capabilities && typeof capabilities === "object") {
        REGISTRY_MODEL_CAPABILITIES.set(providerType, capabilities);
      }
    }
  } catch {
    // Ignore invalid browser state; the backend registry will repopulate it.
  }
}

function persistProviderModelCapabilities(): void {
  if (!canUseStorage()) return;
  try {
    localStorage.setItem(
      REGISTRY_MODEL_CAPABILITIES_KEY,
      JSON.stringify(Object.fromEntries(REGISTRY_MODEL_CAPABILITIES)),
    );
  } catch {
    // Ignore storage failures; capabilities remain valid for this session.
  }
}

export function getProviderModelCapabilities(
  providerType: string,
): Record<string, ProviderModelCapability> | undefined {
  hydrateProviderModelCapabilities();
  return REGISTRY_MODEL_CAPABILITIES.get(providerType);
}

/** SGLang and Vertex save their own type, but the registry describes them as `custom` and `gemini`. */
function registryCapabilitiesFor(
  providerType: string,
): Record<string, ProviderModelCapability> | undefined {
  return (
    REGISTRY_MODEL_CAPABILITIES.get(providerType) ??
    REGISTRY_MODEL_CAPABILITIES.get(toExternalBackendProviderType(providerType))
  );
}

export function setProviderModelCapabilities(
  providerType: string,
  capabilities: Record<string, ProviderModelCapability> | undefined,
): void {
  hydrateProviderModelCapabilities();
  if (capabilities) REGISTRY_MODEL_CAPABILITIES.set(providerType, capabilities);
  else REGISTRY_MODEL_CAPABILITIES.delete(providerType);
  persistProviderModelCapabilities();
}

/** Drop capabilities for types the registry no longer lists, or stale flags latch forever. */
export function pruneProviderModelCapabilities(knownProviderTypes: Iterable<string>): void {
  hydrateProviderModelCapabilities();
  const known = new Set(knownProviderTypes);
  let removed = false;
  for (const providerType of [...REGISTRY_MODEL_CAPABILITIES.keys()]) {
    if (!known.has(providerType)) {
      REGISTRY_MODEL_CAPABILITIES.delete(providerType);
      removed = true;
    }
  }
  if (removed) persistProviderModelCapabilities();
}


export function providerModelSupportsVision(
  providerType: string | null | undefined,
  modelId: string | null | undefined,
): boolean | null {

  hydrateProviderModelCapabilities();
  if (providerType && modelId) {
    const capability = registryCapabilitiesFor(providerType)?.[modelId];
    if (typeof capability?.vision === "boolean") return capability.vision;
  }
  const catalogVision = modelCatalogSupportsVision(providerType, modelId);
  if (catalogVision != null) return catalogVision;
  return providerTypeSupportsVision(providerType);
}


// Mirrors _MIXED_CATALOG_PROVIDER_TYPES in studio/backend/routes/inference.py: vision for
// the family, unknown for a given model, so an MCP picture is not sent to one the
// registry says nothing about.
const MIXED_CATALOG_PROVIDER_TYPES = new Set([
  "huggingface",
  "openrouter",
  "qwen",
  "qwencloud",
  "zai",
  "opencode",
  "opencode_go",
  "xai",
  "nvidia",
  "vercel",
  "azure",
  "bedrock",
]);
// Mirrors _CATALOG_VISION_NAMESPACES: mixed catalogs whose model catalog answers vision per model.
const CATALOG_VISION_PROVIDER_TYPES = new Set([
  "openrouter",
  "qwencloud",
  "zai",
  "opencode",
  "opencode_go",
  "xai",
  "nvidia",
  "vercel",
  "azure",
  "bedrock",
]);

/** Same rule as the backend's _external_takes_mcp_images, so stripped images are not resent. */
export function providerModelTakesMcpImages(
  providerType: string | null | undefined,
  modelId: string | null | undefined,
  connection?: Pick<ExternalProviderConfig, "id" | "baseUrl">,
): boolean {
  if (providerTypeSupportsVision(providerType) === false) return false;
  hydrateProviderModelCapabilities();
  if (providerType && modelId) {
    const capability = registryCapabilitiesFor(providerType)?.[modelId];
    if (typeof capability?.vision === "boolean") return capability.vision;
  }
  if (providerType && MIXED_CATALOG_PROVIDER_TYPES.has(providerType)) {
    if (!CATALOG_VISION_PROVIDER_TYPES.has(providerType)) return false;
    return modelCatalogSupportsVision(providerType, modelId, connection) === true;
  }
  return true;
}

export const PROVIDER_CAPABILITY_WILDCARD = "*";

export function providerModelSupportsStudioTools(
  providerType: string | null | undefined,
  modelId: string | null | undefined,
): boolean | null {
  if (!providerType) return null;
  hydrateProviderModelCapabilities();
  const capabilities = registryCapabilitiesFor(providerType);
  if (modelId) {
    const value = capabilities?.[modelId]?.studio_tools;
    if (typeof value === "boolean") return value;
  }
  const providerDefault = capabilities?.[PROVIDER_CAPABILITY_WILDCARD]?.studio_tools;
  return typeof providerDefault === "boolean" ? providerDefault : null;
}

/** No wildcard: one Ollama host serves both kinds. `null` = never described, not a yes. */
export function providerModelSupportsThinking(
  providerType: string | null | undefined,
  modelId: string | null | undefined,
  baseUrl?: string | null,
): boolean | null {
  if (!providerType || !modelId) return null;
  hydrateProviderModelCapabilities();
  const capability = registryCapabilitiesFor(providerType)?.[modelId];
  const value =
    capability?.thinkingByBaseUrl?.[thinkingBaseUrlKey(baseUrl)] ??
    capability?.thinking;
  return typeof value === "boolean" ? value : null;
}

function thinkingBaseUrlKey(baseUrl: string | null | undefined): string {
  try {
    return normalizeProviderBaseUrl(baseUrl ?? "", { appendOpenAiVersionPath: true }) ?? "";
  } catch {
    return baseUrl?.trim().replace(/\/+$/, "") ?? "";
  }
}

export function learnCatalogModelCapabilities(
  providerType: string,
  models: readonly { id: string; capabilities?: string[] | null }[],
  baseUrl?: string | null,
): void {
  if (!providerType) return;
  const stored = getProviderModelCapabilities(providerType) ?? {};
  const merged: Record<string, ProviderModelCapability> = { ...stored };
  let learned = false;
  for (const model of models) {
    const names = model.capabilities;
    const modelId = model.id?.trim();
    if (!modelId || !Array.isArray(names)) continue;
    merged[modelId] = {
      ...stored[modelId],
      thinkingByBaseUrl: {
        ...stored[modelId]?.thinkingByBaseUrl,
        [thinkingBaseUrlKey(baseUrl)]: names.includes("thinking"),
      },
    };
    learned = true;
  }
  if (learned) setProviderModelCapabilities(providerType, merged);
}

export function externalModelSupportsStudioTools(
  checkpoint: string | null | undefined,
): boolean {
  const selection = parseExternalModelId(checkpoint);
  if (!selection) return false;
  const provider = loadExternalProviders().find(
    (candidate) => candidate.id === selection.providerId,
  );
  if (!provider) return false;
  return (
    providerModelSupportsStudioTools(provider.providerType, selection.modelId) === true
  );
}

export function externalModelTakesVideo(
  checkpoint: string | null | undefined,
): boolean {
  const selection = parseExternalModelId(checkpoint);
  if (!selection) return false;
  const provider = loadExternalProviders().find(
    (candidate) => candidate.id === selection.providerId,
  );
  if (!provider) return false;
  const providerType = provider.backendProviderType ?? provider.providerType;
  return (
    isCustomProviderType(providerType) &&
    providerType !== REMOTE_UNSLOTH_PROVIDER_TYPE &&
    !(providerType === LEGACY_CUSTOM_PROVIDER_TYPE && provider.apiType === "responses")
  );
}

export const CUSTOM_BACKEND_PROVIDER_TYPE = "openai";
export const LEGACY_CUSTOM_PROVIDER_TYPE = "custom";
export const CUSTOM_PROVIDER_DISPLAY_NAME = "Custom";
const OPENAI_CODEX_PROVIDER_TYPE = "openai_codex";
export const CLAUDE_AGENT_PROVIDER_TYPE = "claude_agent";
export const PROVIDER_MAX_OUTPUT_TOKENS_MIN = 64;
export const FIRST_TOKEN_TIMEOUT_MAX_MINUTES = 10080;

export function normalizeFirstTokenTimeoutMinutes(value: unknown): number | undefined {
  return Number.isInteger(value) &&
    (value as number) >= 0 &&
    (value as number) <= FIRST_TOKEN_TIMEOUT_MAX_MINUTES
    ? (value as number)
    : undefined;
}

export function normalizeProviderMaxOutputTokens(
  value: unknown,
): number | undefined {
  if (
    typeof value !== "number" ||
    !Number.isSafeInteger(value) ||
    value < PROVIDER_MAX_OUTPUT_TOKENS_MIN
  ) {
    return undefined;
  }
  return value;
}

/** Copy saved headers into chat state. Validation lives in extra-headers.ts, loaded with Connections. */
export function extraHeadersFromSaved(
  value: unknown,
): Record<string, string> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const headers: Record<string, string> = {};
  for (const [name, headerValue] of Object.entries(value as Record<string, unknown>)) {
    if (name && typeof headerValue === "string") headers[name] = headerValue;
  }
  return Object.keys(headers).length ? headers : undefined;
}

/** All types except ChatGPT subscriptions; both stored and UI types are checked. */
export function supportsProviderMaxOutputTokens(
  uiProviderType: string | null | undefined,
  backendProviderType: string | null | undefined,
): boolean {
  if (!uiProviderType) return false;
  return (
    uiProviderType !== OPENAI_CODEX_PROVIDER_TYPE &&
    backendProviderType !== OPENAI_CODEX_PROVIDER_TYPE &&
    uiProviderType !== "github_copilot" &&
    backendProviderType !== "github_copilot"
  );
}

// One picker entry: the plan picks the registry type, and with it the URL that decides the billing.
export const OPENCODE_PLANS = [
  { providerType: "opencode", label: "Console" },
  { providerType: "opencode_go", label: "Go" },
] as const;

export function isOpenCodeProviderType(
  providerType: string | null | undefined,
): boolean {
  return OPENCODE_PLANS.some((plan) => plan.providerType === providerType);
}

export function connectionPickerValue(providerType: string): string {
  return isOpenCodeProviderType(providerType) ? "opencode" : providerType;
}

export { REMOTE_UNSLOTH_PROVIDER_TYPE };

/** The connection whose "Never run tools on this computer" refused this message, if this account can edit it. */
export function remoteToolsRefusalConnection(
  error: string,
  providers: ExternalProviderConfig[],
): string | undefined {
  return providers.find(
    (provider) =>
      provider.remoteToolsOnly &&
      !provider.sharedByOwner &&
      error.includes(`because ${provider.name} is set to never run tools on this computer.`),
  )?.id;
}

export const CUSTOM_PROVIDER_PRESETS = [
  {
    providerType: "llama_cpp",
    displayName: "llama.cpp",
    baseUrlPlaceholder: "http://localhost:9931/v1",
    modelIdsPlaceholder: "gpt-6.3-astra\nqwen4-32b\ndeepseek-v4",
  },
  {
    providerType: "vllm",
    displayName: "vLLM",
    baseUrlPlaceholder: "https://my-vllm-server.com/v1",
    modelIdsPlaceholder: "openai/gpt-6.3-astra\nQwen/Qwen4-32B\ndeepseek-ai/DeepSeek-V4",
  },
  // An OpenAI-compatible server like any custom one; the preset only fills in its defaults.
  {
    providerType: "sglang",
    displayName: "SGLang",
    baseUrlPlaceholder: "http://localhost:30000/v1",
    modelIdsPlaceholder: "openai/gpt-6.3-astra\nQwen/Qwen4-32B\ndeepseek-ai/DeepSeek-V4",
  },
  {
    providerType: "ollama",
    displayName: "Ollama",
    baseUrlPlaceholder: "http://localhost:11434/v1",
    modelIdsPlaceholder: "gpt-oss:20b\nqwen3:14b",
  },
  {
    providerType: REMOTE_UNSLOTH_PROVIDER_TYPE,
    displayName: "Remote Unsloth",
    baseUrlPlaceholder: "https://studio.example.com/v1",
    modelIdsPlaceholder: "unsloth/Qwen3.5-9B-GGUF",
  },
  // Cloud platforms that need an endpoint and typed model IDs, so they use the same form as a custom server.
  {
    providerType: "azure",
    displayName: "Azure OpenAI",
    baseUrlPlaceholder: "https://YOUR-RESOURCE.openai.azure.com/openai/v1",
    modelIdsPlaceholder: "my-gpt-deployment",
  },
  {
    providerType: "bedrock",
    displayName: "Amazon Bedrock",
    baseUrlPlaceholder: "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1",
    modelIdsPlaceholder: "openai.gpt-oss-120b-1:0\ndeepseek.v3.2",
  },
  {
    providerType: "vertex",
    displayName: "Google Vertex AI",
    baseUrlPlaceholder: "https://aiplatform.googleapis.com/v1/publishers/google",
    modelIdsPlaceholder: "gemini-4-carbon\ngemini-3.8-flash",
  },
] as const;

/** Presets with one well-known endpoint start with it filled in; Azure's is per resource. */
const CLOUD_PRESET_DEFAULT_BASE_URLS: Record<string, string> = {
  bedrock: "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1",
  vertex: "https://aiplatform.googleapis.com/v1/publishers/google",
};
const CLOUD_PRESET_PROVIDER_TYPES = new Set(["azure", "bedrock", "vertex"]);
// Mirrors the backend's provider_probes_with_chat: nothing to list, so a check sends one short chat.
const CHAT_PROBED_PROVIDER_TYPES = new Set(["azure", "bedrock", "vertex", "perplexity"]);

/** A cloud platform using the custom-server form: its key is required, not optional. */
export function isCloudPresetProviderType(providerType: string | null | undefined): boolean {
  return providerType != null && CLOUD_PRESET_PROVIDER_TYPES.has(providerType);
}

export function customProviderDefaultBaseUrl(providerType: string | null | undefined): string {
  return (providerType && CLOUD_PRESET_DEFAULT_BASE_URLS[providerType]) || "";
}

// Where each platform's key is created; the registry rows behind these presets are hidden or shared.
const CLOUD_PRESET_API_KEY_URLS: Record<string, string> = {
  azure: "https://portal.azure.com",
  bedrock: "https://console.aws.amazon.com/bedrock/home#/api-keys/long-term/create",
  vertex: "https://console.cloud.google.com/agent-platform/studio/settings/api-keys",
};

export function customProviderApiKeyUrl(providerType: string | null | undefined): string | null {
  return (providerType && CLOUD_PRESET_API_KEY_URLS[providerType]) || null;
}

/** Vertex is the native Gemini API under another type, so it shares Gemini's thought replay and resume. */
export function isGeminiApiProviderType(providerType: string | null | undefined): boolean {
  return providerType === "gemini" || providerType === "vertex";
}

function vertexUrl(baseUrl: string | null | undefined): URL | null {
  try {
    const url = new URL(baseUrl ?? "");
    const host = url.hostname.toLowerCase();
    return host === "aiplatform.googleapis.com" || host.endsWith("-aiplatform.googleapis.com")
      ? url
      : null;
  } catch {
    return null;
  }
}

/** The backend checks every Gemini row on a Vertex host by chat, OpenAI-compatible path included. */
export function connectionCheckNeedsModel(
  providerType: string | null | undefined,
  baseUrl?: string | null,
): boolean {
  if (providerType === "gemini") return vertexUrl(baseUrl) != null;
  return providerType != null && CHAT_PROBED_PROVIDER_TYPES.has(providerType);
}

/** Native Vertex only: its /endpoints/openapi path is OpenAI-compatible Chat Completions. */
export function isVertexBaseUrl(baseUrl: string | null | undefined): boolean {
  const url = vertexUrl(baseUrl);
  return url != null && !url.pathname.toLowerCase().includes("/endpoints/openapi");
}

const CUSTOM_PROVIDER_LABELS: Record<string, string> = {
  [LEGACY_CUSTOM_PROVIDER_TYPE]: CUSTOM_PROVIDER_DISPLAY_NAME,
  ...Object.fromEntries(
    CUSTOM_PROVIDER_PRESETS.map((preset) => [
      preset.providerType,
      preset.displayName,
    ]),
  ),
};

const CUSTOM_PROVIDER_BASE_URL_PLACEHOLDERS: Record<string, string> = {
  [LEGACY_CUSTOM_PROVIDER_TYPE]: "https://my-vllm-server.com/v1",
  ...Object.fromEntries(
    CUSTOM_PROVIDER_PRESETS.map((preset) => [
      preset.providerType,
      preset.baseUrlPlaceholder,
    ]),
  ),
};

const CUSTOM_PROVIDER_MODEL_IDS_PLACEHOLDERS: Record<string, string> = {
  [LEGACY_CUSTOM_PROVIDER_TYPE]: "openai/gpt-6.3-astra\nQwen/Qwen4-32B\ndeepseek-ai/DeepSeek-V4",
  ...Object.fromEntries(
    CUSTOM_PROVIDER_PRESETS.map((preset) => [
      preset.providerType,
      preset.modelIdsPlaceholder,
    ]),
  ),
};

export function isCustomProviderType(
  providerType: string | null | undefined,
): boolean {
  if (!providerType) return false;
  return providerType in CUSTOM_PROVIDER_LABELS;
}

const REMOTE_MODEL_CATALOG_CUSTOM_PROVIDER_TYPES = new Set([
  LEGACY_CUSTOM_PROVIDER_TYPE,
  "ollama",
  "vllm",
  "sglang",
  "llama_cpp",
  REMOTE_UNSLOTH_PROVIDER_TYPE,
]);

export function supportsRemoteModelCatalog(
  providerType: string | null | undefined,
): boolean {
  return (
    providerType != null &&
    REMOTE_MODEL_CATALOG_CUSTOM_PROVIDER_TYPES.has(providerType)
  );
}

export function allowsManualModelIdsWithCatalog(
  providerType: string | null | undefined,
): boolean {
  if (!providerType) return false;
  if (providerType === "openrouter" || DECISION_PROVIDER_TYPES.has(providerType)) return true;
  return supportsRemoteModelCatalog(providerType);
}

export function customProviderDisplayName(
  providerType: string | null | undefined,
): string {
  if (!providerType) return CUSTOM_PROVIDER_DISPLAY_NAME;
  return CUSTOM_PROVIDER_LABELS[providerType] ?? providerType;
}

export function customProviderBaseUrlPlaceholder(
  providerType: string | null | undefined,
): string {
  if (!providerType) {
    return CUSTOM_PROVIDER_BASE_URL_PLACEHOLDERS[LEGACY_CUSTOM_PROVIDER_TYPE];
  }
  return (
    CUSTOM_PROVIDER_BASE_URL_PLACEHOLDERS[providerType] ??
    CUSTOM_PROVIDER_BASE_URL_PLACEHOLDERS[LEGACY_CUSTOM_PROVIDER_TYPE]
  );
}

export function customProviderModelIdsPlaceholder(
  providerType: string | null | undefined,
): string {
  if (!providerType) {
    return CUSTOM_PROVIDER_MODEL_IDS_PLACEHOLDERS[LEGACY_CUSTOM_PROVIDER_TYPE];
  }
  return (
    CUSTOM_PROVIDER_MODEL_IDS_PLACEHOLDERS[providerType] ??
    CUSTOM_PROVIDER_MODEL_IDS_PLACEHOLDERS[LEGACY_CUSTOM_PROVIDER_TYPE]
  );
}

export function toExternalBackendProviderType(providerType: string): string;
export function toExternalBackendProviderType(
  providerType: null | undefined,
): undefined;
export function toExternalBackendProviderType(
  providerType: string | null | undefined,
): string | undefined;
export function toExternalBackendProviderType(
  providerType: string | null | undefined,
): string | undefined {
  if (!providerType) return undefined;
  // vLLM /v1/responses 400s on strict-alternation templates; route it to chat completions.
  if (providerType === "vllm") return "vllm";
  if (providerType === "ollama") return "ollama";
  if (providerType === "llama_cpp") return "llama_cpp";
  if (providerType === REMOTE_UNSLOTH_PROVIDER_TYPE) return providerType;
  if (providerType === "azure" || providerType === "bedrock") return providerType;
  // A plain OpenAI-compatible server: "openai" would send it to /v1/responses.
  if (providerType === "sglang") return LEGACY_CUSTOM_PROVIDER_TYPE;
  // Vertex speaks the native Gemini API at another host.
  if (providerType === "vertex") return "gemini";
  if (providerType === LEGACY_CUSTOM_PROVIDER_TYPE) {
    return LEGACY_CUSTOM_PROVIDER_TYPE;
  }
  return isCustomProviderType(providerType)
    ? CUSTOM_BACKEND_PROVIDER_TYPE
    : providerType;
}

export const EXTERNAL_PROVIDERS_KEY = "unsloth_chat_external_providers";
const EXTERNAL_PROVIDER_KEYS_KEY = "unsloth_chat_external_provider_keys";
export const CONNECTIONS_ENABLED_KEY = "unsloth_chat_connections_enabled";
const EXTERNAL_MODEL_PREFIX = "external::";

function canUseStorage(): boolean {
  return typeof window !== "undefined";
}

export function isExternalModelId(
  value: string | null | undefined,
): value is string {
  return typeof value === "string" && value.startsWith(EXTERNAL_MODEL_PREFIX);
}

export function buildExternalModelId(providerId: string, modelId: string): string {
  return `${EXTERNAL_MODEL_PREFIX}${providerId}::${encodeURIComponent(modelId)}`;
}

export function parseExternalModelId(
  value: string | null | undefined,
): { providerId: string; modelId: string } | null {
  if (!isExternalModelId(value)) return null;
  const payload = value.slice(EXTERNAL_MODEL_PREFIX.length);
  const separator = payload.indexOf("::");
  if (separator < 0) return null;
  const providerId = payload.slice(0, separator);
  const encodedModelId = payload.slice(separator + 2);
  if (!providerId || !encodedModelId) return null;
  try {
    return { providerId, modelId: decodeURIComponent(encodedModelId) };
  } catch {
    return null;
  }
}

function isExternalProviderConfig(value: unknown): value is ExternalProviderConfig {
  if (!value || typeof value !== "object") return false;
  const maybe = value as Partial<ExternalProviderConfig>;
  return (
    typeof maybe.id === "string" &&
    typeof maybe.providerType === "string" &&
    typeof maybe.name === "string" &&
    typeof maybe.baseUrl === "string" &&
    Array.isArray(maybe.models)
  );
}

function mapLegacyPresetToProviderType(presetId: string): string {
  if (presetId === "google") return "gemini";
  return presetId;
}

function normalizeProvider(raw: ExternalProviderConfig): ExternalProviderConfig {
  const providerType = raw.providerType.trim();
  return {
    ...raw,
    providerType,
    name: raw.name.trim(),
    baseUrl: raw.baseUrl.trim(),
    apiType: raw.apiType === "responses" ? "responses" : "chat_completions",
    reasoningConfig:
      providerType === "custom" &&
      (raw.backendProviderType === undefined || raw.backendProviderType === "custom") &&
      raw.apiType !== "responses" && raw.decisionsOnly !== true
        ? normalizeCustomReasoningConfig(raw.reasoningConfig)
        : undefined,
    requestUsage: providerType === "custom" ? raw.requestUsage === true : undefined,
    remoteToolsOnly:
      providerType === REMOTE_UNSLOTH_PROVIDER_TYPE ? raw.remoteToolsOnly === true : undefined,
    models: raw.models
      .map((model) => model.trim())
      .filter((model) => model.length > 0),
    availableModels: (raw.availableModels ?? [])
      .map((model) => model.trim())
      .filter((model) => model.length > 0),
    manualModels: Array.isArray(raw.manualModels)
      ? raw.manualModels.filter((model): model is string => typeof model === "string")
      : undefined,
    backendProviderType:
      typeof raw.backendProviderType === "string" &&
      raw.backendProviderType.trim().length > 0
        ? raw.backendProviderType.trim()
        : undefined,
    maxOutputTokens: normalizeProviderMaxOutputTokens(raw.maxOutputTokens),
    autoCompactTokens: normalizeAutoCompactTokens(raw.autoCompactTokens),
    firstTokenTimeoutMinutes: normalizeFirstTokenTimeoutMinutes(raw.firstTokenTimeoutMinutes),
    autoCompactPercent: normalizeAutoCompactPercent(raw.autoCompactPercent),
    autoCompactPercentByModel: normalizeAutoCompactPercentByModel(
      raw.autoCompactPercentByModel,
    ),
    compactionMode: normalizeCompactionMode(raw.compactionMode),
    extraHeaders: extraHeadersFromSaved(raw.extraHeaders),
    enablePromptCaching: supportsProviderPromptCaching(providerType)
      ? raw.enablePromptCaching !== false
      : undefined,
    promptCacheTtl:
      supportsProviderPromptCacheTtl(providerType) &&
      isPromptCacheTtl(raw.promptCacheTtl)
        ? raw.promptCacheTtl
        : undefined,
    isReasoningModel: supportsProviderReasoningToggle(providerType)
      ? raw.isReasoningModel === true
      : undefined,
    autoReloadModels:
      providerType === "llama_cpp" ? raw.autoReloadModels === true : undefined,
    newModelCheck: isNewModelCheckInterval(raw.newModelCheck) ? raw.newModelCheck : undefined,
    openaiContainerTtlMinutes:
      providerType === "openai" &&
      typeof raw.openaiContainerTtlMinutes === "number" &&
      raw.openaiContainerTtlMinutes >= 1
        ? Math.min(raw.openaiContainerTtlMinutes, 20)
        : undefined,
  };
}

function isCompleteProvider(provider: ExternalProviderConfig): boolean {
  if (!provider.id || !provider.name || !provider.providerType) return false;
  return true;
}

type LegacyProviderConfig = {
  id?: unknown;
  presetId?: unknown;
  name?: unknown;
  baseUrl?: unknown;
  models?: unknown;
  createdAt?: unknown;
  updatedAt?: unknown;
};

function fromUnknownProvider(value: unknown): ExternalProviderConfig | null {
  if (!value || typeof value !== "object") return null;
  if (isExternalProviderConfig(value)) {
    return value;
  }
  const legacy = value as LegacyProviderConfig;
  const id = typeof legacy.id === "string" ? legacy.id : "";
  const presetId = typeof legacy.presetId === "string" ? legacy.presetId : "";
  if (!id || !presetId || presetId === "custom") return null;
  const providerType = mapLegacyPresetToProviderType(presetId);
  if (!providerType) return null;
  return {
    id,
    providerType,
    name: typeof legacy.name === "string" ? legacy.name : providerType,
    baseUrl: typeof legacy.baseUrl === "string" ? legacy.baseUrl : "",
    models: Array.isArray(legacy.models)
      ? legacy.models.filter((item): item is string => typeof item === "string")
      : [],
    createdAt: typeof legacy.createdAt === "number" ? legacy.createdAt : Date.now(),
    updatedAt: typeof legacy.updatedAt === "number" ? legacy.updatedAt : Date.now(),
  };
}

export function loadConnectionsEnabled(): boolean {
  if (!canUseStorage()) return true;
  try {
    const raw = localStorage.getItem(CONNECTIONS_ENABLED_KEY);
    if (raw == null) return true;
    return raw === "true";
  } catch {
    return true;
  }
}

export function saveConnectionsEnabled(enabled: boolean): void {
  if (!canUseStorage()) return;
  try {
    localStorage.setItem(CONNECTIONS_ENABLED_KEY, enabled ? "true" : "false");
  } catch {
    // ignore
  }
}

const NEW_CONNECTION_PREFIX = "new:";

/** A Settings > Model providers request that opens the add form, preset to `providerType` when given. */
export function newConnectionRequest(providerType?: string | null): string {
  return `${NEW_CONNECTION_PREFIX}${providerType ?? ""}`;
}

/** The provider type a `newConnectionRequest` asks for: "" for any, null when it is not one. */
export function newConnectionRequestType(request: string): string | null {
  return request.startsWith(NEW_CONNECTION_PREFIX)
    ? request.slice(NEW_CONNECTION_PREFIX.length)
    : null;
}

const NEW_MODEL_CHECKS_AT_KEY = "unsloth_chat_connections_new_model_checked_at";

export const NEW_MODEL_CHECK_INTERVALS: readonly NewModelCheckInterval[] = [
  "launch",
  "daily",
  "weekly",
  "off",
];

export function isNewModelCheckInterval(value: unknown): value is NewModelCheckInterval {
  return NEW_MODEL_CHECK_INTERVALS.some((interval) => interval === value);
}

export function newModelCheckOf(provider: { newModelCheck?: NewModelCheckInterval }) {
  return provider.newModelCheck ?? "daily";
}

/** Persisted so "weekly" survives restarts. */
export function loadNewModelChecksAt(): Record<string, number> {
  if (!canUseStorage()) return {};
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(NEW_MODEL_CHECKS_AT_KEY) ?? "{}");
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    return Object.fromEntries(
      Object.entries(parsed).filter(
        (entry): entry is [string, number] => typeof entry[1] === "number",
      ),
    );
  } catch {
    return {};
  }
}

export function saveNewModelCheckAt(providerId: string, at: number): void {
  if (!canUseStorage()) return;
  try {
    localStorage.setItem(
      NEW_MODEL_CHECKS_AT_KEY,
      JSON.stringify({ ...loadNewModelChecksAt(), [providerId]: at }),
    );
  } catch {
    // ignore
  }
}

// Switched-off rows, kept so their browser-only options survive a reload while they are off.
export const DISABLED_EXTERNAL_PROVIDERS_KEY = "unsloth_chat_external_providers_disabled";

export function loadExternalProviders(
  key: string = EXTERNAL_PROVIDERS_KEY,
): ExternalProviderConfig[] {
  if (!canUseStorage()) return [];
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .map(fromUnknownProvider)
      .filter((provider): provider is ExternalProviderConfig => provider !== null)
      .map(normalizeProvider)
      .filter(isCompleteProvider);
  } catch {
    return [];
  }
}



function loadRawKeyMap(): Record<string, string> {
  if (!canUseStorage()) return {};
  try {
    const raw = localStorage.getItem(EXTERNAL_PROVIDER_KEYS_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    const out: Record<string, string> = {};
    for (const [providerId, value] of Object.entries(parsed)) {
      if (typeof providerId === "string" && typeof value === "string") {
        out[providerId] = value;
      }
    }
    return out;
  } catch {
    return {};
  }
}

function saveRawKeyMap(map: Record<string, string>): void {
  if (!canUseStorage()) return;
  try {
    localStorage.setItem(EXTERNAL_PROVIDER_KEYS_KEY, JSON.stringify(map));
  } catch {
    // ignore
  }
}

export function saveExternalProviders(
  providers: ExternalProviderConfig[],
  key: string = EXTERNAL_PROVIDERS_KEY,
): void {
  if (!canUseStorage()) return;
  try {
    localStorage.setItem(key, JSON.stringify(providers));
    // Keep unmatched legacy keys until the backend confirms the exact key was stored.
  } catch {
    // ignore
  }
}

export function getExternalProviderApiKey(
  providerId: string,
): string {

  const keys = loadRawKeyMap();
  return keys[providerId] ?? "";
}

export function pruneExternalProviderApiKeys(providerIds: Iterable<string>): void {
  if (!canUseStorage()) return;
  const retainedIds = new Set(providerIds);
  try {
    const keys = loadRawKeyMap();
    let changed = false;
    for (const providerId of Object.keys(keys)) {
      if (retainedIds.has(providerId)) continue;
      delete keys[providerId];
      changed = true;
    }
    if (changed) saveRawKeyMap(keys);
  } catch {
    // Keep legacy data untouched when storage is unavailable.
  }
}



export function removeExternalProviderApiKey(
  providerId: string,
  expectedApiKey?: string,
): void {
  if (!canUseStorage()) return;
  try {
    const keys = loadRawKeyMap();

    if (expectedApiKey !== undefined && keys[providerId] !== expectedApiKey) return;
    delete keys[providerId];
    saveRawKeyMap(keys);
  } catch {
    // ignore
  }
}
