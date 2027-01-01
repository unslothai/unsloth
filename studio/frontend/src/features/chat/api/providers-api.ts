// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type forge from "node-forge";
import { authFetch } from "@/features/auth/api";
import { formatApiErrorBody, readFastApiError } from "@/lib/format-fastapi-error";
import type { ModelCatalogSnapshotEntry } from "../model-catalog-snapshot";
import type { CustomReasoningConfig } from "../custom-reasoning";
import type { ServerModels } from "../server-models";
import type { ProviderCompactionMode } from "../utils/auto-compaction";


export type ProviderAuthKind = "api_key" | "chatgpt_oauth" | "github_oauth";
export type ProviderAuthStatus =
  | "disconnected"
  | "connected"
  | "reauthorization_required";

export interface ProviderRegistryEntry {
  provider_type: string;
  display_name: string;
  base_url: string;
  default_models: string[];

  model_capabilities?: Record<string, { vision?: boolean; studio_tools?: boolean }>;
  supports_streaming: boolean;
  supports_vision: boolean;
  supports_tool_calling: boolean;
  supports_studio_tools?: boolean;
  /** Shown via a custom preset, not the dropdown. */
  hidden?: boolean;
  /** curated: huge catalog, so UI uses only defaults and manual IDs. */
  model_list_mode?: "remote" | "curated";

  auth_kind?: ProviderAuthKind;
  api_key_url?: string | null;
  base_url_editable?: boolean;
  model_ids_editable?: boolean;
  /** Listed while Claude Agent is off, so the owner can enable it. */
  // biome-ignore lint/style/useNamingConvention: API schema
  available_but_off?: boolean;
}

export type ProviderApiType = "chat_completions" | "responses";
export type ConnectionApiType = ProviderApiType | "systemone";

export interface ProviderConfig {
  api_type?: ConnectionApiType;
  id: string;
  provider_type: string;
  display_name: string;
  base_url: string;
  is_enabled: boolean;

  has_api_key: boolean;

  auth_kind?: ProviderAuthKind;
  auth_status?: ProviderAuthStatus;
  models?: string[];
  available_models?: string[];
  manual_models?: string[];
  max_output_tokens?: number | null;
  auto_compact_tokens?: number | null;
  first_token_timeout_minutes?: number | null;
  auto_compact_percent?: number | null;
  auto_compact_percent_by_model?: Record<string, number>;
  compaction_mode?: ProviderCompactionMode | null;
  reasoning_config?: CustomReasoningConfig | null;
  extra_headers?: Record<string, string>;
  shared?: boolean;
  request_usage?: boolean;
  remote_tools_only?: boolean;
  hold_mcp_tools?: boolean;
  shared_by_owner?: boolean;
  created_at: string;
  updated_at: string;
}

export interface ProviderModelInfo {
  id: string;
  display_name: string;
  context_length?: number | null;
  owned_by?: string | null;
  /** Only the ChatGPT plan catalog reports this. */
  vision?: boolean | null;
  fast?: boolean;
  /** Only Ollama's /api/tags reports these; absent is not the same as none. */
  capabilities?: string[] | null;
}

export interface ProviderModelReasoningInfo {
  supported_efforts?: string[] | null;
  mandatory?: boolean | null;
  default_effort?: string | null;
  default_enabled?: boolean | null;
  preserve_thinking_default?: boolean | null;
  supports_preserve_thinking?: boolean | null;
}

export interface CustomEngineInfo {
  engine: string | null;
  style: string | null;
  reasoning: boolean;
}

export interface ProviderModelCapabilityInfo {
  id: string;
  input_modalities?: string[] | null;
  reasoning?: ProviderModelReasoningInfo | null;
  max_output_tokens?: number | null;
  supported_parameters?: string[] | null;
}

export interface ModelCatalogResponse {
  fetched_at: number;
  providers: Record<string, Record<string, ModelCatalogSnapshotEntry>>;
}

export type ProviderTestErrorKind =
  | "auth"
  | "billing"
  | "rate_limit"
  | "not_found"
  | "unreachable"
  | "timeout"
  | "invalid_url"
  | "other";

export interface ProviderTestResult {
  success: boolean;
  message: string;
  models_count?: number | null;
  error_kind?: ProviderTestErrorKind | null;
}

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(formatApiErrorBody(body) ?? `Request failed (${response.status})`);
  }
  return body as T;
}

export function isProviderKeyRotationError(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  const normalized = error.message.toLowerCase();
  return (
    normalized.includes("public key may have changed") ||
    normalized.includes("server key may have changed")
  );
}

// node-forge loads with the first key encryption, not with the app.
function loadForge(): Promise<typeof forge> {
  return import("node-forge").then((module) => module.default);
}

let cachedPublicKeyPem: string | null = null;
let cachedForgeKey: forge.pki.rsa.PublicKey | null = null;

export function clearProviderPublicKeyCache(): void {
  cachedPublicKeyPem = null;
  cachedForgeKey = null;
}

async function importProviderPublicKey(
  forceRefresh = false,
): Promise<forge.pki.rsa.PublicKey> {
  if (!forceRefresh && cachedForgeKey) {
    return cachedForgeKey;
  }
  const response = await authFetch("/api/providers/public-key");
  const body = await parseJsonOrThrow<{ public_key: string }>(response);
  const publicKeyPem = body.public_key?.trim();
  if (!publicKeyPem) {
    throw new Error("Provider public key is missing.");
  }
  if (!forceRefresh && cachedPublicKeyPem === publicKeyPem && cachedForgeKey) {
    return cachedForgeKey;
  }
  const { pki } = await loadForge();
  const forgeKey = pki.publicKeyFromPem(publicKeyPem);
  cachedPublicKeyPem = publicKeyPem;
  cachedForgeKey = forgeKey;
  return forgeKey;
}

const ENVELOPE_VERSION = "v1";
const ENVELOPE_AAD = "unsloth-studio-provider-key-v1";
const AES_KEY_BYTES = 32;
const NONCE_BYTES = 12;

function randomBinaryString(byteLength: number): string {
  const bytes = new Uint8Array(byteLength);
  crypto.getRandomValues(bytes);
  return String.fromCharCode(...bytes);
}

/** RSA-OAEP wraps only the content key; wrapping the API key caps it at 190 bytes. */
export async function encryptProviderApiKey(
  plaintextApiKey: string,
  forceRefresh = false,
): Promise<string> {
  const key = await importProviderPublicKey(forceRefresh);
  const forge = await loadForge();
  const aesKey = randomBinaryString(AES_KEY_BYTES);
  const nonce = randomBinaryString(NONCE_BYTES);

  const cipher = forge.cipher.createCipher("AES-GCM", aesKey);
  cipher.start({ iv: nonce, additionalData: ENVELOPE_AAD, tagLength: 128 });
  // Without encodeUtf8, forge keeps only the low byte of non-ASCII characters.
  cipher.update(forge.util.createBuffer(forge.util.encodeUtf8(plaintextApiKey)));
  if (!cipher.finish()) {
    throw new Error("Failed to encrypt API key.");
  }

  const wrappedKey = key.encrypt(aesKey, "RSA-OAEP", {
    md: forge.md.sha256.create(),
    mgf1: { md: forge.md.sha256.create() },
  });
  return [
    ENVELOPE_VERSION,
    forge.util.encode64(wrappedKey),
    forge.util.encode64(nonce),
    forge.util.encode64(cipher.output.getBytes() + cipher.mode.tag.getBytes()),
  ].join(".");
}

let registryRequest: Promise<ProviderRegistryEntry[]> | null = null;

export async function listProviderRegistry(): Promise<ProviderRegistryEntry[]> {
  registryRequest ??= (async () => {
    // Older backends ignore include_hidden; studio-tools support stays unknown.
    const response = await authFetch(
      "/api/providers/registry?include_hidden=true&include_oauth=true",
    );
    return parseJsonOrThrow<ProviderRegistryEntry[]>(response);
  })().finally(() => {
    registryRequest = null;
  });
  return registryRequest;
}

export async function listProviderConfigs(): Promise<ProviderConfig[]> {
  const response = await authFetch("/api/providers/");
  return parseJsonOrThrow<ProviderConfig[]>(response);
}

export async function createProviderConfig(payload: {
  providerType: string;
  displayName: string;
  baseUrl?: string | null;
  apiType?: ConnectionApiType;
  models?: string[];
  availableModels?: string[];
  manualModels?: string[];
  maxOutputTokens?: number | null;
  autoCompactTokens?: number | null;
  firstTokenTimeoutMinutes?: number | null;
  autoCompactPercent?: number | null;
  autoCompactPercentByModel?: Record<string, number>;
  compactionMode?: ProviderCompactionMode | null;
  reasoningConfig?: CustomReasoningConfig | null;
  extraHeaders?: Record<string, string>;
  shared?: boolean;
  requestUsage?: boolean;
  remoteToolsOnly?: boolean;
  holdMcpTools?: boolean;
  apiKey?: string;
}): Promise<ProviderConfig> {
  return withApiKeyEncryptionRetry(payload.apiKey ?? "", async (encryptedApiKey) => {
    const response = await authFetch("/api/providers/", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider_type: payload.providerType,
        display_name: payload.displayName,
        base_url: payload.baseUrl ?? null,
        ...(payload.apiType === undefined ? {} : { api_type: payload.apiType }),
        models: payload.models ?? [],
        available_models: payload.availableModels ?? [],
        ...(payload.manualModels === undefined
          ? {}
          : { manual_models: payload.manualModels }),
        ...(payload.maxOutputTokens === undefined
          ? {}
          : { max_output_tokens: payload.maxOutputTokens }),
        ...(payload.autoCompactTokens === undefined
          ? {}
          : { auto_compact_tokens: payload.autoCompactTokens }),
        ...(payload.firstTokenTimeoutMinutes === undefined
          ? {}
          : { first_token_timeout_minutes: payload.firstTokenTimeoutMinutes }),
        ...(payload.autoCompactPercent === undefined
          ? {}
          : { auto_compact_percent: payload.autoCompactPercent }),
        ...(payload.autoCompactPercentByModel === undefined
          ? {}
          : { auto_compact_percent_by_model: payload.autoCompactPercentByModel }),
        ...(payload.compactionMode === undefined
          ? {}
          : { compaction_mode: payload.compactionMode }),
        ...(payload.reasoningConfig === undefined
          ? {}
          : { reasoning_config: payload.reasoningConfig }),
        ...(payload.extraHeaders === undefined
          ? {}
          : { extra_headers: payload.extraHeaders }),
        ...(payload.shared === undefined ? {} : { shared: payload.shared }),
        ...(payload.requestUsage === undefined
          ? {}
          : { request_usage: payload.requestUsage }),
        ...(payload.remoteToolsOnly === undefined
          ? {}
          : { remote_tools_only: payload.remoteToolsOnly }),
        ...(payload.holdMcpTools === undefined
          ? {}
          : { hold_mcp_tools: payload.holdMcpTools }),
        encrypted_api_key: encryptedApiKey,
      }),
    });
    return parseJsonOrThrow<ProviderConfig>(response);
  });
}

export async function deleteProviderConfig(providerId: string): Promise<void> {
  const response = await authFetch(`/api/providers/${providerId}`, {
    method: "DELETE",
  });
  if (response.status === 404) {
    return;
  }
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
}

export async function updateProviderConfig(
  providerId: string,
  payload: {
    displayName?: string;
    baseUrl?: string | null;
    apiType?: ConnectionApiType;
    isEnabled?: boolean;
    models?: string[];
    availableModels?: string[];
    manualModels?: string[];
    maxOutputTokens?: number | null;
    autoCompactTokens?: number | null;
    firstTokenTimeoutMinutes?: number | null;
    autoCompactPercent?: number | null;
    autoCompactPercentByModel?: Record<string, number>;
    compactionMode?: ProviderCompactionMode | null;
    reasoningConfig?: CustomReasoningConfig | null;
    extraHeaders?: Record<string, string>;
    shared?: boolean;
    requestUsage?: boolean;
    remoteToolsOnly?: boolean;
    holdMcpTools?: boolean;
    apiKey?: string;
    clearApiKey?: boolean;
  },
): Promise<ProviderConfig> {
  return withApiKeyEncryptionRetry(payload.apiKey ?? "", async (encryptedApiKey) => {
    const response = await authFetch(`/api/providers/${providerId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...(payload.displayName === undefined ? {} : { display_name: payload.displayName }),
        ...(payload.baseUrl === undefined ? {} : { base_url: payload.baseUrl }),
        ...(payload.apiType === undefined ? {} : { api_type: payload.apiType }),
        ...(payload.isEnabled === undefined ? {} : { is_enabled: payload.isEnabled }),
        ...(payload.models === undefined ? {} : { models: payload.models }),
        ...(payload.availableModels === undefined
          ? {}
          : { available_models: payload.availableModels }),
        ...(payload.manualModels === undefined
          ? {}
          : { manual_models: payload.manualModels }),
        ...(payload.maxOutputTokens === undefined
          ? {}
          : { max_output_tokens: payload.maxOutputTokens }),
        ...(payload.autoCompactTokens === undefined
          ? {}
          : { auto_compact_tokens: payload.autoCompactTokens }),
        ...(payload.firstTokenTimeoutMinutes === undefined
          ? {}
          : { first_token_timeout_minutes: payload.firstTokenTimeoutMinutes }),
        ...(payload.autoCompactPercent === undefined
          ? {}
          : { auto_compact_percent: payload.autoCompactPercent }),
        ...(payload.autoCompactPercentByModel === undefined
          ? {}
          : { auto_compact_percent_by_model: payload.autoCompactPercentByModel }),
        ...(payload.compactionMode === undefined
          ? {}
          : { compaction_mode: payload.compactionMode }),
        ...(payload.reasoningConfig === undefined
          ? {}
          : { reasoning_config: payload.reasoningConfig }),
        ...(payload.extraHeaders === undefined
          ? {}
          : { extra_headers: payload.extraHeaders }),
        ...(payload.shared === undefined ? {} : { shared: payload.shared }),
        ...(payload.requestUsage === undefined
          ? {}
          : { request_usage: payload.requestUsage }),
        ...(payload.remoteToolsOnly === undefined
          ? {}
          : { remote_tools_only: payload.remoteToolsOnly }),
        ...(payload.holdMcpTools === undefined
          ? {}
          : { hold_mcp_tools: payload.holdMcpTools }),
        ...(payload.apiKey === undefined ? {} : { encrypted_api_key: encryptedApiKey }),
        ...(payload.clearApiKey === undefined ? {} : { clear_api_key: payload.clearApiKey }),
      }),
    });
    return parseJsonOrThrow<ProviderConfig>(response);
  });
}

export async function migrateProviderApiKey(
  providerId: string,
  apiKey: string,
): Promise<ProviderConfig> {
  return withApiKeyEncryptionRetry(apiKey, async (encryptedApiKey) => {
    const response = await authFetch(`/api/providers/${providerId}/api-key/migrate`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ encrypted_api_key: encryptedApiKey }),
    });
    return parseJsonOrThrow<ProviderConfig>(response);
  });
}


async function withApiKeyEncryptionRetry<T>(
  plaintextApiKey: string,
  call: (encryptedApiKey: string | null) => Promise<T>,
): Promise<T> {
  if (!plaintextApiKey) {
    return await call(null);
  }
  try {
    const encrypted = await encryptProviderApiKey(plaintextApiKey, false);
    return await call(encrypted);
  } catch (error) {
    if (!isProviderKeyRotationError(error)) {
      throw error;
    }
    clearProviderPublicKeyCache();
    const encrypted = await encryptProviderApiKey(plaintextApiKey, true);
    return await call(encrypted);
  }
}

export async function testProviderConnection(payload: {
  providerType: string;

  providerId?: string | null;
  apiKey: string;
  baseUrl?: string | null;
  apiType?: ConnectionApiType;
  extraHeaders?: Record<string, string>;
  modelId?: string | null;
}): Promise<ProviderTestResult> {
  return withApiKeyEncryptionRetry(payload.apiKey, async (encryptedApiKey) => {
    const response = await authFetch("/api/providers/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider_type: payload.providerType,

        provider_id: payload.providerId ?? null,
        encrypted_api_key: encryptedApiKey,
        base_url: payload.baseUrl ?? null,
        ...(payload.apiType === undefined ? {} : { api_type: payload.apiType }),
        ...(payload.extraHeaders === undefined
          ? {}
          : { extra_headers: payload.extraHeaders }),
        model_id: payload.modelId ?? null,
      }),
    });
    return parseJsonOrThrow<ProviderTestResult>(response);
  });
}

export interface ClaudeAgentModel {
  id: string;
  // biome-ignore lint/style/useNamingConvention: API schema
  display_name?: string | null;
  alias?: boolean;
  efforts?: string[];
  // biome-ignore lint/style/useNamingConvention: API schema
  thinking_off?: boolean;
  // biome-ignore lint/style/useNamingConvention: API schema
  context_window?: number | null;
}

export interface ClaudeAgentStatus {
  ready: boolean;
  version: string | null;
  account: string | null;
  models: Array<ClaudeAgentModel | string>;
  message: string | null;
  problem?: "sdk_missing" | "cli_missing" | "signed_out" | "failed" | null;
  // biome-ignore lint/style/useNamingConvention: API schema
  sdk_missing?: boolean;
  // biome-ignore lint/style/useNamingConvention: API schema
  host_os?: "windows" | "unix";
}

export async function getClaudeAgentStatus(): Promise<ClaudeAgentStatus> {
  const response = await authFetch("/api/providers/claude-agent/status");
  return parseJsonOrThrow<ClaudeAgentStatus>(response);
}

export async function installClaudeAgentSdk(): Promise<ClaudeAgentStatus> {
  const response = await authFetch("/api/providers/claude-agent/install-sdk", {
    method: "POST",
  });
  return parseJsonOrThrow<ClaudeAgentStatus>(response);
}

export async function listProviderModels(payload: {
  providerType: string;

  providerId?: string | null;
  apiKey: string;
  baseUrl?: string | null;
  apiType?: ConnectionApiType;
  extraHeaders?: Record<string, string>;
}): Promise<ProviderModelInfo[]> {
  return withApiKeyEncryptionRetry(payload.apiKey, async (encryptedApiKey) => {
    const response = await authFetch("/api/providers/models", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider_type: payload.providerType,

        provider_id: payload.providerId ?? null,
        encrypted_api_key: encryptedApiKey,
        base_url: payload.baseUrl ?? null,
        ...(payload.apiType === undefined ? {} : { api_type: payload.apiType }),
        ...(payload.extraHeaders === undefined
          ? {}
          : { extra_headers: payload.extraHeaders }),
      }),
    });
    return parseJsonOrThrow<ProviderModelInfo[]>(response);
  });
}

export async function fetchModelCatalog(): Promise<ModelCatalogResponse> {
  const response = await authFetch("/api/providers/model-catalog");
  return parseJsonOrThrow<ModelCatalogResponse>(response);
}

export async function listProviderModelCapabilities(payload: {
  providerType: string;
  providerId?: string | null;
  apiKey: string;
  baseUrl?: string | null;
  apiType?: ProviderApiType;
}): Promise<ProviderModelCapabilityInfo[]> {
  return withApiKeyEncryptionRetry(payload.apiKey, async (encryptedApiKey) => {
    const response = await authFetch("/api/providers/model-capabilities", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider_type: payload.providerType,
        provider_id: payload.providerId ?? null,
        encrypted_api_key: encryptedApiKey,
        base_url: payload.baseUrl ?? null,
        ...(payload.apiType === undefined ? {} : { api_type: payload.apiType }),
      }),
    });
    return parseJsonOrThrow<ProviderModelCapabilityInfo[]>(response);
  });
}

export async function detectCustomEngine(payload: {
  providerId?: string | null;
  apiKey: string;
  baseUrl: string | null;
  extraHeaders?: Record<string, string>;
}): Promise<CustomEngineInfo> {
  return withApiKeyEncryptionRetry(payload.apiKey, async (encryptedApiKey) => {
    const response = await authFetch("/api/providers/custom-engine", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider_type: "custom",
        provider_id: payload.providerId ?? null,
        encrypted_api_key: encryptedApiKey,
        base_url: payload.baseUrl,
        api_type: "chat_completions",
        ...(payload.extraHeaders ? { extra_headers: payload.extraHeaders } : {}),
      }),
    });
    return parseJsonOrThrow<CustomEngineInfo>(response);
  });
}


export async function listServerModels(
  providerId: string,
): Promise<ServerModels> {
  const response = await authFetch(
    `/api/providers/${encodeURIComponent(providerId)}/server-models`,
  );
  return parseJsonOrThrow<ServerModels>(response);
}

export async function changeServerModel(
  providerId: string,
  action: "load" | "unload",
  model: string,
): Promise<ServerModels> {
  const response = await authFetch(
    `/api/providers/${encodeURIComponent(providerId)}/server-models/${action}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    },
  );
  return parseJsonOrThrow<ServerModels>(response);
}

export interface CodexUsageWindow {
  used_percent: number;
  seconds: number | null;
  reset_at: number | null;
}

export async function fetchCodexUsage(providerId: string): Promise<CodexUsageWindow[]> {
  const response = await authFetch(`/api/providers/${providerId}/codex/usage`);
  return (await parseJsonOrThrow<{ windows: CodexUsageWindow[] }>(response)).windows;
}

export interface CodexSubscriptionModels {
  models: ProviderModelInfo[];
  /** Every model the plan returned, offered or not; others are unreachable for this account. */
  known?: ProviderModelInfo[];
  /** reauthorization_required means reconnect; its curated list is not the plan's catalog. */
  source: "subscription" | "curated" | "reauthorization_required";
}

export async function fetchCodexSubscriptionModels(
  providerId: string,
  options?: { refresh?: boolean },
): Promise<CodexSubscriptionModels> {
  const query = options?.refresh ? "?refresh=true" : "";
  const response = await authFetch(`/api/providers/${providerId}/codex/models${query}`);
  return parseJsonOrThrow<CodexSubscriptionModels>(response);
}


export interface CodexOAuthFlow {
  flow_id: string;
  method: "browser" | "device";
  status: "pending" | "connected" | "error" | "cancelled";
  expires_at: number;
  authorization_url?: string | null;
  verification_url?: string | null;
  user_code?: string | null;
  message?: string | null;
}

export async function startCodexOAuth(
  providerId: string,
  method: "browser" | "device",
): Promise<CodexOAuthFlow> {
  const response = await authFetch(`/api/providers/${providerId}/oauth/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ method }),
  });
  return parseJsonOrThrow<CodexOAuthFlow>(response);
}

export async function getCodexOAuthFlow(providerId: string, flowId: string): Promise<CodexOAuthFlow> {
  const response = await authFetch(`/api/providers/${providerId}/oauth/flows/${flowId}`);
  return parseJsonOrThrow<CodexOAuthFlow>(response);
}

export async function completeCodexOAuth(
  providerId: string,
  flowId: string,
  callbackUrl: string,
): Promise<CodexOAuthFlow> {
  const response = await authFetch(`/api/providers/${providerId}/oauth/flows/${flowId}/complete`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ callback_url: callbackUrl }),
  });
  return parseJsonOrThrow<CodexOAuthFlow>(response);
}

export async function cancelCodexOAuthFlow(
  providerId: string,
  flowId: string,
): Promise<void> {
  const response = await authFetch(
    `/api/providers/${providerId}/oauth/flows/${flowId}`,
    { method: "DELETE" },
  );
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
}



export async function disconnectCodexOAuth(providerId: string): Promise<void> {
  const response = await authFetch(`/api/providers/${providerId}/oauth`, { method: "DELETE" });
  if (!response.ok) {
    throw new Error(await readFastApiError(response));
  }
}


export interface GitHubCopilotFlow {
  flow_id: string;
  user_code: string;
  verification_uri: string;
  expires_in: number;
  interval: number;
}

export async function startGitHubCopilot(providerId: string | null): Promise<GitHubCopilotFlow> {
  return parseJsonOrThrow(await authFetch(`/api/providers/${providerId ?? "new"}/github/start`, { method: "POST" }));
}

export async function pollGitHubCopilot(providerId: string | null, flowId: string): Promise<{
  status: "pending" | "connected" | "expired" | "denied";
  interval?: number;
  provider_id?: string;
}> {
  return parseJsonOrThrow(await authFetch(`/api/providers/${providerId ?? "new"}/github/flows/${flowId}/poll`, { method: "POST" }));
}

export async function cancelGitHubCopilot(
  providerId: string | null,
  flowId: string,
): Promise<{ provider_id: string } | null> {
  const response = await authFetch(`/api/providers/${providerId ?? "new"}/github/flows/${flowId}`, { method: "DELETE" });
  return response.status === 204 ? null : parseJsonOrThrow(response);
}

export async function disconnectGitHubCopilot(providerId: string): Promise<void> {
  const response = await authFetch(`/api/providers/${providerId}/github`, { method: "DELETE" });
  if (!response.ok) await parseJsonOrThrow(response);
}
