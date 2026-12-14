// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  buildExternalModelId,
  parseExternalModelId,
} from "../external-providers";
import { isNpuModelId } from "../../npu/api";
import { encryptProviderApiKey } from "../api/providers-api";
import {
  type CustomReasoningConfig,
  normalizeCustomReasoningConfig,
} from "../custom-reasoning";
import {
  type ExternalProviderConfig,
  getExternalProviderApiKey,
  isCustomProviderType,
  loadExternalProviders,
  toExternalBackendProviderType,
} from "../external-providers";
import {
  clampReasoningEffortToLevels,
  getExternalMinOutputTokens,
  getExternalReasoningCapabilities,
  getProviderCapabilities,
  isGeminiCustomOpenAICompatBase,
} from "../provider-capabilities";
import { useExternalProvidersStore } from "../stores/external-providers-store";
import { revisionOf } from "./saved-context-usage";
import type { MessageRecord, ThreadRecord } from "../types";
import type {
  OpenAIChatChunk,
  OpenAIChatCompletionsRequest,
} from "../types/api";
import { extractDeltaText } from "./parse-assistant-content";
import { attachmentsSample } from "./pasted-text";

/** Matches the rename input's maxLength: UTF-16 units, ellipsis included. */
export const FALLBACK_TITLE_MAX = 120;

/** Legacy pre-cut length, kept to find and rewrite those rows. */
export const LEGACY_FALLBACK_TITLE_MAX = 48;
const LEGACY_FALLBACK_SUFFIX = "...";

/** Lone surrogates fail the backend SQLite bind and 500 the title write. */
function dropLoneSurrogates(text: string): string {
  let out = "";
  for (const character of text) {
    const code = character.codePointAt(0) ?? 0;
    if (character.length === 1 && code >= 0xd800 && code <= 0xdfff) continue;
    out += character;
  }
  return out;
}

function firstLineOf(text: string): string {
  const firstLine = (text || "").split(/\r?\n/, 1)[0] ?? "";
  return dropLoneSurrogates(firstLine).replace(/\s+/g, " ").trim();
}

function cutToUnits(text: string, maxUnits: number): string {
  let out = "";
  for (const character of text) {
    if (out.length + character.length > maxUnits) break;
    out += character;
  }
  return out;
}

export function fallbackTitleFromUserText(userText: string): string {
  const cleaned = firstLineOf(userText);
  if (!cleaned) return "New Chat";
  if (cleaned.length <= FALLBACK_TITLE_MAX) return cleaned;
  return cutToUnits(cleaned, FALLBACK_TITLE_MAX - 1).trimEnd() + "…";
}

export function couldBeLegacyClippedTitle(title: string | undefined): boolean {
  return (
    typeof title === "string" &&
    title.endsWith(LEGACY_FALLBACK_SUFFIX) &&
    title.length === LEGACY_FALLBACK_TITLE_MAX + LEGACY_FALLBACK_SUFFIX.length
  );
}

export function isLegacyClippedTitle(
  title: string | undefined,
  userText: string,
): boolean {
  if (!couldBeLegacyClippedTitle(title)) return false;
  const kept = (title as string).slice(0, LEGACY_FALLBACK_TITLE_MAX);
  const cleaned = firstLineOf(userText);
  return (
    cleaned.length > LEGACY_FALLBACK_TITLE_MAX &&
    cleaned.slice(0, LEGACY_FALLBACK_TITLE_MAX) === kept
  );
}

function textOf(message: MessageRecord | undefined): string {
  if (!message) return "";
  const content = message.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter(
      (part): part is Extract<typeof part, { type: "text" }> =>
        part.type === "text",
    )
    .map((part) => part.text)
    .join("")
    .trim();
}

export interface LegacyTitleRepair {
  threadId: string;
  previousTitle: string;
  openingMessageId: string;
  title: string;
}

export interface LegacyRepairPage {
  candidates: ThreadRecord[];
  rest: ThreadRecord[];
  hasMore: boolean;
}

export function selectLegacyRepairPage(
  threads: ThreadRecord[],
  attempted: ReadonlySet<string>,
  limit: number,
): LegacyRepairPage {
  const pending = threads.filter(
    (thread) =>
      couldBeLegacyClippedTitle(thread.title) && !attempted.has(thread.id),
  );
  const candidates = pending.slice(0, limit);
  const taken = new Set(candidates.map((thread) => thread.id));
  return {
    candidates,
    rest: threads.filter((thread) => !taken.has(thread.id)),
    hasMore: pending.length > limit,
  };
}

export function threadsMissingMessages(
  ids: readonly string[],
  messagesByThreadId: ReadonlyMap<string, MessageRecord[]>,
): string[] {
  return ids.filter((id) => (messagesByThreadId.get(id) ?? []).length === 0);
}

/** Skip threads the ledger knows are empty, or they re-read on every refresh. */
export function threadsAwaitingImport(
  ids: readonly string[],
  messagesByThreadId: ReadonlyMap<string, MessageRecord[]>,
  importedThreadIds: ReadonlySet<string>,
): string[] {
  return threadsMissingMessages(ids, messagesByThreadId).filter(
    (id) => !importedThreadIds.has(id),
  );
}

/** Titles must be the exact old cut, so a user rename ending in "..." is left alone. */
export function planLegacyTitleRepairs(
  threads: ThreadRecord[],
  messagesByThreadId: Map<string, MessageRecord[]>,
): LegacyTitleRepair[] {
  const repairs: LegacyTitleRepair[] = [];
  for (const thread of threads) {
    const messages = messagesByThreadId.get(thread.id) ?? [];
    // Earliest, not first in the array; ties break on id, as the backend does.
    const opening = messages
      .filter((m) => m.role === "user")
      .reduce<MessageRecord | undefined>((earliest, m) => {
        if (earliest === undefined) return m;
        if (m.createdAt !== earliest.createdAt) {
          return m.createdAt < earliest.createdAt ? m : earliest;
        }
        return m.id < earliest.id ? m : earliest;
      }, undefined);
    const userText = textOf(opening);
    if (opening === undefined) continue;
    if (!isLegacyClippedTitle(thread.title, userText)) continue;
    const title = fallbackTitleFromUserText(userText);
    if (title === thread.title) continue;
    repairs.push({
      threadId: thread.id,
      previousTitle: thread.title,
      openingMessageId: opening.id,
      title,
    });
  }
  return repairs;
}

// Lives here, not in the adapter, so node --test can load it (the provider is JSX).

export interface ExternalRoutingFields {
  provider_id: string;
  provider_type: string;
  external_model: string;
  provider_base_url: string | null;
  provider_api_type: "chat_completions" | "responses";
  provider_reasoning_config?: CustomReasoningConfig;
  provider_request_usage?: true;
  encrypted_api_key?: string;
  extra_headers?: Record<string, string>;
}

export type ExternalRoutingUnavailableReason =
  | "connections-disabled"
  | "connection-missing"
  | "missing-api-key";

export interface ResolvedExternalConnection {
  provider: ExternalProviderConfig;
  modelId: string;
  apiKey: string;
}

export type ExternalRoutingTarget =
  | { kind: "local" }
  | { kind: "unavailable"; reason: ExternalRoutingUnavailableReason }
  | ({ kind: "external" } & ResolvedExternalConnection);

/** A request answering only some of these is served by the local model instead (#9045). */
export function resolveExternalRouting(
  checkpoint: string | null | undefined,
): ExternalRoutingTarget {
  const selection = parseExternalModelId(checkpoint);
  if (selection === null) return { kind: "local" };

  if (!useExternalProvidersStore.getState().connectionsEnabled) {
    return { kind: "unavailable", reason: "connections-disabled" };
  }

  const provider = loadExternalProviders().find(
    (c) => c.id === selection.providerId,
  );
  if (!provider) return { kind: "unavailable", reason: "connection-missing" };

  // Installation-saved key wins: the browser copy may be stale.
  const apiKey = provider.hasApiKey
    ? ""
    : getExternalProviderApiKey(provider.id).trim();
  const keyOptional =
    Boolean(provider.hasApiKey) ||
    provider.authKind === "chatgpt_oauth" ||
    isCustomProviderType(provider.providerType) ||
    (provider.providerType === "gemini" &&
      isGeminiCustomOpenAICompatBase(provider.baseUrl));
  if (!apiKey && !keyOptional)
    return { kind: "unavailable", reason: "missing-api-key" };

  return { kind: "external", provider, modelId: selection.modelId, apiKey };
}

/** Encrypted per attempt so a rotated-key retry can rebuild with forceRefreshPublicKey. */
export async function buildExternalRoutingFields(
  connection: ResolvedExternalConnection,
  options: { forceRefreshPublicKey?: boolean } = {},
): Promise<ExternalRoutingFields> {
  const { provider, modelId, apiKey } = connection;
  const reasoningConfig =
    provider.providerType === "custom" &&
    (provider.backendProviderType === undefined || provider.backendProviderType === "custom") &&
    provider.apiType !== "responses" && !provider.decisionsOnly
      ? normalizeCustomReasoningConfig(provider.reasoningConfig)
      : undefined;
  return {
    provider_id: provider.id,
    provider_type: toExternalBackendProviderType(provider.providerType),
    external_model: modelId,
    provider_base_url: provider.baseUrl || null,
    provider_api_type: provider.apiType ?? "chat_completions",
    ...(reasoningConfig?.enabled ? { provider_reasoning_config: reasoningConfig } : {}),
    ...(provider.providerType === "custom" && provider.requestUsage === true
      ? { provider_request_usage: true as const }
      : {}),
    ...(apiKey
      ? {
          encrypted_api_key: await encryptProviderApiKey(
            apiKey,
            options.forceRefreshPublicKey ?? false,
          ),
          ...(provider.extraHeaders && Object.keys(provider.extraHeaders).length
            ? { extra_headers: provider.extraHeaders }
            : {}),
        }
      : {}),
  };
}

export function answeringCheckpoint(custom: unknown): string {
  const meta = (custom ?? {}) as {
    responseDetails?: { modelId?: unknown };
    researchRun?: {
      status?: unknown;
      config?: { inferenceRequest?: Record<string, unknown> };
    };
  };
  const stamped = meta.responseDetails?.modelId;
  if (typeof stamped === "string" && stamped) return stamped;

  const run = meta.researchRun;
  if (run?.status !== "completed") return "";

  const inference = run.config?.inferenceRequest ?? {};
  const { providerId, providerType, externalModel } = inference;
  const routed = [providerId, providerType, externalModel].every(
    (field) => typeof field === "string" && field !== "",
  );
  if (routed)
    return buildExternalModelId(providerId as string, externalModel as string);
  const model = typeof inference.model === "string" ? inference.model : "";
  return parseExternalModelId(model) === null ? model : "";
}

/** Follows the answering connection so the excerpt never reaches an unused one. */
export function titleCheckpoint(
  answeredWith: string,
  activeCheckpoint: string,
): string {
  if (parseExternalModelId(answeredWith) !== null) return answeredWith;
  // A title request takes one of FastFlowLM's few conversation caches and can evict the chat's.
  if (isNpuModelId(activeCheckpoint)) return "";
  return parseExternalModelId(activeCheckpoint) === null
    ? activeCheckpoint
    : "";
}

/** Newest stamped answer's model; an external one only if every turn up to it reached it unedited. */
export function refreshTitleSource(
  branch: readonly MessageRecord[],
  activeCheckpoint: string,
): { checkpoint: string; turns: readonly MessageRecord[] } {
  for (let i = branch.length - 1; i >= 0; i--) {
    if (branch[i].role !== "assistant") continue;
    const answeredWith = answeringCheckpoint(branch[i].metadata);
    if (!answeredWith) continue;
    const checkpoint = titleCheckpoint(answeredWith, activeCheckpoint);
    if (parseExternalModelId(checkpoint) === null) return { checkpoint, turns: branch };
    const turns = branch.slice(0, i + 1);
    const reachedIt = (m: MessageRecord) =>
      !revisionOf(m.metadata) &&
      (m.role !== "assistant" || answeringCheckpoint(m.metadata) === checkpoint);
    if (turns.every(reachedIt)) return { checkpoint, turns };
    break;
  }
  return { checkpoint: titleCheckpoint("", activeCheckpoint), turns: branch };
}

const VERBATIM_EFFORT_PROVIDER_TYPES = new Set(["openai", "openai_codex"]);

type TitleReasoningFields = Pick<
  OpenAIChatCompletionsRequest,
  "enable_thinking" | "reasoning_effort"
>;

function titleReasoningCaps(connection: ResolvedExternalConnection) {
  const { provider, modelId } = connection;
  return getExternalReasoningCapabilities(provider.providerType, modelId, {
    isReasoningProvider: provider.isReasoningModel === true,
    baseUrl: provider.baseUrl ?? null,
    apiType: provider.apiType,
    reasoningConfig: provider.reasoningConfig,
  });
}

/** Responses route: either field becomes reasoning.effort (400 on non-reasoning models); omit/clamp. */
function titleReasoningFields(
  connection: ResolvedExternalConnection,
): TitleReasoningFields {
  const { provider } = connection;
  const caps = titleReasoningCaps(connection);
  const responsesRoute =
    VERBATIM_EFFORT_PROVIDER_TYPES.has(provider.providerType) ||
    provider.apiType === "responses";
  if (responsesRoute && !caps.supportsReasoning) return {};
  const clamp = responsesRoute && caps.reasoningStyle === "reasoning_effort";
  return {
    enable_thinking: false,
    reasoning_effort: clamp
      ? clampReasoningEffortToLevels("none", caps.reasoningEffortLevels)
      : "none",
  };
}

/** Forced reasoning counts toward the cap (Gemini 2.5 Pro forces 128), so add headroom; a Custom
 *  connection without a reasoning dialect cannot turn thinking off (#17332). */
function titleMaxTokens(connection: ResolvedExternalConnection): number {
  const { provider } = connection;
  const floor = getExternalMinOutputTokens(provider.providerType);
  const caps = titleReasoningCaps(connection);
  const uncontrolled =
    toExternalBackendProviderType(provider.providerType) === "custom" &&
    provider.apiType !== "responses";
  const forcedReasoning = (caps.supportsReasoning || uncontrolled) && !caps.supportsReasoningOff;
  return Math.max(24, floor, forcedReasoning ? 1024 : 0);
}

const TITLE_SYSTEM_PROMPT =
  "Write 1 concise chat title summarizing the conversation topic, not the user's exact wording. Use the assistant reply as context when provided. Rules: 2-6 words, no quotes, no punctuation, do not echo input. For English titles, use Title Case. Write the title in the same language as the conversation. Output title only.";

const TITLE_REFRESH_SYSTEM_PROMPT =
  "Write 1 concise chat title for what this conversation is about now. The excerpt holds its latest messages, oldest first; weight the newest most. Rules: 2-6 words, no quotes, no punctuation, do not echo input. For English titles, use Title Case. Write the title in the same language as the conversation. Output title only.";

// About 250 tokens however long the chat: the last 2-3 turns, Open WebUI's {{MESSAGES:END:2}} window.
const REFRESH_MESSAGE_CHARS = 300;
const REFRESH_EXCERPT_CHARS = 900;
const REFRESH_MIN_CHARS = 40;

function textPartsOf(message: MessageRecord): string {
  const { content } = message;
  const text =
    typeof content === "string"
      ? content
      : Array.isArray(content)
        ? content.map((part) => (part?.type === "text" ? part.text : "")).join("")
        : "";
  if (message.role !== "user") return text;
  // A long paste is stored as an attachment, so a paste-only turn has no inline text.
  const pasted = attachmentsSample(message.attachments);
  return pasted ? `${text}\n\n${pasted}` : text;
}

/** The newest user and assistant turns that fit the budget, oldest first; text parts only. */
export function titleRefreshExcerpt(messages: readonly MessageRecord[]): string {
  const lines: string[] = [];
  let used = 0;
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (message.role !== "user" && message.role !== "assistant") continue;
    const text = dropLoneSurrogates(textPartsOf(message))
      .replace(/\s+/g, " ")
      .trim();
    if (!text) continue;
    const label = message.role === "user" ? "User: " : "Assistant: ";
    const room = Math.min(REFRESH_MESSAGE_CHARS, REFRESH_EXCERPT_CHARS - used - label.length);
    // A stub of a few words says less than leaving the turn out.
    if (room < REFRESH_MIN_CHARS) break;
    const line = label + cutToUnits(text, room).trimEnd();
    lines.push(line);
    used += line.length + 1;
  }
  return lines.reverse().join("\n");
}

// A title phrase never starts or ends on one of these (English plus common es/fr/de/pt).
const TITLE_STOPWORDS = new Set(
  (
    "a an the and or but if then so of in on at to for from by with about into over after before under between through during without within " +
    "is are was were be been being am do does did done have has had having i me my mine we us our you your yours he him his she her it its they them their " +
    "this that these those there here what which who whom whose when where why how can could would should will shall may might must not no yes ok okay " +
    "thanks thank please hi hello hey sure great cool nice just also actually really very quite now still again more most less some any all each every " +
    "both either neither other another such same own only than too want wants wanted need needs like help tell give show make let get got know think see " +
    "use using write explain describe work works one two lot lots thing things something anything everything way ways kind sort bit time today " +
    "de la el los las y en que un una le les des et du der die das und ist zu mit para por com um uma une como cómo puedo puede qué cuál con sin mi tu su " +
    "es son hay sobre del al lo se te nos est pour avec sur dans comment wie was ich kann ein eine für auf posso não mais os em na"
  ).split(" "),
);
// \p{M} inside a word: Devanagari vowel signs and Arabic harakat are marks, not word breaks.
const TITLE_WORD = /[\p{L}\p{N}][\p{L}\p{M}\p{N}'’_-]*/gu;
const TITLE_MAX_WORDS = 6;

function isTitleWord(word: string): boolean {
  return word.length >= 3 && !TITLE_STOPWORDS.has(word.toLowerCase()) && !/^\d+$/.test(word);
}

const THANKS_WORDS = new Set("gracias merci danke dank obrigado obrigada grazie спасибо धन्यवाद शुक्रिया".split(" "));
const THANKS_INTENSIFIERS = new Set("muchas muchísimas mil beaucoup vielen herzlichen muito mille большое огромное बहुत".split(" "));

function isOnlyThanks(text: string): boolean {
  const words = (text.match(TITLE_WORD) ?? []).map((w) => w.toLowerCase());
  return words.some((w) => THANKS_WORDS.has(w)) && words.every((w) => THANKS_WORDS.has(w) || THANKS_INTENSIFIERS.has(w));
}

/** Title without a model: the newest real user message's phrase the latest turns keep repeating. Open WebUI
 *  uses the first message instead, the topic a drifted chat has left. */
export function heuristicChatTitle(messages: readonly MessageRecord[]): string | null {
  const turns = messages
    .filter((m) => m.role === "user" || m.role === "assistant")
    .map((m) => ({ role: m.role, text: dropLoneSurrogates(textPartsOf(m)) }))
    .filter((m) => m.text.trim());
  const weight = new Map<string, number>();
  const count = (text: string, value: number) => {
    for (const word of text.match(TITLE_WORD) ?? []) {
      if (!isTitleWord(word)) continue;
      const name = /[A-Z]/.test(word) ? 1.5 : 1;
      const key = word.toLowerCase();
      weight.set(key, (weight.get(key) ?? 0) + value * name);
    }
  };
  turns.slice(-6).reverse().forEach((turn, age) => {
    const recency = 1 / (1 + age * 0.3);
    count(turn.text, (turn.role === "user" ? 2 : 1) * recency);
    if (turn.role === "assistant") {
      for (const emphasis of turn.text.match(/^#{1,6}\s+.*$|\*\*[^*]+\*\*/gm) ?? []) {
        count(emphasis, recency);
      }
    }
  });
  const users = turns.filter((t) => t.role === "user").reverse();
  const anchor =
    users.find((t) => !isOnlyThanks(t.text) && (t.text.match(TITLE_WORD) ?? []).filter(isTitleWord).length >= 2) ??
    users[0];
  if (!anchor) return null;
  let best: { score: number; words: string[] } | null = null;
  for (const clause of anchor.text.split(/[.?!;:,\n()"“”]+/)) {
    const words = clause.match(TITLE_WORD) ?? [];
    for (let i = 0; i < words.length; i++) {
      if (!isTitleWord(words[i])) continue;
      for (let j = i; j < Math.min(words.length, i + TITLE_MAX_WORDS); j++) {
        if (!isTitleWord(words[j])) continue;
        const span = words.slice(i, j + 1);
        const sum = span.reduce((total, w) => total + (weight.get(w.toLowerCase()) ?? 0), 0);
        // Longer phrases read better but must earn it; one word is a last resort.
        const score = (sum / span.length ** 0.35) * (span.length === 1 ? 0.6 : 1);
        if (!best || score > best.score) best = { score, words: span };
      }
    }
  }
  if (!best) return fallbackTitleFromUserText(anchor.text);
  const title = best.words.join(" ");
  const firstWord = best.words[0] ?? "";
  const firstLetter = firstWord.search(/[A-Za-z]/);
  const preserveFirst =
    firstLetter >= 0 && /[A-Z]/.test(firstWord.slice(firstLetter + 1));
  const seeded = preserveFirst
    ? title
    : title.charAt(0).toUpperCase() + title.slice(1);
  return fallbackTitleFromUserText(toTitleCase(seeded));
}

export function buildTitleRefreshRequest(
  checkpoint: string,
  excerpt: string,
): Promise<OpenAIChatCompletionsRequest | null> {
  return buildTitleRequest(checkpoint, excerpt, TITLE_REFRESH_SYSTEM_PROMPT);
}

export async function buildTitleRequest(
  checkpoint: string,
  prompt: string,
  systemPrompt: string = TITLE_SYSTEM_PROMPT,
): Promise<OpenAIChatCompletionsRequest | null> {
  const routing = resolveExternalRouting(checkpoint);
  if (routing.kind === "unavailable") return null;

  // The backend forwards sampling fields verbatim, so gate them as the chat request does.
  const caps =
    routing.kind === "external"
      ? getProviderCapabilities(
          routing.provider.providerType,
          routing.provider.apiType,
          routing.modelId,
          routing.provider.baseUrl,
        )
      : null;
  const local = routing.kind === "local";

  return {
    model: checkpoint,
    // Required: the proxy answers SSE, so stream:false has no readable body.
    stream: true,
    ...(local || caps?.temperature !== false ? { temperature: 0.2 } : {}),
    ...(local || caps?.topP !== false ? { top_p: 0.9 } : {}),
    max_tokens: routing.kind === "external" ? titleMaxTokens(routing) : 24,
    ...(local || caps?.topK ? { top_k: 20 } : {}),
    ...(local || caps?.repetitionPenalty ? { repetition_penalty: 1.0 } : {}),
    ...(routing.kind === "external"
      ? titleReasoningFields(routing)
      : { enable_thinking: false, reasoning_effort: "none" as const }),
    // Else the server's tools-on default adds tool schemas.
    enable_tools: false,
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: prompt },
    ],
    ...(routing.kind === "external"
      ? await buildExternalRoutingFields(routing)
      : {}),
  };
}

async function readTitle(
  chunks: AsyncIterable<OpenAIChatChunk>,
): Promise<{ title: string | null; thinkingCut: boolean }> {
  let content = "";
  let finishReason: string | null = null;
  try {
    for await (const chunk of chunks) {
      const choice = chunk.choices?.[0];
      content += extractDeltaText(choice?.delta?.content).text;
      // A later usage chunk has no finish reason; it must not erase this one.
      finishReason = choice?.finish_reason ?? finishReason;
    }
  } catch (error) {
    // A reasoning-only length stop throws after its last chunk.
    if (finishReason !== "length") throw error;
  }

  if (finishReason === "length") {
    const thinkingCut = !content.replace(/<think>[\s\S]*?(<\/think>|$)/gi, "").trim();
    return { title: null, thinkingCut };
  }
  const visible = content.replace(/<think>[\s\S]*?<\/think>/gi, "");
  if (!visible || /<\/?think>/i.test(visible)) return { title: null, thinkingCut: false };
  const normalized = normalizeTitle(visible);
  return {
    title: normalized ? toTitleCase(normalized) : null,
    thinkingCut: false,
  };
}

export async function titleFromStream(
  chunks: AsyncIterable<OpenAIChatChunk>,
): Promise<string | null> {
  return (await readTitle(chunks)).title;
}

const TITLE_RETRY_MAX_TOKENS = 4096;

export async function requestTitle(
  request: OpenAIChatCompletionsRequest,
  send: (request: OpenAIChatCompletionsRequest) => AsyncIterable<OpenAIChatChunk>,
): Promise<string | null> {
  const first = await readTitle(send(request));
  if (!first.thinkingCut || (request.max_tokens ?? 0) >= TITLE_RETRY_MAX_TOKENS) return first.title;
  return titleFromStream(send({ ...request, max_tokens: TITLE_RETRY_MAX_TOKENS }));
}

export function normalizeTitle(raw: string): string | null {
  let title = raw.split(/\r?\n/, 1)[0] ?? "";
  title = title.replace(/^\s*title\s*:\s*/i, "");
  // U+200C (ZWNJ) is part of Persian spelling.
  title = title.replace(/[^\x20-\x7E\p{L}\p{M}\p{N}‌]+/gu, " ");
  title = title.replace(/["'`]+/g, "");

  // Echo fail-safe: reject leading role labels before punctuation strips the ":".
  if (/^\s*(user|assistant|base|lora)\s*:/i.test(title)) {
    return null;
  }

  title = title.replace(/[.!?:;,]+/g, " ");
  title = title.replace(/\s+/g, " ").trim();

  const words = title.split(" ").filter(Boolean).slice(0, 6);
  const joined = words.join(" ").trim();
  const clipped = joined.length > 60 ? cutToUnits(joined, 60).trimEnd() : joined;
  return /[^\p{M}\u200C\s]/u.test(clipped) ? clipped : null;
}

const TITLE_MINOR_WORDS = new Set([
  "a",
  "an",
  "the",
  "and",
  "but",
  "or",
  "nor",
  "for",
  "as",
  "at",
  "by",
  "from",
  "in",
  "of",
  "on",
  "to",
  "up",
  "via",
  "per",
]);

function titleCaseSegment(segment: string): string {
  const firstLetter = segment.search(/[A-Za-z]/);
  if (firstLetter < 0) return segment;
  // Words with inner capitals keep their spelling: LoRA, iPhone, CSV.
  if (/[A-Z]/.test(segment.slice(firstLetter + 1))) return segment;
  return (
    segment.slice(0, firstLetter) +
    segment.charAt(firstLetter).toUpperCase() +
    segment.slice(firstLetter + 1)
  );
}

// Words that give away a non-English title written in plain ASCII letters.
const NON_ENGLISH_TITLE_WORDS = new Set([
  "de",
  "les",
  "une",
  "pour",
  "avec",
  "dans",
  "chez",
  "que",
  "qui",
  "sur",
  "entre",
  "cette",
  "sont",
  "leur",
  "leurs",
  "nous",
  "vous",
  "beaucoup",
  "und",
  "der",
  "das",
  "dem",
  "zu",
  "ist",
  "ein",
  "eine",
  "nicht",
  "auch",
  "vom",
  "zum",
  "zur",
  "wird",
  "werden",
  "sein",
  "ihre",
  "ihren",
  "unos",
  "unas",
  "para",
  "por",
  "sobre",
  "hasta",
  "desde",
  "donde",
  "cuando",
  "este",
  "esta",
  "esto",
  "ese",
  "esa",
  "gli",
  "delle",
  "degli",
  "uno",
  "sono",
  "anche",
  "tra",
  "fra",
  "sul",
  "nel",
  "nella",
  "questo",
  "questa",
  "dove",
  "quando",
  "uns",
  "umas",
  "onde",
  "het",
  "een",
  "naar",
  "ook",
  "zijn",
  "wordt",
  "worden",
  "heeft",
  "deze",
  "dit",
  "waar",
  "wanneer",
  "tussen",
  "och",
  "att",
  "det",
  "som",
  "hvor",
  "denne",
  "dette",
]);

export function toTitleCase(title: string): string {
  // Only plain ASCII titles are reformatted, and only when no word gives away another
  // language. Other scripts and languages keep the casing the model chose.
  const asciiProbe = title.replace(/[\u2018\u2019\u201C\u201D]/g, "'");
  if (/[\u0080-\uFFFF]/u.test(asciiProbe)) return title;
  if (
    (asciiProbe.toLowerCase().match(/[a-z]+/g) ?? []).some((word) =>
      NON_ENGLISH_TITLE_WORDS.has(word),
    )
  ) {
    return title;
  }
  const words = title.split(" ");
  return words
    .map((word, index) => {
      if (!word) return word;
      const minor = index > 0 && index < words.length - 1;
      const letterGrade =
        word === "A" && index > 0 && words[index - 1]?.toLowerCase() === "an";
      if (
        minor &&
        !letterGrade &&
        !word.includes("-") &&
        TITLE_MINOR_WORDS.has(word.toLowerCase())
      ) {
        return word.toLowerCase();
      }
      return word
        .split("-")
        .map((segment, segIndex, parts) => {
          if (
            segIndex > 0 &&
            segIndex < parts.length - 1 &&
            TITLE_MINOR_WORDS.has(segment.toLowerCase())
          ) {
            return segment.toLowerCase();
          }
          return titleCaseSegment(segment);
        })
        .join("-");
    })
    .join(" ");
}
