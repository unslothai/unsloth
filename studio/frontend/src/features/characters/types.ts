// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ThinkingLevel } from "@/features/chat/thinking-levels";

export type LorebookPosition = "before_char" | "after_char" | "at_depth";
export type LorebookLogic = "and_any" | "not_all" | "not_any" | "and_all";

// CCv2 character_book shape, snake_case as stored.
export interface LorebookEntry {
  id: string | number;
  keys: string[];
  secondary_keys: string[];
  content: string;
  comment: string;
  enabled: boolean;
  constant: boolean;
  selective: boolean;
  case_sensitive: boolean;
  /** V3: keys are regexes even without /slashes/. */
  use_regex?: boolean;
  insertion_order: number;
  /** Over budget, lower priority goes first. */
  priority?: number;
  position: LorebookPosition;
  depth: number;
  selective_logic: LorebookLogic;
  extensions?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface Lorebook {
  name: string;
  scan_depth: number;
  token_budget: number;
  recursive_scanning: boolean;
  extensions: Record<string, unknown>;
  entries: LorebookEntry[];
  [key: string]: unknown;
}

export interface DepthPrompt {
  prompt: string;
  depth: number;
  role: "system" | "user" | "assistant";
}

export interface CharacterVoice {
  engine?: "system" | "studio" | "custom";
  studioModel?: string;
  studioModelVariant?: string;
  studioVoiceId?: string;
  systemVoiceURI?: string;
  providerVoice?: string;
  providerId?: string;
  providerModel?: string;
  providerInstructions?: string;
  rate?: number;
  pitch?: number;
}

export interface AssistantSettings {
  emoji: string;
  starters: string[];
  temperature?: number;
  topP?: number;
  topK?: number;
  minP?: number;
  repetitionPenalty?: number;
  presencePenalty?: number;
  webSearch?: boolean;
  webFetch?: boolean;
  deepResearch?: boolean;
  codeTools?: boolean;
  knowledgeBaseId?: string;
  projectId?: string;
  contextMessages?: number;
  replyLanguage?: string;
  mcpTools?: boolean;
  mcpServers?: string[];
  thinking?: boolean;
  thinkingEffort?: ThinkingLevel;
  preferredModel?: string;
}

export interface CharacterModel {
  id: string;
  variant?: string;
}

export interface Character {
  id: string;
  name: string;
  description: string;
  personality: string;
  scenario: string;
  firstMes: string;
  alternateGreetings: string[];
  /** Absent from list responses. */
  groupOnlyGreetings?: string[];
  mesExample: string;
  systemPrompt: string;
  postHistoryInstructions: string;
  creatorNotes: string;
  creator: string;
  characterVersion: string;
  tags: string[];
  talkativeness: number;
  favorite: boolean;
  depthPrompt: DepthPrompt | null;
  characterBook: Lorebook | null;
  voice?: CharacterVoice | null;
  assistant?: AssistantSettings | null;
  model?: CharacterModel | null;
  extensions: Record<string, unknown>;
  hasAvatar: boolean;
  avatarType: string | null;
  avatarRev: number;
  createdAt: number;
  updatedAt: number;
  lastChatAt: number | null;
  chatCount: number;
  cardSpec: string | null;
}

export type CharacterDraft = Omit<
  Character,
  | "id"
  | "hasAvatar"
  | "avatarType"
  | "avatarRev"
  | "createdAt"
  | "updatedAt"
  | "lastChatAt"
  | "chatCount"
  | "cardSpec"
  | "extensions"
>;

export interface Persona {
  id: string;
  name: string;
  description: string;
  hasAvatar: boolean;
  avatarType: string | null;
  avatarRev: number;
  isDefault: boolean;
  createdAt: number;
  updatedAt: number;
}

export type ReplyOrder = "natural" | "list" | "manual";

export type ChatView = "chat" | "stage" | "novel";

export interface SceneSettings {
  scenario?: string;
  /** Server merges by field; either may be missing. */
  authorsNote?: { text?: string; depth?: number };
  replyOrder?: ReplyOrder;
  allowSelfReplies?: boolean;
  view?: ChatView;
}

export interface CastMember {
  characterId: string;
  position: number;
  muted: boolean;
}

export interface ChatScene {
  threadId: string;
  personaId: string | null;
  settings: SceneSettings;
  cast: CastMember[];
}

export interface CharacterChatSummary {
  threadId: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  archived: boolean;
  castSize: number;
  messageCount: number;
}

export type RoleplayMessageMeta =
  | { kind: "opening" }
  | { kind: "turn"; speakerId: string }
  | {
      kind: "reply";
      speakerId: string;
      speakerName: string;
      greeting?: number;
      plan?: string[];
      model?: string;
      modelFallback?: boolean;
    };

export type CharacterReplyMeta = Extract<RoleplayMessageMeta, { kind: "reply" }>;

export interface AssistantTemplate {
  id: string;
  name: string;
  category: string;
  summary: string;
  emoji: string;
  starters: string[];
  instructions: string;
}

export interface ResolvedPersona {
  id: string | null;
  name: string;
  description: string;
  hasAvatar: boolean;
  avatarRev: number;
}
