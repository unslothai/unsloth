// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The claw's API shapes (studio/backend/routes/claw.py). */

export type ClawChannel = "studio" | "telegram";

export interface ClawApproval {
  key: string;
  kind: "tool" | "browser";
  tool: string;
  summary: string;
  origin: string;
  host_access: boolean;
  thread_id: string;
  run_id: string | null;
  tool_call_id: string | null;
  created_at: number;
  expires_at: number;
  outcome: "allowed" | "denied" | "expired" | "cancelled" | null;
  by: "studio" | "telegram" | null;
}

export interface ClawQueued {
  inbound_id: string;
  channel: ClawChannel;
  /** The id this window sent a message with; null for Telegram (absent from older servers). */
  client_id?: string | null;
  text: string;
  files: number;
  created_at: number;
}

export interface ClawNotice {
  id: string;
  at: number;
  text: string;
  markdown?: boolean;
  kind?: string;
  /** "retry": a failed turn the owner can send again. */
  action?: "retry";
}

export interface ClawPairing {
  state: "waiting" | "saving" | "paired" | "expired" | "failed" | "cancelled" | "none";
  expires_at: number | null;
  code?: string;
  deep_link?: string;
  bot_username?: string;
  owner_user_id?: number;
  error?: string;
}

export interface ClawTelegramStatus {
  token_set: boolean;
  token_from_env: boolean;
  bot_username: string;
  paired: boolean;
  owner_user_id: number | null;
  enabled: boolean;
  connected: boolean;
  pairing: ClawPairing | null;
  last_error: string | null;
}

export interface ClawStatus {
  running: boolean;
  starting: boolean;
  controller: "studio" | "cli" | null;
  enabled: boolean;
  configured: boolean;
  name: string;
  access: "sandbox" | "full";
  timezone: string;
  model: {
    id: string | null;
    /** "idle": nothing is served, but the claw loads its model by itself when a message arrives
     * (the configured one, or the one Studio unloaded for being idle). "none": nothing to load. */
    state?: "ready" | "loading" | "idle" | "none";
    name?: string | null;
    context?: number | null;
    variant?: string | null;
  };
  thread_id: string | null;
  /** The current conversation's tokens at its last reply, as the model took them in. */
  context_tokens?: number | null;
  project_id: string | null;
  session_id: string | null;
  started_at: number | null;
  turn: {
    active: boolean;
    started_at: number | null;
    origins: ClawChannel[];
    run_id: string | null;
    thread_id: string | null;
  };
  queue: ClawQueued[];
  approvals: ClawApproval[];
  jobs_running: { slug: string; thread_id: string | null }[];
  channels: { telegram: ClawTelegramStatus };
  browser: { chat?: boolean; jobs?: boolean; host_live: boolean };
  help: { command: string; text: string }[];
  notices: ClawNotice[];
  events_seq: number;
  last_error: string | null;
}

export interface ClawSettings {
  enabled: boolean;
  timezone: string;
  model: string | null;
  access: "sandbox" | "full";
  telegram: {
    enabled: boolean;
    bot_username: string;
    owner_user_id: number | null;
    owner_chat_id: number | null;
  };
  chat: { max_tool_calls: number };
  jobs: { max_parallel: number; default_timeout_s: number };
  heartbeat: { enabled: boolean; every_minutes: number };
  notify: { telegram: boolean };
  approvals: {
    mode: "risky" | "all" | "never";
    jobs: "ask" | "deny";
    heartbeat: "ask" | "deny";
    timeout_minutes: number;
  };
  mcp: { chat: string[]; jobs: string[]; trusted: string[] };
  browser: { chat: boolean; jobs: boolean };
}

export type DeepPartial<T> = { [K in keyof T]?: T[K] extends object ? DeepPartial<T[K]> : T[K] };

export interface ClawRun {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed";
  outcome: string | null;
  source: "schedule" | "manual";
  started_at: number | null;
  finished_at: number | null;
  thread_id: string | null;
  message: string | null;
  error: string | null;
  error_code: string | null;
  delivered: boolean;
}

export interface ClawJob {
  slug: string;
  title: string;
  kind: "job" | "heartbeat";
  schedule: string;
  enabled: boolean;
  deliver: "on_finding" | "always" | "never";
  timeout_minutes: number;
  next_run_at: number | null;
  failures: number;
  running: { thread_id: string; run_id: string | null } | null;
  last_run: ClawRun | null;
}

export interface ClawJobs {
  jobs: ClawJob[];
  heartbeat: {
    enabled: boolean;
    every_minutes: number;
    next_run_at: number | null;
    running: ClawJob["running"];
    last_run: ClawRun | null;
    tasks: string[];
  };
}

export interface ClawConversation {
  thread_id: string;
  title: string | null;
  /** False until the conversation is titled; `opening` (its first message) stands in meanwhile. */
  titled: boolean;
  opening: string | null;
  created_at: number;
  updated_at: number | null;
}

export interface ClawConversationOpening {
  title: string;
  titled: boolean;
  user: string | null;
  assistant: string | null;
  /** The model the claw answers with, null when none is ready. */
  model: string | null;
}

export interface ClawMemoryFile {
  name: string;
  size: number;
  cap: number | null;
  etag: string;
}

/** One event of GET /api/claw/events. */
export interface ClawEvent {
  seq?: number;
  type: string;
  time?: number;
  text?: string;
  [key: string]: unknown;
}

/** A file shown on a message: what the owner sent (workspace) or what the claw sent. */
export interface ClawFileView {
  id?: string;
  name: string;
  path?: string;
  mime?: string;
  size?: number;
  bytes?: number;
  kind?: string;
  caption?: string;
}
