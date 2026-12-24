// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { TaskReasoningEffort } from "@/features/scheduled-tasks/api";
import type { TaskSchedule } from "@/features/scheduled-tasks/schedule";

export type ClawChannel = "studio" | "telegram";

export interface ClawApproval {
  key: string;
  kind: "tool" | "browser";
  tool: string;
  summary: string;
  detail?: string | null;
  detail_cut?: boolean;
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

export type ClawMenuPin = "chat_view" | "run_settings" | "reboot" | "delete";
export type ClawChatView = "simple" | "advanced";

export interface ClawStatus {
  running: boolean;
  starting: boolean;
  controller: "studio" | "cli" | null;
  enabled: boolean;
  configured: boolean;
  intro?: boolean;
  summary_open?: boolean | null;
  menu_pins?: ClawMenuPin[];
  chat_view?: ClawChatView;
  expand_thinking?: boolean;
  name: string;
  access: "sandbox" | "full";
  timezone: string;
  model: {
    id: string | null;
    state?: "ready" | "loading" | "idle" | "none" | "unavailable";
    problem?: string | null;
    name?: string | null;
    context?: number | null;
    variant?: string | null;
    loaded_instead?: boolean;
  };
  thread_id: string | null;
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
  reasoning_effort: TaskReasoningEffort | null;
  access: "sandbox" | "full";
  telegram: {
    enabled: boolean;
    bot_username: string;
    owner_user_id: number | null;
    owner_chat_id: number | null;
  };
  chat: { max_tool_calls: number };
  jobs: { max_parallel: number; default_timeout_s: number };
  heartbeat: {
    enabled: boolean;
    every_minutes: number;
    quiet_start: string | null;
    quiet_end: string | null;
    model: string | null;
  };
  notify: { telegram: boolean };
  approvals: {
    mode: "risky" | "all" | "never";
    jobs: "ask" | "deny";
    heartbeat: "ask" | "deny";
    timeout_minutes: number;
  };
  mcp: { chat: string[]; jobs: string[]; trusted: string[] };
  web: { chat: boolean; jobs: boolean };
  images: { model: string | null };
  browser: { chat: boolean; jobs: boolean };
  skills: { enabled: boolean };
  knowledge: { base: string | null };
  training: { notify: boolean };
}

export type DeepPartial<T> = { [K in keyof T]?: T[K] extends object ? DeepPartial<T[K]> : T[K] };

export interface ClawRun {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed" | "stopped";
  outcome: string | null;
  source: "schedule" | "manual";
  started_at: number | null;
  finished_at: number | null;
  thread_id: string | null;
  message: string | null;
  error: string | null;
  error_code: string | null;
  delivered: boolean;
  model?: string | null;
  retry_at: number | null;
}

export type ClawSchedule = TaskSchedule | { kind: "interval"; minutes: number };

export interface ClawJob {
  slug: string;
  title: string;
  kind: "job" | "heartbeat";
  spec: ClawSchedule;
  enabled: boolean;
  finished: boolean;
  completed: boolean;
  created_at: number | null;
  deliver: "on_finding" | "always" | "never";
  timeout_minutes: number;
  next_run_at: number | null;
  failures: number;
  running: { thread_id: string; run_id: string | null } | null;
  last_run: ClawRun | null;
  /** Null follows the agent. */
  model: string | null;
  model_problem?: string | null;
  reasoning_effort: TaskReasoningEffort | null;
}

export interface ClawJobDetail extends ClawJob {
  goal: string;
  focus: string;
  state: string;
}

export interface ClawSchedulePreview {
  next_run_at: number | null;
  error: string | null;
}

export interface ClawJobs {
  jobs: ClawJob[];
  heartbeat: {
    enabled: boolean;
    every_minutes: number;
    quiet_start: string | null;
    quiet_end: string | null;
    next_run_at: number | null;
    running: ClawJob["running"];
    last_run: ClawRun | null;
    tasks: string[];
    model: string | null;
    model_problem?: string | null;
  };
}

export interface ClawConversation {
  thread_id: string;
  title: string | null;
  titled: boolean;
  opening: string | null;
  created_at: number;
  updated_at: number | null;
  reply: string | null;
  done: boolean;
}

export interface ClawChatStep {
  id: string;
  at: number;
  ask: string | null;
  job: string | null;
  job_kind: string | null;
  failed: boolean;
  reply: string | null;
  tools: { type: "tool-call"; toolName: string; args: { path?: string }; provenance: { mcp_server: string } | null }[];
  files: { id: string; name: string; mime?: string | null }[];
}

export interface ClawConversationOpening {
  title: string;
  titled: boolean;
  user: string | null;
  assistant: string | null;
  model: string | null;
}

export interface ClawMemoryFile {
  name: string;
  size: number;
  cap: number | null;
  etag: string;
  learned: string[];
}

export interface ClawMadeFile {
  name: string;
  size: number;
  at: number;
  mime: string;
  path: string;
}

export interface ClawEvent {
  seq?: number;
  type: string;
  time?: number;
  text?: string;
  [key: string]: unknown;
}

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
