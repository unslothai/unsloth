// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type {
  ClawChatStep,
  ClawConversation,
  ClawConversationOpening,
  ClawJob,
  ClawJobDetail,
  ClawJobs,
  ClawMadeFile,
  ClawMemoryFile,
  ClawChatView,
  ClawMenuPin,
  ClawPairing,
  ClawRun,
  ClawSchedulePreview,
  ClawSettings,
  ClawStatus,
  DeepPartial,
} from "./types";

export const CLAW_API = "/api/claw";

export class ClawApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await authFetch(`${CLAW_API}${path}`, init);
  if (!response.ok) {
    throw new ClawApiError(await readFastApiError(response), response.status);
  }
  return (await response.json()) as T;
}

function json(method: string, body?: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  };
}

export const getClawStatus = () => call<ClawStatus>("/status");
export const startClaw = () => call<ClawStatus>("/start", json("POST", {}));
export const stopClaw = () => call<ClawStatus>("/stop", json("POST", {}));
export const rebootClaw = () => call<ClawStatus>("/restart", json("POST"));
export const eraseClaw = () => call<ClawStatus>("/agent", json("DELETE"));
export const saveClawMenuPins = (items: ClawMenuPin[]) =>
  call<{ items: ClawMenuPin[] }>("/menu-pins", json("PUT", { items }));
export const saveClawChatView = (view: ClawChatView) =>
  call<{ view: ClawChatView }>("/chat-view", json("PUT", { view }));
export const saveClawExpandThinking = (on: boolean) =>
  call<{ on: boolean }>("/expand-thinking", json("PUT", { on }));
export const stopClawTurn = () => call<{ stopped: boolean }>("/turn/stop", json("POST"));
export const retryClaw = () => call<{ reply: string }>("/retry", json("POST"));
export const newClawConversation = (reuseEmpty = false) =>
  call<{ thread_id: string }>(reuseEmpty ? "/new?reuse_empty=true" : "/new", json("POST"));
export const listClawConversations = (cursor?: string | null) =>
  call<{ current: string | null; items: ClawConversation[]; next_cursor: string | null }>(
    cursor ? `/conversations?cursor=${encodeURIComponent(cursor)}` : "/conversations",
  );
export const getClawConversationOpening = (threadId: string) =>
  call<ClawConversationOpening>(`/conversations/${encodeURIComponent(threadId)}/opening`);
export const getClawConversationProgress = (threadId: string) =>
  call<ClawConversation & { steps: ClawChatStep[] }>(`/conversations/${encodeURIComponent(threadId)}/progress`);
export const markClawConversation = (threadId: string, done: boolean) =>
  call<{ done: boolean }>(`/conversations/${encodeURIComponent(threadId)}/done`, json("PUT", { done }));
export const deleteClawConversation = (threadId: string) =>
  call<{ deleted: true }>(`/conversations/${encodeURIComponent(threadId)}`, json("DELETE"));
export const saveClawSummaryOpen = (open: boolean) => call<{ open: boolean }>("/summary", json("PUT", { open }));
export const markClawIntroSeen = () => call<{ seen: true }>("/intro/seen", json("POST"));
export const dismissClawNotice = (id: string) =>
  call<{ dismissed: boolean }>(`/notices/${encodeURIComponent(id)}`, json("DELETE"));

export type ClawSendResult =
  | { command: true; reply: string | null; markdown: boolean }
  | { command?: false; inbound_id: string | null; duplicate?: boolean; files?: string[] };

export function sendClawMessage(
  clientId: string,
  text: string,
  files: File[],
  replaces: string | null = null,
): Promise<ClawSendResult> {
  const form = new FormData();
  form.set("client_id", clientId);
  form.set("text", text);
  if (replaces) form.set("replaces", replaces);
  for (const file of files) form.append("files", file, file.name);
  return call<ClawSendResult>("/messages", { method: "POST", body: form });
}

export const answerClawAgain = (messageId?: string) =>
  call<{ inbound_id: string }>(
    messageId ? `/again?message_id=${encodeURIComponent(messageId)}` : "/again",
    json("POST"),
  );

export const unqueueClawMessage = (inboundId: string) =>
  call<{ removed: boolean }>(`/messages/${encodeURIComponent(inboundId)}`, json("DELETE"));

export const getClawSettings = () => call<ClawSettings>("/settings");
export const patchClawSettings = (patch: DeepPartial<ClawSettings>) =>
  call<ClawSettings>("/settings", json("PATCH", patch));

export const setTelegramToken = (token: string) =>
  call<{ bot_username: string }>("/telegram/token", json("PUT", { token }));
export const removeTelegramToken = () => call<{ removed: true }>("/telegram/token", json("DELETE"));
export const startTelegramPairing = () => call<ClawPairing>("/telegram/pairing", json("POST"));
export const cancelTelegramPairing = () =>
  call<{ cancelled: boolean }>("/telegram/pairing", json("DELETE"));
export const unpairTelegram = () => call<{ unpaired: true }>("/telegram/owner", json("DELETE"));

export const getClawJobs = () => call<ClawJobs>("/jobs");
export const getClawJob = (slug: string) =>
  call<ClawJobDetail>(`/jobs/${encodeURIComponent(slug)}`);
export const createClawJob = (job: {
  name: string;
  schedule: string;
  goal: string;
  deliver: ClawJob["deliver"];
  model?: string | null;
  reasoning_effort?: ClawJob["reasoning_effort"];
}) => call<ClawJob>("/jobs", json("POST", job));
export const previewClawSchedule = (schedule: string) =>
  call<ClawSchedulePreview>("/schedule/preview", json("POST", { schedule }));
export const getClawJobRuns = (slug: string) =>
  call<{ runs: ClawRun[] }>(`/jobs/${encodeURIComponent(slug)}/runs?limit=50`);
export const clawJobAction = (slug: string, action: "run" | "pause" | "resume" | "stop" | "complete") =>
  call<{ message: string }>(`/jobs/${encodeURIComponent(slug)}/${action}`, json("POST"));
export const patchClawJob = (
  slug: string,
  patch: {
    deliver?: ClawJob["deliver"];
    timeout_minutes?: number;
    schedule?: string;
    goal?: string;
    model?: string | null;
    reasoning_effort?: ClawJob["reasoning_effort"];
  },
) => call<ClawJob>(`/jobs/${encodeURIComponent(slug)}`, json("PATCH", patch));
export const deleteClawJob = (slug: string) =>
  call<{ message: string }>(`/jobs/${encodeURIComponent(slug)}`, json("DELETE"));

export const listClawMadeFiles = () => call<{ files: ClawMadeFile[] }>("/made-files");
export const listClawFiles = () => call<{ files: ClawMemoryFile[] }>("/files");
export const getClawFile = (name: string) =>
  call<{ name: string; text: string; etag: string; cap: number | null }>(
    `/files/${encodeURIComponent(name)}`,
  );
export const saveClawFile = (name: string, text: string, etag: string | null) =>
  call<{ etag: string }>(`/files/${encodeURIComponent(name)}`, json("PUT", { text, etag }));

export const decideClawApproval = (key: string, decision: "allow" | "deny") =>
  call<{ result: "done" | "stale" }>(`/approvals/${encodeURIComponent(key)}`, json("POST", { decision }));

export const registerBrowserHost = (hostId: string) =>
  call<{ lease_s: number }>("/browser/host", json("POST", { host_id: hostId }));
export const unregisterBrowserHost = (hostId: string, keepalive = false) =>
  authFetch(`${CLAW_API}/browser/host/${encodeURIComponent(hostId)}`, {
    method: "DELETE",
    keepalive,
  }).then(() => undefined);
export const askBrowserQuestion = (question: {
  host_id: string;
  question_id: number;
  ask: string;
  host: string;
  name: string;
  prompt: string;
  detail: string;
  thread_id: string | null;
}) => call<{ key: string | null; decision?: "deny" }>("/browser/questions", json("POST", question));
export const settleBrowserQuestion = (key: string, decision: "allow" | "deny" | "dismissed") =>
  call<{ ok: true }>(`/browser/questions/${encodeURIComponent(key)}/settled`, json("POST", { decision }));

export function clawWorkspaceFileUrl(path: string): string {
  return `${CLAW_API}/attachments/workspace/${path.split("/").map(encodeURIComponent).join("/")}`;
}

export function clawSentFileUrl(id: string, name: string): string {
  return `${CLAW_API}/attachments/sent/${encodeURIComponent(id)}/${encodeURIComponent(name)}`;
}
