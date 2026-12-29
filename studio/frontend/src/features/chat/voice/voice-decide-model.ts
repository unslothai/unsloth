// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { useEffect, useState } from "react";

export type VoiceLoadState = "loaded" | "loading" | "not_loaded" | "error";

export interface VoiceDecisionModel {
  name: string;
  label: string;
  description: string;
  kind: "catalog" | "fine_tune" | "folder";
  path: string | null;
  available: boolean;
  unavailable_reason: string | null;
}

export interface VoiceDecisionStatus {
  current: string | null;
  source: "setting" | "env" | null;
  launch_default: string | null;
  models: VoiceDecisionModel[];
  state: VoiceLoadState;
  error: string | null;
  // False when the server has no built-in classifier source; absent on old servers.
  builtin_configured?: boolean;
}

const URL = "/api/inference/voice/decision";

export class VoiceDecisionError extends Error {
  readonly status: number | null;

  constructor(message: string, status: number | null) {
    super(message);
    this.status = status;
  }
}

// Only a 403 means "not the owner"; a 404 (an older backend), a 5xx or no response is the route being unavailable.
export interface VoiceDecisionFailure {
  ownerOnly: boolean;
  detail: string;
}

export function decisionFailure(err: unknown): VoiceDecisionFailure {
  const status = err instanceof VoiceDecisionError ? err.status : null;
  const message = err instanceof Error ? err.message : String(err);
  return {
    ownerOnly: status === 403,
    detail:
      status !== null && !message.includes(String(status))
        ? `HTTP ${status}: ${message}`
        : message,
  };
}

async function read(res: Response): Promise<VoiceDecisionStatus> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      detail = ((await res.json()) as { detail?: string }).detail ?? detail;
    } catch {}
    throw new VoiceDecisionError(detail, res.status);
  }
  return (await res.json()) as VoiceDecisionStatus;
}

export async function fetchVoiceDecision(): Promise<VoiceDecisionStatus> {
  return read(await authFetch(URL));
}

export async function setVoiceDecision(
  name: string | null,
): Promise<VoiceDecisionStatus> {
  return read(
    await authFetch(URL, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  );
}

// Voice mode ended: the backend keeps the model when another account is still talking to it.
// One id per voice mode: a decision request still in flight when it ends carries the released id and is refused.
let voiceSession = crypto.randomUUID();

export function voiceSessionHeaders(): Record<string, string> {
  return { "X-Voice-Session": voiceSession };
}

export async function releaseVoiceDecision(): Promise<void> {
  const headers = voiceSessionHeaders();
  voiceSession = crypto.randomUUID();
  await authFetch(`${URL}/release`, { method: "POST", headers }).catch(() => {});
}

const POLL_MS = 1500;

export function useVoiceDecision(refreshKey: unknown): {
  status: VoiceDecisionStatus | null;
  state: VoiceLoadState | null;
  switched: (s: VoiceDecisionStatus) => void;
  failed: VoiceDecisionFailure | null;
  reload: () => void;
} {
  const [status, setStatus] = useState<VoiceDecisionStatus | null>(null);
  const [failed, setFailed] = useState<VoiceDecisionFailure | null>(null);
  // A switch answers before its load has started, so "not loaded" right after one is still pending.
  const [pending, setPending] = useState(false);
  const [reads, setReads] = useState(0);
  const settled = status?.state === "loaded" || status?.state === "error";
  const loading = status?.state === "loading" || (pending && !settled);

  useEffect(() => {
    if (pending && settled) setPending(false);
  }, [pending, settled]);
  useEffect(() => {
    if (!pending) return;
    const timer = setTimeout(() => setPending(false), 120_000);
    return () => clearTimeout(timer);
  }, [pending]);

  useEffect(() => {
    let cancelled = false;
    fetchVoiceDecision()
      .then((s) => {
        if (!cancelled) {
          setStatus(s);
          setFailed(null);
        }
      })
      .catch((err) => {
        if (!cancelled) setFailed(decisionFailure(err));
      });
    return () => {
      cancelled = true;
    };
  }, [refreshKey, reads]);

  useEffect(() => {
    if (!loading) return;
    const timer = setInterval(() => {
      fetchVoiceDecision()
        .then(setStatus)
        .catch(() => {});
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [loading]);

  return {
    status,
    state: loading ? "loading" : (status?.state ?? null),
    switched: (s) => {
      setStatus(s);
      setPending(s.current !== null);
    },
    failed,
    reload: () => setReads((n) => n + 1),
  };
}
