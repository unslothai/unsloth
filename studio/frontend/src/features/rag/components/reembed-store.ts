// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";
import { create } from "zustand";
import { cancelReembed, getReembedStatus, startReembed } from "../api/rag-api";
import type { ReembedJob, ReembedStatus } from "../types/rag";

const POLL_MS = 1500;

interface ReembedStore {
  status: ReembedStatus | null;
  load: () => Promise<ReembedStatus | null>;
  start: () => Promise<void>;
  cancel: () => Promise<boolean>;
}

let pollTimer: ReturnType<typeof setTimeout> | null = null;
let watchedJobId: string | null = null;
let clock = 0;
/** Replies to requests sent before this may be outdated. */
let freshAfter = 0;
/** True while the shown state is known outdated. */
let reconciling = false;
/** Replies sent before this are the old account's. */
let signedOutAt = 0;

async function request<T>(
  send: () => Promise<T>,
  apply: (value: T) => void,
): Promise<boolean> {
  const sentAt = ++clock;
  try {
    const value = await send();
    const arrivedAt = ++clock;
    if (sentAt <= signedOutAt) return true;
    if (sentAt <= freshAfter) {
      reconciling = true;
      return false;
    }
    freshAfter = arrivedAt;
    reconciling = false;
    apply(value);
    return true;
  } catch (error) {
    if (sentAt <= signedOutAt) return true;
    if (watchedJobId !== null || reconciling) schedulePoll();
    throw error;
  }
}

function setJob(job: ReembedJob): void {
  useReembedStore.setState((state) => ({
    status: { staleDocuments: 0, staleArchived: 0, ...state.status, job },
  }));
  follow(job);
  if (job.status !== "running") {
    // Only status reads update stale counts.
    reconciling = true;
    void useReembedStore.getState().load();
  }
}

export const useReembedStore = create<ReembedStore>(() => ({
  status: null,
  load: async (): Promise<ReembedStatus | null> => {
    try {
      const applied = await request(getReembedStatus, (status) => {
        useReembedStore.setState({ status });
        follow(status.job);
      });
      return applied
        ? useReembedStore.getState().status
        : await useReembedStore.getState().load();
    } catch {
      return null;
    }
  },
  start: async () => {
    try {
      if (!(await request(startReembed, ({ job }) => setJob(job)))) {
        await useReembedStore.getState().load();
      }
    } catch (error) {
      markOutdated();
      toast.error(translate("settings.general.rag.reembed.startFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    }
  },
  cancel: async () => {
    try {
      if (!(await request(cancelReembed, ({ job }) => setJob(job)))) {
        await useReembedStore.getState().load();
      }
      return true;
    } catch {
      markOutdated();
      return false;
    }
  },
}));

/** A failed start or cancel may still have reached the server. */
function markOutdated(): void {
  freshAfter = ++clock;
  reconciling = true;
  schedulePoll();
}

function resetOnSignOut(): void {
  if (pollTimer !== null) clearTimeout(pollTimer);
  pollTimer = null;
  watchedJobId = null;
  reconciling = false;
  signedOutAt = ++clock;
  useReembedStore.setState({ status: null });
}

if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, resetOnSignOut);
}

function schedulePoll(): void {
  if (pollTimer !== null) clearTimeout(pollTimer);
  pollTimer = setTimeout(() => void useReembedStore.getState().load(), POLL_MS);
}

function follow(job: ReembedJob | null): void {
  if (pollTimer !== null) clearTimeout(pollTimer);
  pollTimer = null;
  if (job?.status === "running") {
    watchedJobId = job.id;
    schedulePoll();
    return;
  }
  if (!job || job.id !== watchedJobId) return;
  watchedJobId = null;
  if (job.status === "failed") {
    toast.error(translate("settings.general.rag.reembed.stopped"), {
      description: job.error ?? undefined,
    });
  } else if (job.status === "completed" && job.failed > 0) {
    toast.warning(
      translate("settings.general.rag.reembed.finishedWithFailures", {
        count: job.failed,
      }),
      { description: job.error ?? undefined },
    );
  } else if (job.status === "completed") {
    toast.success(translate("settings.general.rag.reembed.finished"));
  }
}

export function staleDescription(status: ReembedStatus): string | null {
  if (status.staleDocuments === 1) {
    return translate("settings.general.rag.reembed.staleOne");
  }
  if (status.staleDocuments > 1) {
    return translate("settings.general.rag.reembed.staleMany", {
      count: status.staleDocuments,
    });
  }
  return status.staleArchived > 0
    ? translate("settings.general.rag.reembed.staleArchived")
    : null;
}

export async function toastEmbeddingModelSaved(
  title: string,
  ready = true,
): Promise<void> {
  const status = await useReembedStore.getState().load();
  if (status === null) {
    toast.success(title, {
      description: translate("settings.general.rag.reindexWarning"),
    });
    return;
  }
  const description = staleDescription(status);
  if (!ready || description === null || status.job?.status === "running") {
    toast.success(title, description ? { description } : undefined);
    return;
  }
  toast.success(title, {
    description,
    duration: 10_000,
    action: {
      label: translate("settings.general.rag.reembed.action"),
      onClick: () => void useReembedStore.getState().start(),
    },
  });
}
