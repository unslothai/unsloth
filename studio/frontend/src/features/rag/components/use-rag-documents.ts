// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getAuthSessionEpoch } from "@/features/auth";
import {
  consumeNativePathToken,
  type NativeIntent,
} from "@/features/native-intents";
import { folderFilePath } from "@/lib/dropped-folders";
import { toast } from "@/lib/toast";
import {
  isBackendDownForDesktopUpdate,
  isSilencedDesktopUpdateFailure,
} from "@/lib/desktop-update-activity";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  KNOWLEDGE_BASE_UPLOADS_CHANGED_EVENT,
  PROJECT_SOURCES_CHANGED_EVENT,
  PROJECT_WORK_CHANGED_EVENT,
  deleteDocument,
  deleteDocuments,
  getJob,
  knowledgeBaseUploadCount,
  noteKnowledgeBaseUpload,
  noteProjectWork,
  projectWorkCount,
  reconcileProjectFolderJobs,
  retryDocument,
  streamJobEvents,
  subscribeProjectSourcesBroadcast,
  uploadKnowledgeBaseDocument,
  uploadProjectDocument,
  uploadThreadDocument,
} from "../api/rag-api";
import { useRagAvailabilityStore } from "../api/rag-availability";
import {
  type ListedDocument,
  type RagDocument,
  type TerminalJobStatus,
  isLinkedFolderManaged,
  terminalJobStatus,
} from "../types/rag";
import { createDocumentFailures } from "../lib/document-failures";
import { UNREAD_PAGES_HELP, unreadPagesNote } from "./source-folder-copy";
import { resolveVisionOverrides } from "./vision-overrides";

export interface TrackedDocument extends RagDocument {
  progress?: number | null;
  stage?: string | null;
}

const FOLDER_RECONCILE_INTERVAL_MS = 30_000;

export type RagUploadItem =
  | { kind: "file"; file: File }
  | {
      kind: "native";
      token: string;
      name: string;
      sizeBytes?: number | null;
      modifiedMs?: number | null;
    };

export function fileItems(files: FileList | File[]): RagUploadItem[] {
  return Array.from(files).map((file) => ({ kind: "file" as const, file }));
}

export function uploadItemFromIntent(intent: NativeIntent): RagUploadItem {
  return {
    kind: "native",
    token: intent.path.token,
    name: intent.displayLabel,
    sizeBytes: intent.path.sizeBytes,
    modifiedMs: intent.path.modifiedMs,
  };
}

export function sameDocument(a: TrackedDocument, b: TrackedDocument): boolean {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  for (const key of keys) {
    const [x, y] = [a, b].map((doc) => {
      const value = doc[key as keyof TrackedDocument];
      return Array.isArray(value) ? value.join() : value;
    });
    if (x !== y) return false;
  }
  return true;
}

function itemName(item: RagUploadItem): string {
  return item.kind === "file"
    ? (folderFilePath(item.file) ?? item.file.name)
    : item.name;
}

function itemSignature(item: RagUploadItem): string {
  if (item.kind === "file") {
    return `${itemName(item)}|${item.file.size}|${item.file.lastModified}`;
  }
  if (item.sizeBytes == null || item.modifiedMs == null) {
    return `${item.name}|native|${item.token}`;
  }
  return `${item.name}|${item.sizeBytes}|${item.modifiedMs}`;
}

export type RagDocumentScope =
  | { type: "kb"; kbId: string }
  | { type: "thread"; threadId: string; temporary?: boolean }
  | { type: "project"; projectId: string };

type Lister = () => Promise<ListedDocument[]>;
export type DocumentFailureHandler = (filename: string, scope: RagDocumentScope | null, id: string) => void;

const REFRESH_RETRIES = 3;
// The list, read anyway, has the news of the files behind these.
const POLLED_JOBS = 8;

// One job at a time: a stream per file would take the next page's connections.
let leftJobs = Promise.resolve();

function reportFailureAfterLeaving(
  jobId: string,
  filename: string,
  session: number,
): void {
  leftJobs = leftJobs.then(async () => {
    try {
      while (session === getAuthSessionEpoch()) {
        const job = await getJob(jobId);
        if (session !== getAuthSessionEpoch()) return;
        const status = terminalJobStatus(job.status);
        if (status === "failed") {
          toast.error(`Couldn't index ${filename}`, {
            description: job.error ?? "Indexing failed",
          });
        }
        if (status) return;
        await new Promise((resolve) => setTimeout(resolve, 3000));
      }
    } catch {
      // Deleted meanwhile, or the server is gone.
    }
  });
}

export function useRagDocuments(
  scope: RagDocumentScope | null,
  lister: Lister,
  { keepFailed = false, onFailed }: { keepFailed?: boolean; onFailed?: DocumentFailureHandler } = {},
) {
  const [documents, setDocuments] = useState<TrackedDocument[]>([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const trackedJobs = useRef<Map<string, AbortController>>(new Map());
  /** Per document, its job past POLLED_JOBS: called with true to ask now. */
  const waitingJobs = useRef<Map<string, (ask: boolean) => void>>(new Map());
  const documentsRef = useRef<TrackedDocument[]>([]);
  useEffect(() => {
    documentsRef.current = documents;
  }, [documents]);
  const onFailedRef = useRef<((filename: string, id: string) => void) | undefined>(undefined);
  useEffect(() => {
    onFailedRef.current = onFailed && ((filename, id) => onFailed(filename, scope, id));
  }, [onFailed, scope]);
  const failures = useRef<ReturnType<typeof createDocumentFailures> | null>(null);
  const sigByDocId = useRef<Map<string, string>>(new Map());
  // Files only: a native drop's path token is spent on first use.
  const retryItems = useRef<Map<string, RagUploadItem>>(new Map());
  // Docs completed with 0 chunks may be re-uploaded; the backend re-ingests them.
  const sigBlocksReupload = useCallback((sig: string) => {
    const ids = new Set<string>();
    for (const [id, s] of sigByDocId.current) if (s === sig) ids.add(id);
    if (ids.size === 0) return false;
    const docs = documentsRef.current.filter((d) => ids.has(d.id));
    if (docs.length === 0) return false;
    return docs.some((d) => d.status !== "completed" || (d.numChunks ?? 0) > 0);
  }, []);
  const replacing = useRef<Map<string, string>>(new Map());
  // A list read while a delete runs still has these rows.
  const removing = useRef<Set<string>>(new Set());
  const uploadInFlightRef = useRef(false);
  const materializedKeyRef = useRef<string | null>(null);
  const uploadGenerationRef = useRef(0);
  const activeUploadsRef = useRef(new Set<object>());
  useEffect(
    () => () => {
      uploadGenerationRef.current += 1;
      activeUploadsRef.current.clear();
      uploadInFlightRef.current = false;
      for (const controller of trackedJobs.current.values()) controller.abort();
      trackedJobs.current.clear();
    },
    [],
  );
  // A stale list would drop the indexing state that gates sends.
  const refreshSeq = useRef(0);
  const refreshInFlight = useRef(false);

  const scopeKey = scope
    ? scope.type === "kb"
      ? `kb:${scope.kbId}`
      : scope.type === "project"
        ? `project:${scope.projectId}`
        : `thread:${scope.threadId}`
    : null;
  const prevScopeKeyRef = useRef<string | null>(null);
  const liveScopeKeyRef = useRef<string | null>(scopeKey);
  useEffect(() => {
    liveScopeKeyRef.current = scopeKey;
  }, [scopeKey]);

  const refreshRef = useRef<(opts: { quiet: boolean; silentErrors: boolean }) => unknown>(() => {});
  const patchDoc = useCallback(
    (documentId: string, patch: Partial<TrackedDocument>) => {
      setDocuments((rows) => {
        const was = rows.find((row) => row.id === documentId);
        if (!was) return rows;
        const next = { ...was, ...patch };
        return sameDocument(was, next)
          ? rows
          : rows.map((row) => (row === was ? next : row));
      });
    },
    [],
  );

  const trackJob = useCallback(
    (jobId: string, documentId: string, filename: string) => {
      if (trackedJobs.current.has(jobId)) return;
      (failures.current ??= createDocumentFailures()).started(documentId, jobId);
      const controller = new AbortController();
      trackedJobs.current.set(jobId, controller);
      const session = getAuthSessionEpoch();
      controller.signal.addEventListener("abort", () =>
        reportFailureAfterLeaving(jobId, filename, session),
      );
      const generation = uploadGenerationRef.current;
      const stale = () =>
        controller.signal.aborted || generation !== uploadGenerationRef.current;
      const forget = () => {
        if (trackedJobs.current.get(jobId) === controller)
          trackedJobs.current.delete(jobId);
      };

      const finish = (
        status: TerminalJobStatus,
        error?: string | null,
        numChunks?: number | null,
        unreadPages?: number[],
      ) => {
        if (stale()) return forget();
        const replaced = replacing.current.delete(documentId);
        if (status !== "failed") retryItems.current.delete(documentId);
        if (status === "cancelled") {
          sigByDocId.current.delete(documentId);
          setDocuments((rows) => rows.filter((row) => row.id !== documentId));
        } else if (status === "failed") {
          if (failures.current?.failed(documentId)) onFailedRef.current?.(filename, documentId);
          sigByDocId.current.delete(documentId);
          patchDoc(documentId, {
            status: "failed",
            error: error ?? "Indexing failed",
            progress: null,
          });
          toast.error(`Couldn't index ${filename}`, {
            description: error ?? "Indexing failed",
          });
        } else {
          patchDoc(documentId, {
            status,
            error: null,
            progress: 1,
            ...(numChunks != null ? { numChunks } : {}),
            ...(unreadPages ? { unreadPages } : {}),
          });
          if (unreadPages?.length) {
            toast.warning(`${filename}: ${unreadPagesNote(unreadPages)}`, {
              description: UNREAD_PAGES_HELP,
            });
          }
        }
        if (replaced || (status === "failed" && refreshInFlight.current)) {
          void refreshRef.current({ quiet: true, silentErrors: true });
        }
        forget();
      };

      (async () => {
        try {
          for await (const ev of streamJobEvents(jobId, controller.signal)) {
            if (stale()) return forget();
            if (ev.type === "progress") {
              patchDoc(documentId, {
                status: "running",
                progress: ev.progress ?? null,
                stage: ev.stage ?? null,
              });
            } else if (ev.type === "complete") {
              finish("completed", null, ev.num_chunks, ev.unread_pages);
              return;
            } else if (ev.type === "error") {
              finish(
                ev.stage === "cancelled" ? "cancelled" : "failed",
                ev.error ?? "Indexing failed",
              );
              return;
            }
          }
          if (stale()) return forget();
          const job = await getJob(jobId, controller.signal);
          const terminal = terminalJobStatus(job.status);
          if (terminal) {
            finish(terminal, job.error, job.numChunks, job.unreadPages);
            return;
          }
        } catch {
          if (stale()) {
            forget();
            return;
          }
        }
        try {
          for (let asked = false; !stale(); asked = true) {
            while (asked && [...trackedJobs.current.keys()].indexOf(jobId) >= POLLED_JOBS) {
              const ask = await new Promise<boolean>((resolve) => {
                waitingJobs.current.set(documentId, resolve);
                setTimeout(resolve, 1500, false);
              });
              if (ask || stale()) break;
            }
            if (stale()) return;
            waitingJobs.current.delete(documentId);
            const job = await getJob(jobId, controller.signal);
            if (stale()) return forget();
            const terminal = terminalJobStatus(job.status);
            if (terminal) {
              return finish(
                terminal,
                terminal === "failed"
                  ? (job.error ?? "Indexing failed")
                  : job.error,
                job.numChunks,
                job.unreadPages,
              );
            }
            patchDoc(documentId, {
              status: job.status === "running" ? "running" : "pending",
              progress: job.progress ?? null,
              stage: job.stage ?? null,
            });
            await new Promise((r) => setTimeout(r, 1500));
          }
        } catch {
          // A list refresh can restart tracking after a request fails.
        } finally {
          waitingJobs.current.delete(documentId);
          forget();
        }
      })();
    },
    [patchDoc],
  );

  /** A superseded request returns true. */
  const refresh = useCallback(
    async (opts?: { quiet?: boolean; silentErrors?: boolean }) => {
      if (!scopeKey) return true;
      const downWhenIssued = isBackendDownForDesktopUpdate();
      const requestId = ++refreshSeq.current;
      refreshInFlight.current = true;
      if (!opts?.quiet) setLoading(true);
      try {
        const listed = await lister();
        const superseded = new Set(replacing.current.values());
        const rows = listed.filter(
          (row) =>
            !superseded.has(row.id) &&
            !removing.current.has(row.id) &&
            (row.status !== "failed" ||
              retryItems.current.has(row.id) ||
              (keepFailed && !isLinkedFolderManaged(row))),
        );
        if (refreshSeq.current !== requestId) return true;
        const failed = (failures.current ??= createDocumentFailures()).listed(listed);
        if (failed) onFailedRef.current?.(failed.filename, failed.id);
        const waiting = new Map(waitingJobs.current);
        for (const row of listed) {
          if (row.status === "completed" || row.status === "failed") waiting.get(row.id)?.(true);
        }
        setDocuments((prev) => {
          const prevById = new Map(prev.map((p) => [p.id, p]));
          const merged = rows.map(({ job, ...row }) => {
            const tracked = prevById.get(row.id);
            const seen = job && waiting.has(row.id) ? job : tracked;
            const next =
              seen && seen.progress != null && row.status !== "completed"
                ? { ...row, progress: seen.progress, stage: seen.stage }
                : row;
            return tracked && sameDocument(tracked, next) ? tracked : next;
          });
          const serverIds = new Set(rows.map((row) => row.id));
          const pendingLocal = prev.filter(
            (row) =>
              !serverIds.has(row.id) &&
              (row.id.startsWith("pending_") ||
                (row.status === "failed" && retryItems.current.has(row.id))),
          );
          const next = [...merged, ...pendingLocal];
          return next.length === prev.length &&
            next.every((row, i) => row === prev[i])
            ? prev
            : next;
        });
        return true;
      } catch (err) {
        if (refreshSeq.current !== requestId) return true;
        if (isSilencedDesktopUpdateFailure(err, downWhenIssued)) return false;
        if (
          !opts?.silentErrors &&
          !useRagAvailabilityStore.getState().isUnavailable()
        ) {
          toast.error("Failed to load documents", {
            description: err instanceof Error ? err.message : String(err),
          });
        }
        return false;
      } finally {
        if (refreshSeq.current === requestId) {
          refreshInFlight.current = false;
          setLoading(false);
        }
      }
    },
    [scopeKey, lister, keepFailed],
  );
  useEffect(() => {
    refreshRef.current = refresh;
  }, [refresh]);

  const loadProjectSources = useCallback(
    async (projectId: string, opts?: { quiet?: boolean }) => {
      const startedFor = `project:${projectId}`;
      noteProjectWork(projectId, 1);
      try {
        for (let attempt = 0; attempt < REFRESH_RETRIES; attempt += 1) {
          const last = attempt === REFRESH_RETRIES - 1;
          if (await refresh({ quiet: opts?.quiet, silentErrors: !last })) return;
          if (last) break;
          await new Promise((resolve) =>
            setTimeout(resolve, 1000 * (attempt + 1)),
          );
          // A retry after navigation would publish the old scope's list into the new one.
          if (liveScopeKeyRef.current !== startedFor) return;
        }
      } finally {
        noteProjectWork(projectId, -1);
      }
    },
    [refresh],
  );

  useEffect(() => {
    const jobs = trackedJobs.current;
    const prev = prevScopeKeyRef.current;
    prevScopeKeyRef.current = scopeKey;
    const materialized = materializedKeyRef.current;
    if (scopeKey !== null) materializedKeyRef.current = null;
    const leftForAnotherChat =
      prev === null &&
      scopeKey !== null &&
      !uploadInFlightRef.current &&
      (jobs.size > 0 || materialized !== null) &&
      materialized !== scopeKey;
    if ((prev !== null && prev !== scopeKey) || leftForAnotherChat) {
      for (const controller of jobs.values()) controller.abort();
      jobs.clear();
      sigByDocId.current.clear();
      refreshSeq.current += 1;
      uploadGenerationRef.current += 1;
      activeUploadsRef.current.clear();
      uploadInFlightRef.current = false;
      retryItems.current.clear();
      replacing.current.clear();
      failures.current = null;
      setUploading(false);
      // Keep synchronous so StrictMode's effect replay cannot cancel the only refresh.
      setDocuments([]);
      if (scope) {
        // eslint-disable-next-line react-hooks/set-state-in-effect
        void (scope.type === "project"
          ? loadProjectSources(scope.projectId)
          : refresh());
      } else {
        // Left set, the composer reads the list as unknown and holds every send.
        refreshInFlight.current = false;
        // eslint-disable-next-line react-hooks/set-state-in-effect
        setLoading(false);
      }
    } else if (prev === null && scope && !uploadInFlightRef.current) {
      void (scope.type === "project"
        ? loadProjectSources(scope.projectId)
        : refresh());
    }
    return () => {
      // Keep tracking mid-upload: React can commit the new thread id after the POST returns.
      if (uploadInFlightRef.current || scopeKey === null) return;
      for (const controller of jobs.values()) controller.abort();
      jobs.clear();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scopeKey]);

  // Per-doc SSE may never finish under HTTP/1.1 connection caps, so poll the list.
  const [workElsewhere, setWorkElsewhere] = useState(0);
  const workScopeId = scope?.type === "project" ? scope.projectId : null;
  useEffect(() => {
    if (!workScopeId) {
      setWorkElsewhere(0);
      return;
    }
    const read = () => setWorkElsewhere(projectWorkCount(workScopeId));
    read();
    window.addEventListener(PROJECT_WORK_CHANGED_EVENT, read);
    void reconcileProjectFolderJobs(workScopeId);
    const reconcile = setInterval(() => {
      void reconcileProjectFolderJobs(workScopeId, { quiet: true });
    }, FOLDER_RECONCILE_INTERVAL_MS);
    subscribeProjectSourcesBroadcast();
    return () => {
      clearInterval(reconcile);
      window.removeEventListener(PROJECT_WORK_CHANGED_EVENT, read);
    };
  }, [workScopeId]);

  const [uploadsElsewhere, setUploadsElsewhere] = useState(0);
  const uploadScopeId =
    scope?.type === "kb"
      ? scope.kbId
      : scope?.type === "thread"
        ? scope.threadId
        : null;
  useEffect(() => {
    const read = () =>
      setUploadsElsewhere(
        uploadScopeId ? knowledgeBaseUploadCount(uploadScopeId) : 0,
      );
    read();
    if (!uploadScopeId) return;
    let live = true;
    let latest = 0;
    const onChanged = async (event: Event) => {
      if ((event as CustomEvent<{ kbId?: string }>).detail?.kbId !== uploadScopeId)
        return;
      const ticket = ++latest;
      if (knowledgeBaseUploadCount(uploadScopeId) > 0) return read();
      for (let attempt = 0; attempt < REFRESH_RETRIES; attempt += 1) {
        const requestId = refreshSeq.current + 1;
        const ok = await refresh({ quiet: true, silentErrors: true });
        if (!live || ticket !== latest) return;
        if (
          (ok && refreshSeq.current === requestId) ||
          attempt === REFRESH_RETRIES - 1
        )
          break;
        await new Promise((resolve) => setTimeout(resolve, 1000 * (attempt + 1)));
        if (!live || ticket !== latest) return;
      }
      read();
    };
    window.addEventListener(KNOWLEDGE_BASE_UPLOADS_CHANGED_EVENT, onChanged);
    return () => {
      live = false;
      window.removeEventListener(KNOWLEDGE_BASE_UPLOADS_CHANGED_EVENT, onChanged);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [uploadScopeId]);

  const hasIndexing =
    workElsewhere > 0 ||
    uploadsElsewhere > 0 ||
    documents.some((d) => d.status === "pending" || d.status === "running");
  useEffect(() => {
    if (!scopeKey || !hasIndexing) return;
    // Skip while a refresh is in flight, or a slow list never publishes.
    const id = setInterval(() => {
      if (!refreshInFlight.current) {
        void refresh({ quiet: true });
      }
    }, 4000);
    return () => clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scopeKey, hasIndexing]);

  const projectScopeId = scope?.type === "project" ? scope.projectId : null;
  useEffect(() => {
    if (!projectScopeId) return;
    const onChanged = (event: Event) => {
      const changed = (event as CustomEvent<{ projectId?: string }>).detail
        ?.projectId;
      if (changed !== projectScopeId) return;
      void loadProjectSources(projectScopeId, { quiet: true });
    };
    subscribeProjectSourcesBroadcast();
    window.addEventListener(PROJECT_SOURCES_CHANGED_EVENT, onChanged);
    return () =>
      window.removeEventListener(PROJECT_SOURCES_CHANGED_EVENT, onChanged);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectScopeId]);

  const uploadOne = useCallback(
    async (
      item: RagUploadItem,
      activeScope: RagDocumentScope,
      tempId: string,
      generation: number,
      session: number,
    ): Promise<boolean> => {
      const name = itemName(item);
      const cancelled = () =>
        session !== getAuthSessionEpoch() ||
        (activeScope.type === "thread" &&
          activeScope.temporary === true &&
          generation !== uploadGenerationRef.current);
      try {
        const { ocr, caption } = await resolveVisionOverrides();
        // Leases are short-lived: mint one per upload, not at drop time.
        const file =
          item.kind === "file"
            ? item.file
            : {
                nativePathLease: (
                  await consumeNativePathToken(item.token, "attach")
                ).nativePathLease,
              };
        if (cancelled()) return false;
        const result =
          activeScope.type === "kb"
            ? await uploadKnowledgeBaseDocument(
                activeScope.kbId,
                file,
                ocr,
                caption,
              )
            : activeScope.type === "project"
              ? await uploadProjectDocument(
                  activeScope.projectId,
                  file,
                  ocr,
                  caption,
                )
              : await uploadThreadDocument(
                  activeScope.threadId,
                  file,
                  ocr,
                  caption,
                );
        if (generation !== uploadGenerationRef.current) {
          reportFailureAfterLeaving(result.jobId, result.filename || name, session);
          return true;
        }
        sigByDocId.current.set(result.documentId, itemSignature(item));
        if (item.kind === "file") retryItems.current.set(result.documentId, item);
        setDocuments((rows) =>
          rows.some((row) => row.id === result.documentId)
            ? rows.filter((row) => row.id !== tempId)
            : rows.map((row) =>
                row.id === tempId
                  ? {
                      ...row,
                      id: result.documentId,
                      filename: result.filename || row.filename,
                      status: "running",
                    }
                  : row,
              ),
        );
        trackJob(result.jobId, result.documentId, result.filename || name);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (generation !== uploadGenerationRef.current) {
          const { status } = err as { status?: number };
          if (cancelled() || status === 404 || status === 409) {
            return false;
          }
        } else {
          onFailedRef.current?.(name, tempId);
          if (item.kind === "file") {
            retryItems.current.set(tempId, item);
            patchDoc(tempId, { status: "failed", error: message, progress: null });
          } else {
            setDocuments((rows) => rows.filter((row) => row.id !== tempId));
          }
        }
        toast.error(`Couldn't upload ${name}`, { description: message });
      }
      return true;
    },
    [trackJob, patchDoc],
  );

  const upload = useCallback(
    async (
      files: FileList | File[] | RagUploadItem[],
      overrideScope?:
        | RagDocumentScope
        | Promise<RagDocumentScope | null>
        | (() => Promise<RagDocumentScope | null>),
    ) => {
      const generation = uploadGenerationRef.current;
      const session = getAuthSessionEpoch();
      const uploadToken = {};
      activeUploadsRef.current.add(uploadToken);
      // Set before awaiting the thread id so the scope-change effect keeps tracking.
      uploadInFlightRef.current = true;
      setUploading(true);
      const knownScope =
        overrideScope instanceof Promise || typeof overrideScope === "function"
          ? null
          : (overrideScope ?? scope);
      const uploadingProjectId =
        knownScope?.type === "project" ? knownScope.projectId : null;
      if (uploadingProjectId) {
        noteProjectWork(uploadingProjectId, 1);
      }
      let uploadingId = knownScope?.type === "kb" ? knownScope.kbId : null;
      if (uploadingId) {
        noteKnowledgeBaseUpload(uploadingId, 1);
      }
      try {
        const fresh: Array<{ tempId: string; item: RagUploadItem }> = [];
        const entries: Array<File | RagUploadItem> = Array.isArray(files)
          ? files
          : Array.from(files);
        for (const entry of entries) {
          const item: RagUploadItem =
            entry instanceof File ? { kind: "file", file: entry } : entry;
          if (sigBlocksReupload(itemSignature(item))) {
            continue;
          }
          fresh.push({
            tempId: `pending_${Math.random().toString(36).slice(2)}`,
            item,
          });
        }
        if (fresh.length === 0) return;
        setDocuments((rows) => [
          ...rows,
          ...fresh.map(({ tempId, item }) => ({
            id: tempId,
            filename: itemName(item),
            status: "pending" as const,
            managed: false,
            progress: null,
          })),
        ]);

        let activeScope: RagDocumentScope | null;
        try {
          activeScope =
            overrideScope === undefined
              ? scope
              : typeof overrideScope === "function"
                ? await overrideScope()
                : await overrideScope;
          if (!activeScope) {
            throw new Error("Could not start a chat to attach them to.");
          }
        } catch (err) {
          if (generation !== uploadGenerationRef.current) return;
          onFailedRef.current?.(itemName(fresh[0].item), fresh[0].tempId);
          const tempIds = new Set(fresh.map((f) => f.tempId));
          setDocuments((rows) => rows.filter((row) => !tempIds.has(row.id)));
          toast.error("Couldn't attach documents", {
            description: err instanceof Error ? err.message : String(err),
          });
          return;
        }

        const resolvedKey =
          activeScope.type === "kb"
            ? `kb:${activeScope.kbId}`
            : activeScope.type === "project"
              ? `project:${activeScope.projectId}`
              : `thread:${activeScope.threadId}`;
        const liveKey = liveScopeKeyRef.current;
        if (knownScope === null && liveKey !== null && liveKey !== resolvedKey) {
          const tempIds = new Set(fresh.map((f) => f.tempId));
          setDocuments((rows) => rows.filter((row) => !tempIds.has(row.id)));
          return;
        }
        if (liveKey === null) {
          materializedKeyRef.current = resolvedKey;
        }

        let endsWhenLeft = false;
        if (activeScope.type === "thread") {
          uploadingId = activeScope.threadId;
          noteKnowledgeBaseUpload(uploadingId, 1);
          endsWhenLeft = activeScope.temporary === true;
        }

        for (const { tempId, item } of fresh) {
          if (endsWhenLeft && generation !== uploadGenerationRef.current) return;
          if (!(await uploadOne(item, activeScope, tempId, generation, session)))
            return;
        }
      } finally {
        activeUploadsRef.current.delete(uploadToken);
        if (generation === uploadGenerationRef.current) {
          uploadInFlightRef.current = activeUploadsRef.current.size > 0;
          setUploading(uploadInFlightRef.current);
        }
        if (uploadingProjectId) {
          noteProjectWork(uploadingProjectId, -1);
        }
        if (uploadingId) {
          noteKnowledgeBaseUpload(uploadingId, -1);
        }
      }
    },
    [scope, uploadOne, sigBlocksReupload],
  );

  const removeRows = useCallback(
    async (documentIds: string[]): Promise<boolean> => {
      const prev = documents;
      const going = new Set(documentIds);
      setDocuments((rows) => rows.filter((row) => !going.has(row.id)));
      const prevRetries = new Map(retryItems.current);
      const prevSigs = new Map(sigByDocId.current);
      for (const id of documentIds) retryItems.current.delete(id);
      const stored = documentIds.filter((id) => !id.startsWith("pending_"));
      if (stored.length === 0) return true;
      const removingProjectId =
        scope?.type === "project" ? scope.projectId : undefined;
      if (removingProjectId) {
        noteProjectWork(removingProjectId, 1);
      }
      const removingThreadId = scope?.type === "thread" ? scope.threadId : null;
      if (removingThreadId) {
        noteKnowledgeBaseUpload(removingThreadId, 1);
      }
      for (const id of stored) {
        sigByDocId.current.delete(id);
        removing.current.add(id);
      }
      const putBack = (ids: string[], description: string) => {
        for (const id of ids) {
          going.delete(id);
          const sig = prevSigs.get(id);
          if (sig !== undefined) sigByDocId.current.set(id, sig);
          const item = prevRetries.get(id);
          if (item !== undefined) retryItems.current.set(id, item);
        }
        setDocuments(prev.filter((row) => !going.has(row.id)));
        toast.error("Delete failed", { description });
        return false;
      };
      try {
        if (stored.length === 1) {
          await deleteDocument(stored[0], removingProjectId);
          return true;
        }
        // One that is already gone is what the user asked for.
        const refused = (
          await deleteDocuments(stored, removingProjectId)
        ).filter(({ status }) => status !== 404);
        if (refused.length === 0) return true;
        return putBack(refused.map(({ id }) => id), refused[0].detail);
      } catch (err) {
        return putBack(stored, err instanceof Error ? err.message : String(err));
      } finally {
        for (const id of stored) removing.current.delete(id);
        if (removingProjectId) {
          noteProjectWork(removingProjectId, -1);
        }
        if (removingThreadId) {
          noteKnowledgeBaseUpload(removingThreadId, -1);
        }
      }
    },
    [documents, scope],
  );

  const remove = useCallback(
    (documentId: string) => removeRows([documentId]),
    [removeRows],
  );

  const removeMany = useCallback(
    async (documentIds: string[]): Promise<void> => {
      await removeRows(documentIds);
      await refresh({ quiet: true });
    },
    [removeRows, refresh],
  );

  const canRetry = useCallback(
    (documentId: string) => {
      if (retryItems.current.has(documentId)) return true;
      const doc = documents.find((row) => row.id === documentId);
      return (
        keepFailed &&
        doc !== undefined &&
        !documentId.startsWith("pending_") &&
        !isLinkedFolderManaged(doc) &&
        (doc.status === "failed" ||
          (doc.status === "completed" && Boolean(doc.unreadPages?.length)))
      );
    },
    [documents, keepFailed],
  );

  const retry = useCallback(
    async (documentId: string) => {
      const item = retryItems.current.get(documentId);
      const doc = documentsRef.current.find((row) => row.id === documentId);
      if (item && doc?.status !== "completed") {
        if (!(await remove(documentId))) return;
        await upload([item]);
        return;
      }
      if (!doc) return;
      const generation = uploadGenerationRef.current;
      patchDoc(documentId, { status: "pending", progress: null, stage: null });
      try {
        const started = await retryDocument(documentId, await resolveVisionOverrides());
        if (generation !== uploadGenerationRef.current) return;
        if (started.documentId !== documentId) {
          replacing.current.set(started.documentId, documentId);
        }
        patchDoc(documentId, { id: started.documentId, status: "running", error: null });
        trackJob(started.jobId, started.documentId, started.filename);
      } catch (err) {
        if (generation !== uploadGenerationRef.current) return;
        patchDoc(documentId, { status: doc.status });
        toast.error(`Couldn't read ${doc.filename} again`, {
          description: err instanceof Error ? err.message : String(err),
        });
      }
    },
    [remove, upload, patchDoc, trackJob],
  );

  return {
    documents,
    loading,
    uploading,
    hasIndexing,
    refresh,
    upload,
    remove,
    removeMany,
    retry,
    canRetry,
  };
}
