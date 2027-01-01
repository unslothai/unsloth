// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ChevronLeftStandardIcon, ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { isTauri } from "@/lib/api-base";
import { FolderAddIcon } from "@/lib/folder-icons";
import { TrashIcon } from "@/lib/hugeicons-derived";
import {
  Edit03Icon,
  PlusSignIcon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { SegmentedControl } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Spinner } from "@/components/ui/spinner";
import { Textarea } from "@/components/ui/textarea";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

import {
  createKnowledgeBase,
  deleteKnowledgeBase,
  listKnowledgeBaseDocuments,
  listKnowledgeBases,
  updateKnowledgeBase,
} from "../api/rag-api";
import { useRagAvailabilityStore } from "../api/rag-availability";
import type { KnowledgeBase } from "../types/rag";
import { DocumentList } from "./document-list";
import { LinkedFoldersManager } from "./linked-folders-manager";
import { pickSourceFolder } from "./pick-source-folder";
import { SearchLanguageNotice } from "./search-language-notice";
import { RAG_LIBRARY_UPLOAD_ACCEPT } from "./source-drop-policy";
import { embeddedSummary } from "./source-folder-copy";
import { TrySearch } from "./try-search";
import { type RagUploadItem, useRagDocuments } from "./use-rag-documents";
import { useSourceDrop } from "./use-source-drop";
import { useUploadQueue } from "./use-upload-queue";

type View =
  | { kind: "list" }
  | { kind: "create" }
  | { kind: "edit"; kb: KnowledgeBase }
  | { kind: "documents"; kb: KnowledgeBase; uploads?: RagUploadItem[] };

export interface KnowledgeBaseFocus {
  kbId: string | null;
  uploads?: RagUploadItem[];
}

export interface KnowledgeBaseDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  focus?: KnowledgeBaseFocus | null;
  /** Without a Radix trigger, focus would land on the body on close. */
  onCloseAutoFocus?: (event: Event) => void;
}

export function KnowledgeBaseDialog({
  open,
  onOpenChange,
  focus = null,
  onCloseAutoFocus,
}: KnowledgeBaseDialogProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <KnowledgeBaseManager
        open={open}
        focus={focus}
        frame={(content) => (
          <DialogContent className="max-w-2xl sm:max-w-2xl" onCloseAutoFocus={onCloseAutoFocus}>
            {content}
          </DialogContent>
        )}
        renderHeader={(title, description) => (
          <DialogHeader>
            <DialogTitle>{title}</DialogTitle>
            <DialogDescription>{description}</DialogDescription>
          </DialogHeader>
        )}
      />
    </Dialog>
  );
}

export interface KnowledgeBaseManagerProps {
  open: boolean;
  focus?: KnowledgeBaseFocus | null;
  renderHeader: (title: string, description: string, inKnowledgeBase: boolean) => ReactNode;
  /** Wraps everything but the delete confirmation; the dialog passes DialogContent. */
  frame?: (content: ReactNode) => ReactNode;
  listFooter?: ReactNode;
}

export function KnowledgeBaseManager({
  open,
  focus = null,
  renderHeader,
  frame = (content) => content,
  listFooter,
}: KnowledgeBaseManagerProps) {
  const [kbs, setKbs] = useState<KnowledgeBase[]>([]);
  const [loading, setLoading] = useState(false);
  const [view, setView] = useState<View>({ kind: "list" });
  const handoffRef = useRef<RagUploadItem[]>([]);
  const handedFocusRef = useRef<KnowledgeBaseFocus | null>(null);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [saving, setSaving] = useState(false);
  const [confirmingDelete, setConfirmingDelete] = useState<KnowledgeBase | null>(
    null,
  );
  const ragUnavailable = useRagAvailabilityStore((s) => s.isUnavailable());
  const ragUnavailableReason = useRagAvailabilityStore((s) =>
    s.unavailableReason(),
  );
  const ragUnavailableHint = ragUnavailable
    ? (ragUnavailableReason ?? undefined)
    : undefined;

  const refreshSeq = useRef(0);
  const refresh = useCallback(async (quiet = false): Promise<KnowledgeBase[] | null> => {
    // Only the newest answer is shown: an older one could still list a base deleted since.
    const requestId = ++refreshSeq.current;
    if (!quiet) setLoading(true);
    try {
      const rows = await listKnowledgeBases();
      if (requestId === refreshSeq.current) setKbs(rows);
      return rows;
    } catch (err) {
      if (!quiet) {
        toast.error("Failed to load knowledge bases", {
          description: err instanceof Error ? err.message : String(err),
        });
      }
      return null;
    } finally {
      if (requestId === refreshSeq.current) setLoading(false);
    }
  }, []);

  const embedding =
    open && view.kind === "list" && kbs.some((kb) => (kb.indexingCount ?? 0) > 0);
  // Re-armed by each poll's end, not by new rows, so a failed poll still schedules the next.
  const [pollRound, setPollRound] = useState(0);
  useEffect(() => {
    if (!embedding) return;
    const timer = window.setTimeout(() => {
      void refresh(true).finally(() => setPollRound((n) => n + 1));
    }, 3000);
    return () => window.clearTimeout(timer);
  }, [embedding, pollRound, refresh]);

  const wasOpenRef = useRef(false);
  useEffect(() => {
    if (!open) {
      handoffRef.current = [];
      handedFocusRef.current = null;
      wasOpenRef.current = false;
      return;
    }
    const wasOpen = wasOpenRef.current;
    wasOpenRef.current = true;
    // StrictMode runs this twice for the same handoff.
    if (focus !== handedFocusRef.current) {
      handedFocusRef.current = focus;
      handoffRef.current = [...handoffRef.current, ...(focus?.uploads ?? [])];
    }
    const uploads = handoffRef.current;
    let cancelled = false;
    // Unmounting the KB view would abandon the rest of a batch still uploading there.
    setView((current) =>
      wasOpen &&
      focus &&
      current.kind === "documents" &&
      current.kb.id === focus.kbId
        ? {
            kind: "documents",
            kb: current.kb,
            uploads: uploads.length ? uploads : undefined,
          }
        : { kind: "list" },
    );
    void refresh().then((rows) => {
      if (cancelled || !focus) return;
      const kb = rows?.find((row) => row.id === focus.kbId);
      if (!kb) {
        if (uploads.length && rows && !focus.kbId) {
          toast.info("Open a knowledge base below and the files go there.");
        } else if (uploads.length && rows) {
          toast.error("Knowledge base not found", {
            description: "Open or create one below and the files go there.",
          });
        }
        return;
      }
      setView({
        kind: "documents",
        kb,
        uploads: uploads.length ? uploads : undefined,
      });
    });
    return () => {
      cancelled = true;
    };
  }, [open, focus, refresh]);

  function startCreate() {
    setName("");
    setDescription("");
    setView({ kind: "create" });
  }

  function startEdit(kb: KnowledgeBase) {
    setName(kb.name);
    setDescription(kb.description ?? "");
    setView({ kind: "edit", kb });
  }

  function backToList() {
    setView({ kind: "list" });
    // Counts move while documents index in the view just left.
    void refresh(true);
  }

  function openDocuments(kb: KnowledgeBase) {
    const uploads = handoffRef.current;
    setView({
      kind: "documents",
      kb,
      uploads: uploads.length ? uploads : undefined,
    });
  }

  const takeUploads = useCallback(() => {
    handoffRef.current = [];
    setView((current) =>
      current.kind === "documents" && current.uploads
        ? { kind: "documents", kb: current.kb }
        : current,
    );
  }, []);

  async function submitForm() {
    // The form is reachable by keyboard and the verdict can land while it is open.
    if (ragUnavailable) {
      toast.error("Knowledge bases are unavailable", {
        description: ragUnavailableReason ?? undefined,
      });
      return;
    }
    const trimmed = name.trim();
    if (!trimmed) {
      toast.error("Name is required");
      return;
    }
    setSaving(true);
    try {
      let createdId: string | null = null;
      if (view.kind === "edit") {
        await updateKnowledgeBase(view.kb.id, {
          name: trimmed,
          description: description.trim(),
        });
        toast.success("Knowledge base updated");
      } else {
        createdId = (
          await createKnowledgeBase({
            name: trimmed,
            description: description.trim() || undefined,
          })
        ).id;
        toast.success("Knowledge base created");
      }
      const created = (await refresh())?.find((row) => row.id === createdId);
      if (created) openDocuments(created);
      else setView({ kind: "list" });
    } catch (err) {
      toast.error("Save failed", {
        description: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setSaving(false);
    }
  }

  async function removeKb(kb: KnowledgeBase) {
    try {
      await deleteKnowledgeBase(kb.id);
      await refresh();
    } catch (err) {
      toast.error("Delete failed", {
        description: err instanceof Error ? err.message : String(err),
      });
    }
  }

  const showForm = view.kind === "create" || view.kind === "edit";

  return (
    <>
      {frame(
        <>
          {renderHeader(
            view.kind === "documents" ? view.kb.name : "Knowledge bases",
            view.kind === "documents"
              ? "Files that chat can search and cite."
              : "Group documents into a reusable knowledge base for chat retrieval.",
            view.kind === "documents",
          )}

          {view.kind === "documents" ? (
            <KnowledgeBaseDocuments
              kb={view.kb}
              uploads={view.uploads}
              onUploadsStarted={takeUploads}
              onBack={backToList}
            />
          ) : showForm ? (
            <div className="flex flex-col gap-4">
              <div className="grid gap-2">
                <Label htmlFor="kb-name">Name</Label>
                <Input
                  id="kb-name"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g. Product docs"
                />
              </div>
              <div className="grid gap-2">
                <Label htmlFor="kb-description">Description</Label>
                <Textarea
                  id="kb-description"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="Optional. What this knowledge base contains."
                  rows={3}
                />
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <Button variant="ghost" onClick={backToList} disabled={saving}>
                  Cancel
                </Button>
                <Button onClick={submitForm} disabled={saving || ragUnavailable}>
                  {saving ? <Spinner /> : null}
                  {view.kind === "edit" ? "Save changes" : "Create"}
                </Button>
              </div>
            </div>
          ) : (
            <div className="flex min-w-0 flex-col gap-3">
              <div className="flex justify-end">
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={startCreate}
                  disabled={ragUnavailable}
                  title={ragUnavailableHint}
                >
                  <HugeiconsIcon icon={PlusSignIcon} className="size-3.5" />
                  New knowledge base
                </Button>
              </div>
              {loading ? (
                <div className="flex justify-center py-6">
                  <Spinner />
                </div>
              ) : ragUnavailable ? (
                // An empty list on this host is not an empty store, so say which one it is.
                <div className="rounded-xl border border-dashed px-4 py-6 text-center text-sm text-muted-foreground">
                  {ragUnavailableReason ?? "Knowledge bases are unavailable."}
                </div>
              ) : kbs.length === 0 ? (
                <div className="rounded-xl border border-dashed py-6 text-center text-sm text-muted-foreground">
                  No knowledge bases yet.
                </div>
              ) : (
                <ul className="flex max-h-[60dvh] flex-col divide-y overflow-y-auto scroll-rounded rounded-xl border">
                  {kbs.map((kb) => (
                    <li
                      key={kb.id}
                      className="flex items-center justify-between gap-3 px-3 py-2"
                    >
                      <button
                        type="button"
                        onClick={() => openDocuments(kb)}
                        title="Open to add or remove documents"
                        className="-my-1 -ml-2 flex min-w-0 flex-1 items-center gap-2 rounded-md px-2 py-1 text-left transition-colors hover:bg-muted/60 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                      >
                        <span className="block min-w-0 flex-1">
                          <span className="block truncate font-medium">
                            {kb.name}
                          </span>
                          <span className="block truncate text-xs text-muted-foreground">
                            {kb.documentCount ?? 0} document
                            {(kb.documentCount ?? 0) === 1 ? "" : "s"}
                            {embeddedSummary(kb)}
                            {kb.failedCount ? (
                              <span className="text-destructive">
                                {` · ${kb.failedCount} failed`}
                              </span>
                            ) : null}
                            {kb.description ? ` · ${kb.description}` : ""}
                          </span>
                        </span>
                        <HugeiconsIcon
                          icon={ChevronRightStandardIcon}
                          strokeWidth={1.5}
                          className="size-3.5 shrink-0 text-muted-foreground"
                        />
                      </button>
                      <div className="flex items-center gap-1">
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          onClick={() => startEdit(kb)}
                          aria-label="Rename knowledge base"
                        >
                          <HugeiconsIcon icon={Edit03Icon} className="size-3.5" />
                        </Button>
                        <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          onClick={() => setConfirmingDelete(kb)}
                          aria-label="Delete knowledge base"
                        >
                          <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
                        </Button>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
          {view.kind === "list" ? listFooter : null}
        </>,
      )}
      <AlertDialog
        open={confirmingDelete !== null}
        onOpenChange={(next) => {
          if (!next) setConfirmingDelete(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete knowledge base</AlertDialogTitle>
            <AlertDialogDescription>
              Delete{" "}
              <span className="font-medium text-foreground">
                &quot;{confirmingDelete?.name}&quot;
              </span>{" "}
              and all its documents? This cannot be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                const kb = confirmingDelete;
                setConfirmingDelete(null);
                if (kb) void removeKb(kb);
              }}
            >
              Delete
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}

function KnowledgeBaseDocuments({
  kb,
  uploads,
  onUploadsStarted,
  onBack,
}: {
  kb: KnowledgeBase;
  uploads?: RagUploadItem[];
  onUploadsStarted: () => void;
  onBack: () => void;
}) {
  const lister = useCallback(() => listKnowledgeBaseDocuments(kb.id), [kb.id]);
  const { documents, loading, uploading, refresh, upload, remove, removeMany, retry, canRetry } =
    useRagDocuments({ type: "kb", kbId: kb.id }, lister, { keepFailed: true });
  const [tab, setTab] = useState<"files" | "search">("files");
  const ready = documents.filter((doc) => doc.status === "completed").length;
  const searching = tab === "search" && ready > 0;
  const fileInputRef = useRef<HTMLInputElement>(null);
  const handleLinkedSourcesChanged = useCallback(() => {
    void refresh({ quiet: true });
  }, [refresh]);
  const uploadNow = useCallback(
    (items: RagUploadItem[]) => void upload(items),
    [upload],
  );
  const { enqueue } = useUploadQueue(uploadNow, uploading, kb.id);
  const { dragging, dropProps, nativeDropTarget } = useSourceDrop({
    onItems: enqueue,
    allowMedia: true,
  });

  // Deferred a tick: the hook's unmount cleanup aborts an upload started on StrictMode's first mount.
  useEffect(() => {
    if (!uploads?.length || uploading) return;
    const timer = window.setTimeout(() => {
      onUploadsStarted();
      void upload(uploads);
    }, 0);
    return () => window.clearTimeout(timer);
  }, [uploads, uploading, onUploadsStarted, upload]);

  return (
    <div
      className="flex min-w-0 flex-col gap-3"
      ref={nativeDropTarget}
      {...dropProps}
    >
      <div className="flex items-center justify-between">
        <Button variant="ghost" size="sm" onClick={onBack}>
          <HugeiconsIcon icon={ChevronLeftStandardIcon} className="size-4" />
          All knowledge bases
        </Button>
        <div className="flex items-center gap-1">
          {isTauri ? null : (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => pickSourceFolder(enqueue)}
            >
              <HugeiconsIcon icon={FolderAddIcon} className="size-3.5" />
              Upload folder
            </Button>
          )}
          <Button size="sm" onClick={() => fileInputRef.current?.click()}>
            {uploading ? <Spinner /> : <HugeiconsIcon icon={Upload01Icon} className="size-3.5" />}
            Upload
          </Button>
        </div>
        <input
          ref={fileInputRef}
          type="file"
          multiple={true}
          accept={RAG_LIBRARY_UPLOAD_ACCEPT}
          className="hidden"
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            e.target.value = "";
            enqueue(files.map((file) => ({ kind: "file" as const, file })));
          }}
        />
      </div>
      {ready > 0 ? (
        <SegmentedControl
          value={tab}
          options={[
            { value: "files", label: "Files" },
            { value: "search", label: "Try a search" },
          ]}
          onValueChange={setTab}
          ariaLabel="Knowledge base view"
          size="compact"
          className="max-w-xs"
        />
      ) : null}
      <SearchLanguageNotice kbId={kb.id} indexed={ready} />
      {searching ? (
        <TrySearch kbId={kb.id} />
      ) : loading && documents.length === 0 ? (
        <div className="flex justify-center py-6">
          <Spinner />
        </div>
      ) : documents.length === 0 ? (
        <div
          className={cn(
            "rounded-xl border border-dashed py-6 text-center text-sm text-muted-foreground transition-colors",
            dragging &&
              "border-wash-30 bg-wash-3 dark:border-wash-60 dark:bg-wash-5 text-foreground",
          )}
        >
          No documents yet. Upload or drop documents, spreadsheets, slides,
          e-books, email, text, code, images or videos.
        </div>
      ) : (
        <DocumentList
          documents={documents}
          dragging={dragging}
          canRetry={canRetry}
          onRetry={(id) => void retry(id)}
          onRemove={(id) => void remove(id)}
          onRemoveFolder={(ids) => void removeMany(ids)}
        />
      )}
      {searching ? null : (
        <LinkedFoldersManager
          scope={{ type: "knowledge_base", id: kb.id }}
          compact={true}
          className="border-t pt-3"
          onSourcesChanged={handleLinkedSourcesChanged}
        />
      )}
    </div>
  );
}
