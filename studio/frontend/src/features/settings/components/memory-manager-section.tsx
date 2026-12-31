// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import {
  listStoredChatProjects,
  refreshContextUsage,
  useChatRuntimeStore,
} from "@/features/chat";
import { toast } from "@/lib/toast";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type MemoryConflict,
  type MemoryManagerData,
  type MemoryRecord,
  type MemoryTarget,
  actOnMemoryRecord,
  clearMemoryScope,
  deleteMemoryRecord,
  loadMemoryManager,
  resolveMemoryConflict,
  runMemoryMaintenance,
  saveMemoryProfile,
  saveMemoryRecord,
  saveMemorySettings,
  saveMemorySummary,
} from "../api/memory-manager";
import {
  type MemoryDraft,
  updateMemoryDrafts,
  usePersonalizationDraftsStore,
} from "../stores/personalization-drafts-store";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

function dateLabel(timestamp: number | null): string {
  if (!timestamp) return "";
  return new Date(timestamp / 1_000_000).toLocaleDateString();
}

function bytesLabel(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function StatusPill({ record }: { record: MemoryRecord }) {
  const label = record.pinned ? "Pinned" : record.status;
  return (
    <span className="rounded-full border border-border/70 px-2 py-0.5 text-[11px] text-muted-foreground">
      {label}
    </span>
  );
}

const NO_DRAFTS: MemoryDraft[] = [];

/** Unsaved text belongs to one project, account and profile, and never shows under another. */
function draftScopeOf(
  data: Pick<MemoryManagerData, "project_id" | "account_id" | "profile">,
): string {
  return JSON.stringify([data.project_id ?? "", data.account_id, data.profile]);
}

function lastDraftedProject(): string {
  const scope = Object.keys(
    usePersonalizationDraftsStore.getState().memories,
  ).at(-1);
  return scope?.startsWith("[") ? JSON.parse(scope)[0] : "";
}

export function MemoryManagerSection() {
  const ref = useRef<HTMLElement>(null);
  const scrollTarget = useSettingsDialogStore((state) => state.scrollTarget);
  const threadId = useChatRuntimeStore((state) => state.activeThreadId);
  const incognito = useChatRuntimeStore((state) => state.incognito);
  const [data, setData] = useState<MemoryManagerData | null>(null);
  const [projects, setProjects] = useState<
    Awaited<ReturnType<typeof listStoredChatProjects>>
  >([]);
  const scopeRequested = useSettingsDialogStore(
    (state) => state.memoryScopeRequested,
  );
  const [draftProject] = useState(() =>
    scopeRequested ? "" : lastDraftedProject(),
  );
  const [projectId, setProjectId] = useState(
    scopeRequested?.projectId ?? draftProject,
  );
  useEffect(() => {
    if (scrollTarget !== "chat-memory" && !scopeRequested) return;
    const frame = requestAnimationFrame(() => {
      const dialog = useSettingsDialogStore.getState();
      if (scopeRequested) {
        setProjectId(scopeRequested.projectId ?? "");
        dialog.consumeMemoryScopeRequest();
      }
      if (scrollTarget === "chat-memory") {
        ref.current?.scrollIntoView({ block: "start", behavior: "smooth" });
        dialog.consumeScrollTarget("chat-memory");
      }
    });
    return () => cancelAnimationFrame(frame);
  }, [scopeRequested, scrollTarget]);
  const [query, setQuery] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState<MemoryRecord | null>(null);
  const [typedKey, setTypedKey] = useState<{ id: string; value: string }>();
  const [typedSummary, setTypedSummary] = useState<{
    base: string;
    value: string;
  }>();
  const [contextBytes, setContextBytes] = useState("4096");
  const [confirmDelete, setConfirmDelete] = useState<MemoryRecord | null>(null);
  const [confirmClear, setConfirmClear] = useState<"scope" | "all" | null>(
    null,
  );
  const [newProfileName, setNewProfileName] = useState("");

  const params = useMemo(() => {
    const next = new URLSearchParams();
    if (projectId) next.set("project_id", projectId);
    if (threadId && !incognito) next.set("thread_id", threadId);
    if (query.trim()) next.set("q", query.trim());
    next.set("include_archived", "true");
    return next;
  }, [incognito, projectId, query, threadId]);

  // Only the newest load may replace what is shown; an older response that
  // arrives late would otherwise pair stale records with a newer target.
  const loadSeq = useRef(0);
  const refresh = useCallback(async () => {
    const seq = ++loadSeq.current;
    setBusy(true);
    setError("");
    try {
      const loaded = await loadMemoryManager(params);
      if (seq !== loadSeq.current) return;
      setConfirmClear(null);
      setConfirmDelete(null);
      const drafts =
        usePersonalizationDraftsStore.getState().memories[draftScopeOf(loaded)];
      const unsaved = (drafts ?? NO_DRAFTS).flatMap((draft) =>
        loaded.records.filter(
          (record) => record.id === draft.key && record.status === "active",
        ),
      );
      setEditing(
        (open) =>
          unsaved.find((record) => record.id === open?.id) ??
          unsaved.at(-1) ??
          null,
      );
      setData(loaded);
      setContextBytes(String(loaded.settings.context_bytes));
    } catch (cause) {
      if (seq !== loadSeq.current) return;
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (seq === loadSeq.current) setBusy(false);
    }
  }, [params]);

  // Every change names the profile and binding this view displayed.
  const target: MemoryTarget | null =
    data?.can_write &&
    data.project_id === (projectId || null) &&
    data.thread_id === (params.get("thread_id") || null)
      ? {
          accountId: data.account_id,
          threadId: data.thread_id ?? undefined,
          profile: data.profile,
          bindingVersion: data.binding_version,
        }
      : null;
  const writeDisabled = !target || busy;

  const draftScope = target && data ? draftScopeOf(data) : null;
  const drafts =
    usePersonalizationDraftsStore((state) =>
      draftScope ? state.memories[draftScope] : undefined,
    ) ?? NO_DRAFTS;
  const newFact = drafts.find((draft) => draft.kind === "new")?.value ?? "";
  const draftFact =
    drafts.find((draft) => draft.key === editing?.id)?.value ??
    editing?.fact ??
    "";
  const draftKey =
    typedKey && typedKey.id === editing?.id
      ? typedKey.value
      : (editing?.key ?? "");
  // Typed text holds only while the summary it was typed over is unchanged.
  const summaryBase = JSON.stringify([draftScope, data?.summary]);
  const summaryDraft =
    typedSummary?.base === summaryBase
      ? typedSummary.value
      : (data?.summary.text ?? "");

  function setDraft(record: MemoryRecord | null, value: string) {
    if (!draftScope) return;
    const key = record?.id ?? "";
    // Mid-save, the saved text is about to change.
    const unsaved = value !== (record?.fact ?? "") || (busy && record);
    updateMemoryDrafts(draftScope, (current) => [
      ...current.filter((draft) => draft.key !== key),
      ...(unsaved
        ? [{ kind: record ? "edit" : "new", key, value } as const]
        : []),
    ]);
  }

  function dropDraft(key: string) {
    if (!draftScope) return;
    updateMemoryDrafts(draftScope, (current) =>
      current.filter((draft) => draft.key !== key),
    );
  }

  function reload() {
    void refreshContextUsage({ invalidate: true });
    return refresh();
  }

  useEffect(() => {
    void listStoredChatProjects()
      .then((loaded) => {
        setProjects(loaded);
        // A draft can outlive its project.
        if (!loaded.some((project) => project.id === draftProject)) {
          setProjectId((id) => (id === draftProject ? "" : id));
        }
      })
      .catch(() => {});
  }, [draftProject]);

  useEffect(() => {
    const timer = window.setTimeout(() => void refresh(), 180);
    return () => window.clearTimeout(timer);
  }, [refresh]);

  async function saveSettings(
    patch: Partial<NonNullable<MemoryManagerData>["settings"]>,
  ) {
    if (!data) return;
    try {
      const saved = await saveMemorySettings(patch, data.account_id);
      setData((current) =>
        current ? { ...current, settings: saved } : current,
      );
      toast.success("Memory settings saved.");
      void reload();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    }
  }

  async function saveRecord(record: MemoryRecord | null) {
    if (!target || !draftScope || busy) return;
    setBusy(true);
    setError("");
    const fact = record ? draftFact : newFact;
    try {
      await saveMemoryRecord(
        {
          ...(record ? { id: record.id, revision: record.revision } : {}),
          scope: record?.scope ?? (projectId ? "project" : "personal"),
          project_id: record ? record.project_id : projectId || null,
          fact,
          key: (record ? draftKey : "").trim() || null,
          category: record?.category ?? (projectId ? "project" : "preference"),
        },
        target,
      );
      // Keep anything typed while the save was in flight.
      updateMemoryDrafts(draftScope, (current) =>
        current.filter(
          ({ key, value }) => key !== (record?.id ?? "") || value !== fact,
        ),
      );
      if (record) {
        setEditing(null);
        setTypedKey(undefined);
      }
      toast.success("Memory saved.");
      await reload();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  }

  async function act(
    record: MemoryRecord,
    action: "pin" | "unpin" | "archive" | "restore",
  ) {
    try {
      if (!target) return;
      await actOnMemoryRecord(record, action, target);
      await reload();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    }
  }

  async function resolveConflict(conflict: MemoryConflict, accept: boolean) {
    try {
      if (!target) return;
      await resolveMemoryConflict(conflict, accept, target);
      await reload();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    }
  }

  async function remove(record: MemoryRecord) {
    try {
      if (!target) return;
      await deleteMemoryRecord(record, target);
      dropDraft(record.id);
      toast.success("Memory deleted.");
      await reload();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    }
  }

  async function maintain() {
    setBusy(true);
    setError("");
    try {
      if (!target) return;
      const result = await runMemoryMaintenance({
        ...target,
        projectId: projectId || null,
      });
      toast.success(
        `Consolidated: ${String(result.expired ?? 0)} expired, ${String(result.deduped ?? 0)} duplicate(s) merged.`,
      );
      await reload();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  }

  async function clearScope(scope: "scope" | "all") {
    try {
      if (!target || !draftScope) return;
      // Settings can reopen before this finishes; keep anything typed since.
      const covered = Object.entries(
        usePersonalizationDraftsStore.getState().memories,
      ).filter(([key]) =>
        scope === "all"
          ? key.endsWith(
              `,${JSON.stringify(target.accountId)},${JSON.stringify(target.profile)}]`,
            )
          : key === draftScope,
      );
      // A project's list also shows personal facts, which clearing it leaves.
      const stays = ({ key }: MemoryDraft) =>
        scope === "scope" &&
        projectId !== "" &&
        data?.records.some(
          (record) => record.id === key && record.scope === "personal",
        );
      const removed = await clearMemoryScope(
        scope === "all" ? "all" : projectId ? "project" : "personal",
        projectId || null,
        target,
      );
      for (const [key, before] of covered) {
        updateMemoryDrafts(key, (current) =>
          current.filter((draft) => !before.includes(draft) || stays(draft)),
        );
      }
      toast.success(`Deleted ${removed} memor${removed === 1 ? "y" : "ies"}.`);
      setConfirmClear(null);
      await reload();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    }
  }

  async function createProfile() {
    const name = newProfileName.trim();
    if (!name || !data) return;
    const id = name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 64);
    if (!id) {
      setError("Use a profile name with letters or numbers.");
      return;
    }
    try {
      await saveMemoryProfile(id, name, data.account_id);
      setNewProfileName("");
      await saveSettings({ profile: id });
      toast.success("Memory profile created.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    }
  }

  async function saveSummary() {
    if (!data || !target) return;
    try {
      await saveMemorySummary(
        {
          text: summaryDraft,
          scope: projectId ? "project" : "personal",
          project_id: projectId || null,
          updated_at: data.summary.updated_at,
        },
        target,
      );
      toast.success("Summary saved.");
      await reload();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    }
  }

  const active = data?.records ?? [];
  const archived = active.filter((record) => record.status === "archived");
  const shown = active.filter((record) => record.status === "active");

  return (
    <SettingsSection
      ref={ref}
      title="Memory manager"
      description="Review, correct and control what Studio remembers. Memories stay in this account's SQLite database and are never sent to a memory service."
    >
      <SettingsRow
        label="Use memory"
        description="Read and save durable facts. Turning this off keeps existing memories."
      >
        <Switch
          aria-label="Use memory"
          checked={data?.settings.enabled ?? false}
          disabled={!data || busy}
          onCheckedChange={(enabled) => void saveSettings({ enabled })}
        />
      </SettingsRow>
      <SettingsRow
        label="Automatic capture"
        description="Promote explicit statements such as “remember that…” after a chat is saved. Off by default."
      >
        <Switch
          aria-label="Automatic capture"
          checked={data?.settings.auto_capture ?? false}
          disabled={!data || busy || !data.settings.enabled}
          onCheckedChange={(autoCapture) =>
            void saveSettings({ auto_capture: autoCapture })
          }
        />
      </SettingsRow>
      <SettingsRow
        label="Dreaming"
        description="Archive expired facts and combine exact automatic duplicates. No model call."
      >
        <Switch
          aria-label="Dreaming"
          checked={data?.settings.dreaming ?? false}
          disabled={!data || busy || !data.settings.enabled}
          onCheckedChange={(dreaming) => void saveSettings({ dreaming })}
        />
      </SettingsRow>
      <SettingsRow
        label="Semantic retrieval"
        description="Fuse an already-loaded local embedding model with FTS. Remote embedding providers are never used for memories."
      >
        <Switch
          aria-label="Semantic retrieval"
          checked={data?.settings.semantic ?? false}
          disabled={!data || busy || !data.settings.enabled}
          onCheckedChange={(semantic) => void saveSettings({ semantic })}
        />
      </SettingsRow>

      <SettingsRow
        label="Query-aware retrieval"
        description="Rank facts by the current message instead of recency alone. Falls back to the bounded legacy block when off."
      >
        <Switch
          aria-label="Query-aware retrieval"
          checked={data?.settings.retrieval ?? true}
          disabled={!data || busy || !data.settings.enabled}
          onCheckedChange={(retrieval) => void saveSettings({ retrieval })}
        />
      </SettingsRow>
      <SettingsRow
        label="Memory profile"
        description="A separate memory namespace for unbound chats. Thread bindings override this value in the backend."
      >
        <div className="flex flex-col items-end gap-2">
          <Select
            value={data?.settings.profile ?? "default"}
            onValueChange={(profile) => void saveSettings({ profile })}
          >
            <SelectTrigger aria-label="Memory profile" className="h-8 w-48">
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              {(
                data?.profiles ?? [
                  { id: "default", name: "Default", shared: false },
                ]
              ).map((profile) => (
                <SelectItem key={profile.id} value={profile.id}>
                  {profile.name}
                  {profile.shared ? " · shared" : ""}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <div className="flex w-full max-w-xs items-center gap-2">
            <Input
              aria-label="New profile name"
              placeholder="New profile name"
              value={newProfileName}
              onChange={(event) => setNewProfileName(event.target.value)}
              className="h-8 min-w-0 flex-1"
            />
            <Button
              variant="outline"
              size="sm"
              className="shrink-0"
              disabled={!data || busy || !newProfileName.trim()}
              onClick={() => void createProfile()}
            >
              Create
            </Button>
          </div>
        </div>
      </SettingsRow>
      <SettingsRow
        label="Context budget"
        description="Bytes of remembered facts injected per request, capped by the model window. Core and pinned facts are kept first."
      >
        <div className="flex items-center gap-2">
          <Input
            aria-label="Memory context budget in bytes"
            type="number"
            min={512}
            max={65536}
            step={256}
            value={contextBytes}
            onChange={(event) => setContextBytes(event.target.value)}
            onBlur={() => {
              const parsed = Number(contextBytes);
              if (Number.isFinite(parsed) && parsed >= 512 && parsed <= 65536) {
                void saveSettings({ context_bytes: Math.round(parsed) });
              } else {
                setContextBytes(String(data?.settings.context_bytes ?? 4096));
              }
            }}
            className="h-8 w-28"
          />
          <span className="text-xs text-muted-foreground">bytes</span>
        </div>
      </SettingsRow>

      <div className="flex flex-wrap items-center gap-2 py-3">
        <Input
          aria-label="Search memories"
          placeholder="Search memories…"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          className="h-8 w-full max-w-xs"
        />
        <Select
          value={projectId || "personal"}
          onValueChange={(value) =>
            setProjectId(value === "personal" ? "" : value)
          }
        >
          <SelectTrigger aria-label="Memory scope" className="h-8 w-48">
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="end">
            <SelectItem value="personal">Personal · all chats</SelectItem>
            {projects.map((project) => (
              <SelectItem key={project.id} value={project.id}>
                {project.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <span className="text-xs text-muted-foreground">
          {data
            ? `${data.status.active} active · ${data.status.archived} archived · ${bytesLabel(data.status.database_bytes)}`
            : "Loading…"}
        </span>
        <Button
          variant="outline"
          size="sm"
          className="ml-auto"
          disabled={writeDisabled}
          onClick={() => void maintain()}
        >
          Consolidate now
        </Button>
      </div>

      {projects.find((project) => project.id === projectId)?.memoryMode ===
      "off" ? (
        <p className="pb-2 text-xs text-muted-foreground">
          Memory is off for this project, so its chats don't use these. Change
          it in the project's Settings tab.
        </p>
      ) : null}

      {error ? (
        <p role="alert" className="py-2 text-sm text-destructive">
          {error}
        </p>
      ) : null}

      <div className="border-t border-border/60 py-3">
        <div className="mb-2 flex items-center justify-between gap-2">
          <h3 className="text-sm font-medium">Summary</h3>
          <Button
            variant="outline"
            size="sm"
            disabled={writeDisabled || summaryDraft === data?.summary.text}
            onClick={() => void saveSummary()}
          >
            Save summary
          </Button>
        </div>
        <Textarea
          aria-label="Memory summary"
          rows={3}
          value={summaryDraft}
          disabled={!target}
          onChange={(event) =>
            setTypedSummary({ base: summaryBase, value: event.target.value })
          }
          className="text-sm"
        />
        <p className="mt-1 text-xs text-muted-foreground">
          {data?.summary.edited
            ? "Your edited summary is used verbatim."
            : "Generated from the highest-priority memories. Edit to override."}
        </p>
      </div>

      <div className="border-t border-border/60 py-2">
        {editing ? (
          <div className="flex flex-col gap-2 rounded-md border border-border/70 p-3">
            <Textarea
              aria-label="Edit memory fact"
              disabled={!target}
              rows={2}
              value={draftFact}
              onChange={(event) => setDraft(editing, event.target.value)}
            />
            <Input
              aria-label="Edit memory key"
              disabled={!target}
              value={draftKey}
              onChange={(event) =>
                setTypedKey({ id: editing.id, value: event.target.value })
              }
              placeholder="key (optional)"
              className="h-8 max-w-xs font-mono text-xs"
            />
            <div className="flex gap-2">
              <Button
                size="sm"
                disabled={writeDisabled || !draftFact.trim()}
                onClick={() => void saveRecord(editing)}
              >
                Save changes
              </Button>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => {
                  dropDraft(editing.id);
                  setTypedKey(undefined);
                  setEditing(null);
                }}
              >
                Cancel
              </Button>
            </div>
          </div>
        ) : null}

        {shown.map((record) => (
          <div
            key={record.id}
            className="flex flex-wrap items-start gap-2 border-b border-border/50 py-3 last:border-0"
          >
            <div className="min-w-0 flex-1 basis-56">
              <p className="whitespace-pre-wrap break-words text-sm">
                {record.fact}
              </p>
              <p className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
                <span>
                  {record.scope === "project" ? "Project" : "Personal"}
                </span>
                {record.category ? <span>· {record.category}</span> : null}
                {record.key ? (
                  <span className="font-mono">· {record.key}</span>
                ) : null}
                <span>
                  · {dateLabel(record.confirmed_at ?? record.updated_at)}
                </span>
                {record.source_thread_id ? (
                  <a
                    className="underline underline-offset-2"
                    href={`/chat?thread=${encodeURIComponent(record.source_thread_id)}`}
                  >
                    Source chat
                  </a>
                ) : null}
              </p>
            </div>
            <StatusPill record={record} />
            <Button
              variant="ghost"
              size="sm"
              disabled={writeDisabled}
              onClick={() => void act(record, record.pinned ? "unpin" : "pin")}
            >
              {record.pinned ? "Unpin" : "Pin"}
            </Button>
            <Button
              variant="ghost"
              size="sm"
              disabled={writeDisabled}
              onClick={() => void act(record, "archive")}
            >
              Archive
            </Button>
            <Button
              variant="ghost"
              size="sm"
              disabled={writeDisabled}
              onClick={() => setEditing(record)}
            >
              Edit
            </Button>
            <Button
              variant="ghost"
              size="sm"
              disabled={writeDisabled}
              onClick={() => setConfirmDelete(record)}
            >
              Delete
            </Button>
          </div>
        ))}

        {data && shown.length === 0 ? (
          <p className="py-3 text-xs text-muted-foreground">
            No memories in this scope yet. Add one below, or ask the model to
            remember something.
          </p>
        ) : null}

        <div className="flex flex-col gap-2 py-3">
          <label className="text-sm font-medium" htmlFor="new-memory-fact">
            Add a memory
          </label>
          <Textarea
            id="new-memory-fact"
            disabled={!target}
            rows={2}
            value={newFact}
            placeholder={
              projectId
                ? "e.g. This project uses FastAPI and pytest."
                : "e.g. I prefer concise answers with code examples."
            }
            onChange={(event) => setDraft(null, event.target.value)}
          />
          <div className="flex justify-end">
            <Button
              variant="outline"
              size="sm"
              disabled={writeDisabled || !newFact.trim()}
              onClick={() => void saveRecord(null)}
            >
              Add memory
            </Button>
          </div>
        </div>
      </div>

      {archived.length > 0 ? (
        <div className="border-t border-border/60 py-2">
          <h3 className="text-sm font-medium">Archived</h3>
          {archived.map((record) => (
            <div key={record.id} className="flex items-center gap-2 py-2">
              <p className="min-w-0 flex-1 truncate text-xs text-muted-foreground">
                {record.fact}
              </p>
              <Button
                variant="ghost"
                size="sm"
                disabled={writeDisabled}
                onClick={() => void act(record, "restore")}
              >
                Restore
              </Button>
            </div>
          ))}
        </div>
      ) : null}

      {data && data.conflicts.length > 0 ? (
        <div className="border-t border-border/60 py-2">
          <h3 className="text-sm font-medium">Needs review</h3>
          <p className="text-xs text-muted-foreground">
            Automatic capture never overwrites a pinned or user-edited fact.
          </p>
          {data.conflicts.map((conflict) => (
            <div
              key={conflict.id}
              className="flex flex-wrap items-center gap-2 py-2"
            >
              <p className="min-w-0 flex-1 text-sm">{conflict.fact}</p>
              <Button
                size="sm"
                variant="outline"
                disabled={writeDisabled}
                onClick={() => void resolveConflict(conflict, true)}
              >
                Use this
              </Button>
              <Button
                size="sm"
                variant="ghost"
                disabled={writeDisabled}
                onClick={() => void resolveConflict(conflict, false)}
              >
                Keep current
              </Button>
            </div>
          ))}
        </div>
      ) : null}

      <div className="flex flex-wrap items-center gap-2 border-t border-border/60 py-3">
        <Button
          variant="ghost"
          size="sm"
          disabled={writeDisabled}
          onClick={() => setConfirmClear("scope")}
        >
          Delete all in this scope
        </Button>
        <Button
          variant="destructive"
          size="sm"
          disabled={writeDisabled}
          onClick={() => setConfirmClear("all")}
        >
          Delete all for this profile{data ? ` (${data.profile})` : ""}
        </Button>
        <span className="text-xs text-muted-foreground">
          {data
            ? `FTS ${data.status.fts ? "on" : "unavailable"} · ${data.status.pending_conversations} conversation(s) pending · last maintenance ${dateLabel(data.maintenance.last_dream_at) || "never"}`
            : null}
        </span>
      </div>

      <AlertDialog
        open={confirmDelete !== null}
        onOpenChange={(open) => !open && setConfirmDelete(null)}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete this memory?</AlertDialogTitle>
            <AlertDialogDescription>
              It will not be recreated automatically. The source chat is kept.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={writeDisabled}
              onClick={() => {
                const record = confirmDelete;
                setConfirmDelete(null);
                if (record) void remove(record);
              }}
            >
              Delete memory
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      <AlertDialog
        open={confirmClear !== null}
        onOpenChange={(open) => !open && setConfirmClear(null)}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {confirmClear === "all"
                ? `Delete every memory for profile ${data?.profile}?`
                : "Delete memories in this scope?"}
            </AlertDialogTitle>
            <AlertDialogDescription>
              {confirmClear === "all"
                ? "Personal and project memories for this profile are removed. Other profiles and manually edited summaries stay. Chats stay. This cannot be undone from the app."
                : "Records, generated summaries and search entries in this scope are removed. Chats stay. This cannot be undone from the app."}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={writeDisabled}
              onClick={() => {
                const scope = confirmClear;
                if (scope) void clearScope(scope);
              }}
            >
              Delete memories
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </SettingsSection>
  );
}
