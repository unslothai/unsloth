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
// SPDX-License-Identifier: AGPL-3.0-only
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import {
  listChatProjects,
  refreshContextUsage,
  useChatRuntimeStore,
} from "@/features/chat";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import { type ReactNode, useEffect, useId, useRef, useState } from "react";
import {
  type LearnedMemory,
  getMemoryContext,
  requestLearnedMemory as requestMemory,
} from "../api/learned-memory";
import {
  type MemoryDraft,
  updateMemoryDrafts,
  usePersonalizationDraftsStore,
} from "../stores/personalization-drafts-store";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

function newMemoryDraft(): MemoryDraft {
  return {
    kind: "new",
    key: `note_${createNavigationNonce()
      .replace(/[^a-z0-9_]/gi, "")
      .toLowerCase()
      .slice(0, 59)}`,
    value: "",
  };
}

function formatKb(bytes: number): string {
  return (bytes / 1024).toLocaleString(undefined, { maximumFractionDigits: 1 });
}

export function LearnedMemorySection() {
  const ref = useRef<HTMLDivElement>(null);
  const scrollTarget = useSettingsDialogStore((state) => state.scrollTarget);
  useEffect(() => {
    if (scrollTarget !== "chat-memory") return;
    const frame = requestAnimationFrame(() => {
      ref.current?.scrollIntoView({ block: "start", behavior: "smooth" });
      useSettingsDialogStore.getState().consumeScrollTarget("chat-memory");
    });
    return () => cancelAnimationFrame(frame);
  }, [scrollTarget]);
  const threadId = useChatRuntimeStore((state) => state.activeThreadId);
  const incognito = useChatRuntimeStore((state) => state.incognito);
  const memoryScopeRequested = useSettingsDialogStore(
    (state) => state.memoryScopeRequested,
  );
  const [draftScope] = useState(() => {
    if (memoryScopeRequested) return "";
    const last = Object.keys(usePersonalizationDraftsStore.getState().memories).at(-1);
    return last ? (JSON.parse(last)[0] as string) : "";
  });
  const [projectId, setProjectId] = useState(
    memoryScopeRequested?.projectId ?? draftScope,
  );
  useEffect(() => {
    if (!memoryScopeRequested) return;
    const frame = requestAnimationFrame(() => {
      setProjectId(memoryScopeRequested.projectId ?? "");
      useSettingsDialogStore.getState().consumeMemoryScopeRequest();
    });
    return () => cancelAnimationFrame(frame);
  }, [memoryScopeRequested]);
  const [projects, setProjects] = useState<
    Awaited<ReturnType<typeof listChatProjects>>
  >([]);
  useEffect(() => {
    void listChatProjects()
      .then((loaded) => {
        setProjects(loaded);
        // A draft can outlive its project.
        if (!loaded.some((project) => project.id === draftScope)) {
          setProjectId((id) => (id === draftScope ? "" : id));
        }
      })
      .catch(() => {});
  }, [draftScope]);
  return (
    <div ref={ref}>
      <SettingsSection
        title="Memory"
        description="Remember your preferences and project details across chats."
      >
        <MemoryEditor
          key={`${projectId}:${threadId}:${incognito}`}
          projectId={projectId}
          projectMemoryMode={
            projects.find((project) => project.id === projectId)?.memoryMode
          }
          threadId={incognito ? undefined : (threadId ?? undefined)}
          scopeControl={
            <Select
              value={projectId || "personal"}
              onValueChange={(value) =>
                setProjectId(value === "personal" ? "" : value)
              }
            >
              <SelectTrigger aria-label="Memories for" className="w-48">
                <SelectValue />
              </SelectTrigger>
              <SelectContent align="end">
                <SelectItem value="personal">Personal</SelectItem>
                {projects.length > 0 && (
                  <SelectGroup>
                    <SelectLabel>Projects</SelectLabel>
                    {projects.map((project) => (
                      <SelectItem key={project.id} value={project.id}>
                        {project.name}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                )}
              </SelectContent>
            </Select>
          }
        />
      </SettingsSection>
    </div>
  );
}

const PROJECT_SCOPE_HINTS = {
  default:
    "Used only in this project's chats, along with your personal memories. Good for its stack, conventions and decisions.",
  project_only:
    "Used only in this project's chats, which leave your personal memories out. Good for its stack, conventions and decisions.",
  off: "Memory is off for this project, so its chats don't use these. Change it in the project's Settings tab.",
} as const;

function MemoryEditor({
  projectId,
  projectMemoryMode = "default",
  threadId,
  scopeControl,
}: {
  projectId: string;
  projectMemoryMode?: keyof typeof PROJECT_SCOPE_HINTS;
  threadId?: string;
  scopeControl: ReactNode;
}) {
  const factId = useId();
  const [memory, setMemory] = useState<LearnedMemory | null>(null);
  // Untouched text stays here; the store holds only what was typed.
  const [blank, setBlank] = useState(newMemoryDraft);
  const draftKey = memory
    ? JSON.stringify([projectId, memory.account_id, memory.profile])
    : "";
  const typed = usePersonalizationDraftsStore((state) =>
    state.memories[draftKey]?.at(-1),
  );
  const draft = blank.kind === "edit" ? blank : (typed ?? blank);
  const [confirmClear, setConfirmClear] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [omitted, setOmitted] = useState(0);
  const contextLength = useChatRuntimeStore(
    (state) => state.loadedContextLength ?? 4096,
  );
  const query = new URLSearchParams({
    ...(projectId ? { project_id: projectId } : {}),
    ...(threadId ? { thread_id: threadId } : {}),
  }).toString();
  useEffect(() => {
    let cancelled = false;
    void requestMemory(query)
      .then((result) => {
        if (!cancelled) setMemory(result);
      })
      .catch((cause: unknown) => {
        if (!cancelled) setError(String(cause));
      });
    return () => {
      cancelled = true;
    };
  }, [query]);
  useEffect(() => {
    let cancelled = false;
    if (threadId && memory?.enabled && memory.thread_enabled)
      void getMemoryContext(threadId, contextLength)
        .then(({ omitted }) => {
          if (!cancelled) setOmitted(omitted);
        })
        .catch(() => {
          if (!cancelled) setOmitted(0);
        });
    return () => {
      cancelled = true;
    };
  }, [
    threadId,
    contextLength,
    memory?.enabled,
    memory?.thread_enabled,
    memory?.revision,
  ]);
  async function save(patch: object) {
    if (!memory || busy) return false;
    setBusy(true);
    setError("");
    try {
      setMemory(
        await requestMemory(query, {
          revision: memory.revision,
          expected_account: memory.account_id,
          ...(memory.profile ? { profile: memory.profile } : {}),
          ...patch,
        }),
      );
      void refreshContextUsage({ invalidate: true });
      return true;
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
      try {
        const latest = await requestMemory(query);
        if (latest.account_id !== memory.account_id || latest.profile !== memory.profile) {
          setBlank(newMemoryDraft());
          setConfirmClear(false);
        }
        setMemory(latest);
      } catch {
        /* Keep the last readable state. */
      }
      return false;
    } finally {
      setBusy(false);
    }
  }
  function discardDraft(discarded: MemoryDraft) {
    updateMemoryDrafts(draftKey, (drafts) =>
      drafts.filter(
        ({ key, value }) =>
          key !== discarded.key || value !== discarded.value,
      ),
    );
    setBlank(newMemoryDraft());
  }
  async function saveDraft() {
    if (await save({ key: draft.key, value: draft.value })) {
      discardDraft(draft);
    }
  }
  async function deleteMemories(key?: string) {
    // Settings can reopen before this finishes; keep anything typed since.
    const covered = usePersonalizationDraftsStore
      .getState()
      .memories[draftKey]?.filter((other) => key === undefined || other.key === key);
    if (await save(key === undefined ? { clear: true } : { key, value: null })) {
      updateMemoryDrafts(draftKey, (drafts) =>
        drafts.filter((other) => !covered?.includes(other)),
      );
      if (key === undefined || key === blank.key) setBlank(newMemoryDraft());
    }
  }
  const count = Object.keys(memory?.entries ?? {}).length;
  const chatProjectOff = memory?.project_mode === "off";
  return (
    <div className="flex flex-col">
      <SettingsRow
        label="Use memory"
        description="Use saved memories and remember useful details as you chat. Turning this off keeps your saved memories."
      >
        <Switch
          aria-label="Use memory"
          disabled={!memory || busy}
          checked={memory?.enabled ?? false}
          onCheckedChange={(enabled) => void save({ enabled })}
        />
      </SettingsRow>
      {threadId && (
        <SettingsRow
          label="Memory in this chat"
          description={
            chatProjectOff
              ? "Off because this chat's project has memory turned off. Change it in the project's Settings tab."
              : "Controls reading and saving facts in the current chat."
          }
        >
          <Switch
            aria-label="Memory in this chat"
            disabled={!memory?.enabled || busy || chatProjectOff}
            checked={Boolean(
              memory?.enabled && memory.thread_enabled && !chatProjectOff,
            )}
            onCheckedChange={(threadEnabled) =>
              void save({ thread_enabled: threadEnabled })
            }
          />
        </SettingsRow>
      )}
      <SettingsRow
        label="Memories for"
        description={
          projectId
            ? PROJECT_SCOPE_HINTS[projectMemoryMode]
            : "Used in every chat, including project chats unless a project keeps its memory separate or turns it off. Good for preferences like answer style or the tools you use."
        }
      >
        {scopeControl}
      </SettingsRow>
      {memory?.enabled && memory.thread_enabled && omitted > 0 && (
        <p aria-live="polite" className="text-xs">
          {omitted} older memories won't be included in this chat because its
          context is small.
        </p>
      )}
      {memory &&
        Object.entries(memory.entries).map(([entryKey, entry]) => (
          <div
            key={entryKey}
            className="flex flex-wrap items-start gap-2 border-b border-border/60 py-3"
          >
            <div className="min-w-0 flex-1 basis-48">
              <p className="whitespace-pre-wrap break-words text-sm">
                {entry.value}
              </p>
            </div>
            <Button
              variant="ghost"
              size="sm"
              disabled={busy}
              onClick={() => {
                const kept = usePersonalizationDraftsStore
                  .getState()
                  .memories[draftKey]?.find(({ key }) => key === entryKey);
                if (kept) {
                  updateMemoryDrafts(draftKey, (drafts) => [
                    ...drafts.filter((other) => other !== kept),
                    kept,
                  ]);
                }
                setBlank(
                  kept
                    ? newMemoryDraft()
                    : { kind: "edit", key: entryKey, value: entry.value },
                );
                document.getElementById(factId)?.focus();
              }}
            >
              Edit
            </Button>
            <Button
              variant="ghost"
              size="sm"
              disabled={busy}
              onClick={() => void deleteMemories(entryKey)}
            >
              Delete
            </Button>
          </div>
        ))}
      {memory && count === 0 && (
        <p className="py-3 text-xs text-muted-foreground">
          {!projectId
            ? "No personal memories yet. Add one below, or ask the model to remember something when memory is on."
            : projectMemoryMode === "off"
              ? "No memories for this project yet. Its chats don't use or save memories while memory is off for the project."
              : projectMemoryMode === "project_only"
                ? "No memories for this project yet. Add one below, or ask the model to remember something in one of this project's chats; it saves everything here."
                : "No memories for this project yet. Add one below, or ask the model to remember something in one of this project's chats. The model picks where to save: preferences go to personal, project details to the project."}
        </p>
      )}
      <div className="flex flex-col gap-2 py-3">
        <label htmlFor={factId} className="text-sm font-medium">
          {draft.kind === "edit"
            ? "Edit memory"
            : "What would you like remembered?"}
        </label>
        <Textarea
          id={factId}
          fieldSizing="fixed"
          rows={3}
          className="max-h-[calc(240px*var(--ui-space-scale,1))] resize-y text-sm md:text-sm"
          placeholder={
            projectId
              ? "e.g. This project uses FastAPI and pytest."
              : "e.g. I prefer concise answers with code examples."
          }
          value={draft.value}
          disabled={!memory || busy}
          onChange={(event) => {
            const next = { ...draft, value: event.target.value };
            updateMemoryDrafts(draftKey, (drafts) => [
              ...drafts.filter(({ key }) => key !== next.key),
              ...(next.kind === "edit" || next.value ? [next] : []),
            ]);
            if (blank.kind === "edit") setBlank(newMemoryDraft());
          }}
        />
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
          <span className="text-xs tabular-nums text-muted-foreground">
            {count} {count === 1 ? "memory" : "memories"}
            {memory && count > 0
              ? ` · ${formatKb(memory.used_bytes)} / ${formatKb(memory.max_bytes)} KB used`
              : ""}
          </span>
          <div className="ml-auto flex items-center gap-2">
            {(draft.kind === "edit" || draft.value) && (
              <Button
                variant="ghost"
                disabled={busy}
                onClick={() => discardDraft(draft)}
              >
                Cancel
              </Button>
            )}
            <Button
              variant="outline"
              disabled={!memory || busy || !draft.value.trim()}
              onClick={() => void saveDraft()}
            >
              {busy
                ? "Saving…"
                : draft.kind === "edit"
                  ? "Save changes"
                  : "Add memory"}
            </Button>
          </div>
        </div>
        <p className="text-xs text-muted-foreground">
          {memory && !memory.enabled
            ? "Memory is off. Turn it on to use these in your chats. "
            : ""}
          Deleting a chat doesn't delete its saved memories. Temporary chats
          never use memory.
        </p>
        {count > 0 && (
          <div className="flex justify-end">
            <Button
              variant="ghost"
              size="sm"
              disabled={busy}
              onClick={() => setConfirmClear(true)}
            >
              Delete all memories
            </Button>
          </div>
        )}
      </div>
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      <AlertDialog open={confirmClear} onOpenChange={setConfirmClear}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              Delete all {projectId ? "project" : "personal"} memories?
            </AlertDialogTitle>
            <AlertDialogDescription>
              This removes all saved memories{" "}
              {projectId ? "for this project" : "from your personal memory"}.
              Your chats and custom instructions will stay. This can't be
              undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => void deleteMemories()}
            >
              Delete memories
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}
