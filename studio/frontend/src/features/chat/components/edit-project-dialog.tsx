// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import {
  type WorkingFolderSelection,
  WorkingFolderPicker,
} from "./working-folder-picker";
import { LinkedFoldersManager } from "@/features/rag/components/linked-folders-manager";
import { isModEnter } from "@/features/settings/lib/keyboard-shortcuts";
import { toast } from "@/lib/toast";
import { HugeiconsIcon } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";

import {
  getChatProjectInstructions,
  setChatProjectWorkingFolder,
  setChatProjectWorkingFolderPath,
} from "../api/chat-api";
import { forgetAgentsMd } from "../utils/agents-md";
import {
  renameChatProject,
  updateChatProjectInstructions,
} from "../hooks/use-chat-projects";
import type { ProjectRecord } from "../types";
import { listMcpServers, type McpServerConfig } from "../api/mcp-servers-api";
import { updateStoredChatProject } from "../utils/chat-history-storage";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import { projectFolderState } from "../utils/project-folder-state";
import {
  imeOwnsInputKeydown,
  inputImeHandlers,
  newInputImeState,
} from "../utils/composer-preferences";

function ProjectWorkingFolder({
  project,
  disabled,
  onPendingChange,
  chosenFolderOptions,
}: {
  project: ProjectRecord;
  disabled: boolean;
  onPendingChange: (pending: boolean) => void;
  chosenFolderOptions: ReactNode;
}) {
  const [saved, setSaved] = useState(project);
  const seed = `${project.id}\n${project.workingFolder ?? ""}\n${project.workingFolderStatus ?? ""}`;
  const [seededFor, setSeededFor] = useState(seed);
  if (seed !== seededFor) {
    setSeededFor(seed);
    setSaved(project);
  }
  const folder = projectFolderState(saved);

  async function apply(selection: WorkingFolderSelection | null) {
    setSaved(
      selection && "serverPath" in selection
        ? await setChatProjectWorkingFolderPath(project.id, selection.serverPath)
        : await setChatProjectWorkingFolder(project.id, selection?.token ?? null),
    );
  }

  return (
    <div className="flex flex-col gap-2">
      <WorkingFolderPicker
        value={folder.chosen ? folder.label : null}
        detail={folder}
        onChange={apply}
        disabled={disabled}
        onPendingChange={onPendingChange}
      />
      {folder.chosen ? chosenFolderOptions : null}
    </div>
  );
}

/** Whether the saved instructions file is the one chats get, read when the dialog opens. */
function InstructionsFileStatus({
  projectId,
  file,
}: {
  projectId: string;
  file: string;
}) {
  const [state, setState] = useState<
    { for: string; error: string | null } | null
  >(null);
  const key = `${projectId}
${file}`;
  useEffect(() => {
    let cancelled = false;
    getChatProjectInstructions(projectId)
      .then((record) => {
        if (cancelled) return;
        setState({
          for: key,
          error:
            record.source === "file"
              ? null
              : (record.fileError ?? `${file} could not be read.`),
        });
      })
      .catch(() => {
        if (!cancelled) setState(null);
      });
    return () => {
      cancelled = true;
    };
  }, [projectId, file, key]);
  if (!state || state.for !== key) return null;
  return state.error ? (
    <p role="status" className="text-ui-13 text-amber-600 dark:text-amber-400">
      {state.error} Chats use the typed instructions instead.
    </p>
  ) : (
    <p role="status" className="text-ui-13 text-muted-foreground">
      Chats get the text of {file}.
    </p>
  );
}

function ProjectFolderSandbox({
  checked,
  onChange,
  disabled,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled: boolean;
}) {
  return (
    <div className="flex flex-col gap-1 px-1">
      <label className="flex items-center gap-2 text-ui-13">
        <Checkbox
          checked={checked}
          disabled={disabled}
          onCheckedChange={(next) => onChange(next === true)}
        />
        Keep the sandbox on in this folder
      </label>
      <p className="text-ui-13 text-muted-foreground">
        When Sandbox is High, Python and Terminal can change files only in this
        folder and cannot read your other files. Builds that need folders
        outside it may fail.
      </p>
    </div>
  );
}

function ProjectMcpServers({
  value,
  onChange,
  disabled,
}: {
  value: string[] | null;
  onChange: (value: string[] | null) => void;
  disabled: boolean;
}) {
  const [servers, setServers] = useState<McpServerConfig[] | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void listMcpServers().then(
      (rows) => {
        if (!cancelled) setServers(rows.filter((server) => server.is_enabled));
      },
      () => {
        if (!cancelled) setLoadFailed(true);
      },
    );
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <fieldset disabled={disabled} className="flex flex-col gap-1.5">
      <legend className="text-ui-15 font-medium text-foreground">
        MCP servers
      </legend>
      <label className="flex items-center gap-2 text-ui-13">
        <Checkbox
          checked={value !== null}
          disabled={value === null && servers === null}
          onCheckedChange={(checked) => {
            if (checked !== true) onChange(null);
            else if (servers) onChange(servers.map((server) => server.id));
          }}
        />
        Use a specific set of servers for this project
      </label>
      <p className="text-ui-13 text-muted-foreground">
        Applies when MCP is on in a chat. Servers disabled globally stay off.
      </p>
      {loadFailed ? (
        <p role="status" className="text-ui-13 text-muted-foreground">
          Could not load MCP servers.
        </p>
      ) : value !== null && servers ? (
        <div className="max-h-28 space-y-1 overflow-y-auto">
          {servers.length === 0 ? (
            <p className="text-ui-13 text-muted-foreground">
              No MCP servers enabled globally.
            </p>
          ) : (
            servers.map((server) => (
              <label
                key={server.id}
                className="flex items-center gap-2 text-ui-13"
              >
                <Checkbox
                  checked={value.includes(server.id)}
                  onCheckedChange={(checked) =>
                    onChange(
                      checked === true
                        ? [...value, server.id]
                        : value.filter((id) => id !== server.id),
                    )
                  }
                />
                <span className="truncate">{server.display_name || server.id}</span>
              </label>
            ))
          )}
        </div>
      ) : null}
    </fieldset>
  );
}

/** Name, instructions, MCP servers, working folder and source folders for one project.
 *  Deleting hands back to the caller, which owns the confirmation. */
export function EditProjectDialog({
  project,
  onOpenChange,
  onDelete,
}: {
  project: ProjectRecord | null;
  onOpenChange: (open: boolean) => void;
  onDelete: (project: ProjectRecord) => void;
}) {
  const [name, setName] = useState(project?.name ?? "");
  const [instructions, setInstructions] = useState(project?.instructions ?? "");
  const [useInstructionsFile, setUseInstructionsFile] = useState(
    Boolean(project?.instructionsFile),
  );
  const [instructionsFile, setInstructionsFile] = useState(
    project?.instructionsFile ?? "",
  );
  const [mcpServerIds, setMcpServerIds] = useState(project?.mcpServerIds ?? null);
  const [sandboxFolder, setSandboxFolder] = useState(
    project?.sandboxWorkingFolder ?? false,
  );
  const [busy, setBusy] = useState(false);
  const [folderBusy, setFolderBusy] = useState(false);
  const nameImeRef = useRef(newInputImeState());
  const nameImeHandlers = {
    onFocus: () => inputImeHandlers(nameImeRef.current).onFocus(),
    onBlur: () => inputImeHandlers(nameImeRef.current).onBlur(),
    onCompositionStart: () =>
      inputImeHandlers(nameImeRef.current).onCompositionStart(),
    onCompositionEnd: (event: { timeStamp: number }) =>
      inputImeHandlers(nameImeRef.current).onCompositionEnd(event),
  };
  // Reseed on render, not in an effect: the fields are drafts of whichever project is open, and
  // a stale one would save the last project's text over this one.
  const [seededFor, setSeededFor] = useState(project?.id ?? null);
  if ((project?.id ?? null) !== seededFor) {
    setSeededFor(project?.id ?? null);
    setName(project?.name ?? "");
    setInstructions(project?.instructions ?? "");
    setUseInstructionsFile(Boolean(project?.instructionsFile));
    setInstructionsFile(project?.instructionsFile ?? "");
    setMcpServerIds(project?.mcpServerIds ?? null);
    setSandboxFolder(project?.sandboxWorkingFolder ?? false);
    setBusy(false);
    setFolderBusy(false);
  }

  if (!project) return null;
  // Captured once: save() reads it after an await, where the prop may have changed.
  const target = project;

  const trimmedName = name.trim();
  const trimmedInstructions = instructions.trim();
  const nameChanged = trimmedName.length > 0 && trimmedName !== project.name;
  const instructionsChanged =
    trimmedInstructions !== (project.instructions ?? "").trim();
  // Off, or on with no path, both mean the typed instructions.
  const draftInstructionsFile = useInstructionsFile
    ? instructionsFile.trim()
    : "";
  const savedInstructionsFile = project.instructionsFile ?? "";
  const instructionsFileChanged =
    draftInstructionsFile !== savedInstructionsFile;
  const previousMcpServerIds = project.mcpServerIds ?? null;
  const mcpChanged =
    mcpServerIds !== previousMcpServerIds &&
    (mcpServerIds === null ||
      previousMcpServerIds === null ||
      mcpServerIds.length !== previousMcpServerIds.length ||
      mcpServerIds.some((id) => !previousMcpServerIds.includes(id)));
  const sandboxChanged =
    sandboxFolder !== (project.sandboxWorkingFolder ?? false);
  const dirty =
    nameChanged ||
    instructionsChanged ||
    instructionsFileChanged ||
    mcpChanged ||
    sandboxChanged;

  function close() {
    if (busy || folderBusy) return;
    onOpenChange(false);
  }

  async function save() {
    if (busy || folderBusy || !trimmedName) return;
    if (!dirty) {
      onOpenChange(false);
      return;
    }
    setBusy(true);
    try {
      // Separate writes: a failed rename must not drop the instructions with it.
      if (nameChanged) await renameChatProject(target.id, trimmedName);
      if (instructionsChanged) {
        await updateChatProjectInstructions(target.id, trimmedInstructions);
      }
      if (instructionsFileChanged) {
        await updateStoredChatProject(target.id, {
          instructionsFile: draftInstructionsFile || null,
        });
      }
      // A send within the next moments must not reuse instructions read before the save.
      if (instructionsChanged || instructionsFileChanged) forgetAgentsMd();
      if (mcpChanged) {
        await updateStoredChatProject(target.id, { mcpServerIds });
        void refreshContextUsage({ invalidate: true });
      }
      if (sandboxChanged) {
        await updateStoredChatProject(target.id, {
          sandboxWorkingFolder: sandboxFolder,
        });
      }
      onOpenChange(false);
    } catch (err) {
      toast.error("Failed to save project", {
        description: err instanceof Error ? err.message : undefined,
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      open={true}
      onOpenChange={(next) => {
        if (next) return;
        close();
      }}
    >
      <DialogContent
        className="corner-squircle dialog-soft-surface grid-cols-[minmax(0,1fr)] gap-5 sm:max-w-xl"
        {...nameImeHandlers}
        // Enter saves from the name field, which a multi-line instructions box cannot do, and the
        // chord saves from either; portaled menus and confirmations keep their keys out of here.
        onKeyDown={(e) => {
          if (
            imeOwnsInputKeydown(e, nameImeRef.current, {
              modifiedEnterSubmits: true,
            })
          )
            return;
          if (isModEnter(e)) {
            e.preventDefault();
            void save();
          }
        }}
      >
        <DialogHeader>
          <DialogTitle className="text-ui-21">Edit project</DialogTitle>
          <DialogDescription className="sr-only">
            Rename this project, set instructions, choose its working folder,
            and manage source folders for document search.
          </DialogDescription>
        </DialogHeader>
        {/* The same name field the create dialog uses. */}
        <div className="flex items-stretch overflow-hidden rounded-full border border-border bg-background transition-colors focus-within:border-ring has-[input:disabled]:opacity-50 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
          <span className="flex shrink-0 items-center pl-5 text-muted-foreground">
            <HugeiconsIcon
              icon={ProjectIcon}
              strokeWidth={1.75}
              className="size-5"
            />
          </span>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => {
              if (
                imeOwnsInputKeydown(e, nameImeRef.current, {
                  modifiedEnterSubmits: true,
                })
              ) {
                e.stopPropagation();
                return;
              }
              if (e.key === "Enter") {
                e.preventDefault();
                // The chord would reach the dialog's handler too and save twice.
                e.stopPropagation();
                void save();
              }
            }}
            autoFocus={true}
            disabled={busy || folderBusy}
            maxLength={120}
            placeholder="Project name"
            aria-label="Project name"
            className="min-w-0 flex-1 bg-transparent py-4 pr-4 pl-3.5 text-base outline-none placeholder:text-muted-foreground disabled:cursor-not-allowed"
          />
        </div>
        <div className="flex flex-col gap-1.5">
          <label
            htmlFor="edit-project-instructions"
            className="text-ui-15 font-medium text-foreground"
          >
            Instructions
          </label>
          <p className="text-ui-13 text-muted-foreground">
            Sent with every chat in this project, ahead of the conversation.
          </p>
          <Textarea
            id="edit-project-instructions"
            value={instructions}
            onChange={(e) => setInstructions(e.target.value)}
            disabled={busy || folderBusy}
            rows={4}
            placeholder="How should the model answer in this project?"
            className="mt-0.5 resize-none rounded-xl"
          />
          <p className="text-ui-13 text-muted-foreground">
            {"Use {{$project_name}} and {{$project_dir}} for this project's name and folder, and {{$date}}, {{$time}} or {{$now}} for when the chat is sent."}
          </p>
          <label className="mt-1 flex items-center gap-2 text-ui-13">
            <Checkbox
              checked={useInstructionsFile}
              disabled={busy || folderBusy}
              onCheckedChange={(next) => setUseInstructionsFile(next === true)}
            />
            Read instructions from a file in the project folder
          </label>
          {useInstructionsFile ? (
            <>
              <Input
                value={instructionsFile}
                onChange={(e) => setInstructionsFile(e.target.value)}
                disabled={busy || folderBusy}
                maxLength={1024}
                placeholder="instructions.md"
                aria-label="Instructions file"
                className="rounded-xl"
              />
              <p className="text-ui-13 text-muted-foreground">
                A path inside the project folder, read each time a chat is
                sent. If it can't be read, chats use the typed instructions.
              </p>
              {draftInstructionsFile &&
              draftInstructionsFile === savedInstructionsFile ? (
                <InstructionsFileStatus
                  projectId={project.id}
                  file={savedInstructionsFile}
                />
              ) : null}
            </>
          ) : null}
        </div>
        <ProjectMcpServers
          key={`mcp-${project.id}`}
          value={mcpServerIds}
          onChange={setMcpServerIds}
          disabled={busy || folderBusy}
        />
        <ProjectWorkingFolder
          key={project.id}
          project={project}
          disabled={busy}
          onPendingChange={setFolderBusy}
          chosenFolderOptions={
            <ProjectFolderSandbox
              checked={sandboxFolder}
              onChange={setSandboxFolder}
              disabled={busy || folderBusy}
            />
          }
        />
        {/* The Sources tab's own manager, so a folder linked here is linked there. */}
        <div className="flex flex-col gap-1.5">
          <h3 className="text-ui-15 font-medium text-foreground">
            Source folders
          </h3>
          <p className="text-ui-13 text-muted-foreground">
            Keep supported documents in sync for chats to search. Linking does
            not grant access to edit the original files.
          </p>
          <div className="mt-0.5">
            <LinkedFoldersManager
              scope={{ type: "project", id: project.id }}
              variant="card"
            />
          </div>
        </div>
        <DialogFooter className="flex-wrap gap-2 sm:justify-between">
          <Button
            type="button"
            variant="destructive"
            disabled={busy || folderBusy}
            onClick={() => {
              onOpenChange(false);
              onDelete(project);
            }}
          >
            Delete project
          </Button>
          <span className="flex flex-wrap gap-2">
            <Button
              type="button"
              variant="ghost"
              disabled={busy || folderBusy}
              onClick={close}
            >
              Cancel
            </Button>
            <Button
              type="button"
              onClick={() => void save()}
              disabled={busy || folderBusy || !trimmedName}
            >
              {busy ? "Saving…" : "Save"}
            </Button>
          </span>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
