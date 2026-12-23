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
import { Textarea } from "@/components/ui/textarea";
import {
  type WorkingFolderSelection,
  WorkingFolderPicker,
} from "./working-folder-picker";
import { LinkedFoldersManager } from "@/features/rag/components/linked-folders-manager";
import { isModEnter } from "@/features/settings/lib/keyboard-shortcuts";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { HugeiconsIcon } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";

import {
  setChatProjectWorkingFolder,
  setChatProjectWorkingFolderPath,
} from "../api/chat-api";
import {
  renameChatProject,
  updateChatProjectInstructions,
} from "../hooks/use-chat-projects";
import type { ProjectMemoryMode, ProjectRecord } from "../types";
import { ProjectMemorySection } from "./project-memory";
import { type ProjectSkillsDraft, ProjectSkillsSection } from "./project-skills-section";
import { forgetProjectSkills } from "../api/project-skills";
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
  onSaved,
  chosenFolderOptions,
}: {
  project: ProjectRecord;
  disabled: boolean;
  onPendingChange: (pending: boolean) => void;
  onSaved: (project: ProjectRecord) => void;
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
    const next =
      selection && "serverPath" in selection
        ? await setChatProjectWorkingFolderPath(project.id, selection.serverPath)
        : await setChatProjectWorkingFolder(project.id, selection?.token ?? null);
    setSaved(next);
    onSaved(next);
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

function ProjectFolderSandbox({
  checked,
  onChange,
  disabled,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled: boolean;
}) {
  const t = useT();
  return (
    <div className="flex flex-col gap-1 px-1">
      <label className="flex items-center gap-2 text-ui-13">
        <Checkbox
          checked={checked}
          disabled={disabled}
          onCheckedChange={(next) => onChange(next === true)}
        />
        {t("projectDialog.edit.sandboxLabel")}
      </label>
      <p className="text-ui-13 text-muted-foreground">
        {t("projectDialog.edit.sandboxHint")}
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
  const t = useT();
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
        {t("projectDialog.edit.mcpServers")}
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
        {t("projectDialog.edit.mcpCustom")}
      </label>
      <p className="text-ui-13 text-muted-foreground">
        {t("projectDialog.edit.mcpHint")}
      </p>
      {loadFailed ? (
        <p role="status" className="text-ui-13 text-muted-foreground">
          {t("projectDialog.edit.mcpLoadFailed")}
        </p>
      ) : value !== null && servers ? (
        <div className="max-h-28 space-y-1 overflow-y-auto">
          {servers.length === 0 ? (
            <p className="text-ui-13 text-muted-foreground">
              {t("projectDialog.edit.mcpNone")}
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

function skillsDraft(project: ProjectRecord | null): ProjectSkillsDraft {
  return { choices: project?.skillChoices ?? {}, folder: project?.folderSkills ?? false };
}

function savedFolder(project: ProjectRecord | null) {
  return { path: project?.workingFolder ?? null, skills: project?.folderSkills ?? false };
}

function sameChoices(a: Record<string, boolean>, b: Record<string, boolean>): boolean {
  const names = Object.keys(a);
  return names.length === Object.keys(b).length && names.every((name) => a[name] === b[name]);
}

/** Name, instructions, MCP servers, skills, working folder and source folders for one project.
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
  const t = useT();
  const [name, setName] = useState(project?.name ?? "");
  const [instructions, setInstructions] = useState(project?.instructions ?? "");
  const [mcpServerIds, setMcpServerIds] = useState(project?.mcpServerIds ?? null);
  const [skills, setSkills] = useState(() => skillsDraft(project));
  // The folder saves on its own, and a new one starts with its skills off.
  const [folder, setFolder] = useState(() => savedFolder(project));
  const [sandboxFolder, setSandboxFolder] = useState(
    project?.sandboxWorkingFolder ?? false,
  );
  const [memoryMode, setMemoryMode] = useState<ProjectMemoryMode>(
    project?.memoryMode ?? "default",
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
    setMcpServerIds(project?.mcpServerIds ?? null);
    setSkills(skillsDraft(project));
    setFolder(savedFolder(project));
    setSandboxFolder(project?.sandboxWorkingFolder ?? false);
    setMemoryMode(project?.memoryMode ?? "default");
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
  const previousMcpServerIds = project.mcpServerIds ?? null;
  const mcpChanged =
    mcpServerIds !== previousMcpServerIds &&
    (mcpServerIds === null ||
      previousMcpServerIds === null ||
      mcpServerIds.length !== previousMcpServerIds.length ||
      mcpServerIds.some((id) => !previousMcpServerIds.includes(id)));
  const skillChoicesChanged = !sameChoices(skills.choices, project.skillChoices ?? {});
  const folderSkillsChanged = skills.folder !== folder.skills;
  const sandboxChanged =
    sandboxFolder !== (project.sandboxWorkingFolder ?? false);
  const memoryModeChanged = memoryMode !== (project.memoryMode ?? "default");
  const dirty =
    nameChanged ||
    instructionsChanged ||
    mcpChanged ||
    skillChoicesChanged ||
    folderSkillsChanged ||
    sandboxChanged ||
    memoryModeChanged;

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
      if (mcpChanged) {
        await updateStoredChatProject(target.id, { mcpServerIds });
        void refreshContextUsage({ invalidate: true });
      }
      if (skillChoicesChanged || folderSkillsChanged) {
        await updateStoredChatProject(target.id, {
          ...(skillChoicesChanged ? { skillChoices: skills.choices } : {}),
          ...(folderSkillsChanged ? { folderSkills: skills.folder } : {}),
        });
        forgetProjectSkills(target.id);
        void refreshContextUsage({ invalidate: true });
      }
      if (sandboxChanged) {
        await updateStoredChatProject(target.id, {
          sandboxWorkingFolder: sandboxFolder,
        });
      }
      if (memoryModeChanged) {
        await updateStoredChatProject(target.id, { memoryMode });
        void refreshContextUsage({ invalidate: true });
      }
      onOpenChange(false);
    } catch (err) {
      toast.error(t("projectDialog.edit.saveFailed"), {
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
          <DialogTitle className="text-ui-21">
            {t("projectDialog.edit.title")}
          </DialogTitle>
          <DialogDescription className="sr-only">
            {t("projectDialog.edit.description")}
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
            placeholder={t("projectDialog.create.projectName")}
            aria-label={t("projectDialog.create.projectName")}
            className="min-w-0 flex-1 bg-transparent py-4 pr-4 pl-3.5 text-base outline-none placeholder:text-muted-foreground disabled:cursor-not-allowed"
          />
        </div>
        <div className="flex flex-col gap-1.5">
          <label
            htmlFor="edit-project-instructions"
            className="text-ui-15 font-medium text-foreground"
          >
            {t("projectDialog.edit.instructions")}
          </label>
          <p className="text-ui-13 text-muted-foreground">
            {t("projectDialog.edit.instructionsHint")}
          </p>
          <Textarea
            id="edit-project-instructions"
            value={instructions}
            onChange={(e) => setInstructions(e.target.value)}
            disabled={busy || folderBusy}
            rows={4}
            placeholder={t("projectDialog.edit.instructionsPlaceholder")}
            className="mt-0.5 resize-none rounded-xl"
          />
        </div>
        <ProjectMemorySection
          key={`memory-${project.id}`}
          projectId={project.id}
          value={memoryMode}
          onChange={setMemoryMode}
          disabled={busy || folderBusy}
        />
        <ProjectMcpServers
          key={`mcp-${project.id}`}
          value={mcpServerIds}
          onChange={setMcpServerIds}
          disabled={busy || folderBusy}
        />
        <ProjectSkillsSection
          key={`skills-${project.id}`}
          projectId={project.id}
          folder={folder.path}
          value={skills}
          onChange={setSkills}
          disabled={busy || folderBusy}
        />
        <ProjectWorkingFolder
          key={project.id}
          project={project}
          disabled={busy}
          onPendingChange={setFolderBusy}
          onSaved={(next) => {
            setFolder(savedFolder(next));
            setSkills((current) => ({ ...current, folder: next.folderSkills ?? false }));
            forgetProjectSkills(target.id);
          }}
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
            {t("projectDialog.sourceFolders.title")}
          </h3>
          <p className="text-ui-13 text-muted-foreground">
            {t("projectDialog.sourceFolders.description")}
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
            {t("projectsPage.deleteProject")}
          </Button>
          <span className="flex flex-wrap gap-2">
            <Button
              type="button"
              variant="ghost"
              disabled={busy || folderBusy}
              onClick={close}
            >
              {t("common.cancel")}
            </Button>
            <Button
              type="button"
              onClick={() => void save()}
              disabled={busy || folderBusy || !trimmedName}
            >
              {busy ? t("projectDialog.edit.saving") : t("common.save")}
            </Button>
          </span>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
