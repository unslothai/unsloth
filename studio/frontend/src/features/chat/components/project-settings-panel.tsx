// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { useIsAccountOwner } from "@/features/auth";
import { FOLDER_CARD_CLASS } from "@/features/rag/components/linked-folders-manager";
import { useT } from "@/i18n";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { type KeyboardEvent, useEffect, useRef, useState } from "react";
import { getChatProjectInstructions, setChatProjectWorkingFolder, setChatProjectWorkingFolderPath } from "../api/chat-api";
import { forgetProjectSkills, holdSendsFor } from "../api/project-skills";
import { useProjectDraft } from "../hooks/use-project-draft";
import type { ProjectRecord } from "../types";
import { imeOwnsInputKeydown, inputImeHandlers, newInputImeState } from "../utils/composer-preferences";
import { projectFolderState } from "../utils/project-folder-state";
import { refreshContextUsage } from "../utils/refresh-context-usage";
import { ProjectMcpSection } from "./project-mcp-section";
import { ProjectMemorySection } from "./project-memory";
import { ProjectSettingsRow, ProjectSettingsSection } from "./project-settings-card";
import { ProjectSkillsSection } from "./project-skills-section";
import type { WorkingFolderSelection } from "../hooks/use-desktop-folder-pick";
import { WorkingFolderPicker } from "./working-folder-picker";

const SAVE_AFTER_MS = 1000;
const FOLLOW_FOLDER_MS = 1500;
const MENU_CLOSE_MS = 250;

function useSavedText(saved: string, save: (text: string) => void) {
  const [text, setText] = useState(saved);
  const [seen, setSeen] = useState(saved);
  if (saved !== seen) {
    setSeen(saved);
    // Someone else's change shows, unless it would replace what is being typed.
    if (text.trim() === seen.trim()) setText(saved);
  }
  const unsaved = text.trim() !== saved.trim();
  const flush = useRef(() => {});
  useEffect(() => {
    flush.current = () => {
      if (unsaved) save(text.trim());
    };
  });
  useEffect(() => {
    if (!unsaved) return;
    const timer = window.setTimeout(() => flush.current(), SAVE_AFTER_MS);
    return () => window.clearTimeout(timer);
  }, [text, unsaved]);
  useEffect(() => () => flush.current(), []);
  return { text, setText, flush: () => flush.current() };
}

function ProjectName({ name, onSave }: { name: string; onSave: (name: string) => void }) {
  const t = useT();
  const field = useSavedText(name, (next) => next && onSave(next));
  const ime = useRef(newInputImeState());
  return (
    <Input
      value={field.text}
      onChange={(event) => field.setText(event.target.value)}
      onFocus={() => inputImeHandlers(ime.current).onFocus()}
      onBlur={() => {
        inputImeHandlers(ime.current).onBlur();
        if (field.text.trim()) field.flush();
        else field.setText(name);
      }}
      onCompositionStart={() => inputImeHandlers(ime.current).onCompositionStart()}
      onCompositionEnd={(event) => inputImeHandlers(ime.current).onCompositionEnd(event)}
      onKeyUp={(event) => inputImeHandlers(ime.current).onKeyUp(event)}
      onKeyDown={(event: KeyboardEvent<HTMLInputElement>) => {
        if (imeOwnsInputKeydown(event, ime.current, { modifiedEnterSubmits: true })) return;
        if (event.key === "Enter") event.currentTarget.blur();
      }}
      maxLength={120}
      placeholder={t("projectDialog.create.projectName")}
      aria-label={t("projectDialog.create.projectName")}
      className="h-10 px-4"
    />
  );
}

function ProjectInstructions({ value, onSave }: { value: string; onSave: (value: string) => void }) {
  const t = useT();
  const field = useSavedText(value, onSave);
  return (
    <Textarea
      value={field.text}
      onChange={(event) => field.setText(event.target.value)}
      onBlur={field.flush}
      rows={4}
      placeholder={t("projectDialog.edit.instructionsPlaceholder")}
      aria-label={t("projectDialog.edit.instructions")}
      className="max-h-80 resize-none rounded-xl px-4 py-3"
    />
  );
}

function InstructionsFile({ project, onSave }: {
  project: ProjectRecord;
  onSave: (file: string | null) => void;
}) {
  const t = useT();
  const saved = project.instructionsFile ?? "";
  const [enabled, setEnabled] = useState(Boolean(saved));
  const [path, setPath] = useState(saved);
  const [source, setSource] = useState<"text" | "file" | null>(null);
  useEffect(() => {
    if (!saved) return;
    let active = true;
    const check = () => {
      getChatProjectInstructions(project.id).then(
        (result) => { if (active) setSource(result.source); },
        () => { if (active) setSource(null); },
      );
    };
    check();
    window.addEventListener("focus", check);
    return () => {
      active = false;
      window.removeEventListener("focus", check);
    };
  }, [project.id, saved]);

  const file = path.trim();
  const label = t("projectDialog.edit.instructionsFile");
  return (
    <div className="flex flex-col gap-2 rounded-xl border px-4 py-3">
      <label className="flex items-center justify-between gap-3 text-sm">
        {label}
        <Switch
          aria-label={label}
          checked={enabled}
          onCheckedChange={(next) => {
            setEnabled(next || Boolean(saved));
            if (!next) onSave(null);
          }}
        />
      </label>
      {enabled && (
        <>
          <div className="flex gap-2">
            <Input
              aria-label={label}
              value={path}
              onChange={(event) => setPath(event.target.value)}
              placeholder="docs/instructions.md"
              maxLength={1024}
              dir="ltr"
            />
            <Button type="button" disabled={!file || file === saved} onClick={() => onSave(file)}>
              {t("common.save")}
            </Button>
          </div>
          <p role="status" className={cn("text-ui-13 text-muted-foreground", file === saved && source === "text" && "text-amber-700 dark:text-amber-400")}>
            {file !== saved || !source
              ? t("projectDialog.edit.instructionsPath")
              : source === "file" ? t("projectDialog.edit.instructionsReady") : t("projectDialog.edit.instructionsFallback")}
          </p>
        </>
      )}
    </div>
  );
}

export function ProjectSettingsPanel({ project, showFolder = false, onDelete, className }: {
  project: ProjectRecord;
  showFolder?: boolean;
  onDelete: () => void;
  className?: string;
}) {
  const t = useT();
  const isOwner = useIsAccountOwner();
  const { draft, change, adopt } = useProjectDraft(project);
  const folder = projectFolderState(draft);
  const folderRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const folder = folderRef.current;
    if (!showFolder || !folder?.parentElement) return;
    const show = () => folder.scrollIntoView({ block: "center" });
    // The lists above it load after this and would push it away.
    const observer = new ResizeObserver(show);
    observer.observe(folder.parentElement);
    // The menu that led here focuses its button as it closes, which scrolls back up.
    const afterMenu = window.setTimeout(show, MENU_CLOSE_MS);
    const timer = window.setTimeout(() => observer.disconnect(), FOLLOW_FOLDER_MS);
    return () => {
      observer.disconnect();
      window.clearTimeout(afterMenu);
      window.clearTimeout(timer);
    };
  }, [showFolder]);

  const recount = () => void refreshContextUsage({ invalidate: true });
  const skillsChanged = () => {
    forgetProjectSkills(project.id);
    recount();
  };
  async function chooseFolder(selection: WorkingFolderSelection | null) {
    adopt(
      selection && "serverPath" in selection
        ? await setChatProjectWorkingFolderPath(project.id, selection.serverPath)
        : await setChatProjectWorkingFolder(project.id, selection?.token ?? null),
    );
    skillsChanged();
  }

  return (
    <div className={cn("flex min-w-0 flex-col gap-9", className)} data-project-settings="">
      <ProjectSettingsSection title={t("projectDialog.create.projectName")}>
        <ProjectName name={draft.name} onSave={(name) => change({ name })} />
      </ProjectSettingsSection>
      <ProjectSettingsSection title={t("projectDialog.edit.instructions")} hint={t("projectDialog.edit.instructionsHint")}>
        <ProjectInstructions value={draft.instructions ?? ""} onSave={(instructions) => change({ instructions }, recount)} />
        <div className="flex flex-wrap gap-1.5 text-xs text-muted-foreground" dir="ltr">
          {["{{project_name}}", ...(isOwner ? ["{{project_dir}}"] : []), "{{$date}}", "{{$time}}", "{{$now}}"].map((variable) => (
            <code key={variable} className="rounded bg-muted px-1.5 py-0.5">{variable}</code>
          ))}
        </div>
        {isOwner && (
          <InstructionsFile
            key={JSON.stringify([project.id, project.instructionsFile, project.workingFolder])}
            project={project}
            onSave={(instructionsFile) => change({ instructionsFile, instructionsFileFor: project.workingFolder ?? null }, recount)}
          />
        )}
      </ProjectSettingsSection>
      <ProjectMemorySection
        projectId={project.id}
        value={draft.memoryMode ?? "default"}
        onChange={(memoryMode) => change({ memoryMode }, recount)}
      />
      <ProjectMcpSection
        value={draft.mcpServerIds ?? null}
        onChange={(mcpServerIds) => change({ mcpServerIds }, recount)}
      />
      <ProjectSkillsSection
        projectId={project.id}
        folder={draft.workingFolder ?? null}
        value={{ choices: draft.skillChoices ?? {}, folder: draft.folderSkills ?? false }}
        onChange={(next) => holdSendsFor(change(next, skillsChanged))}
      />
      <div ref={folderRef} className="flex flex-col gap-2.5">
        <WorkingFolderPicker value={folder.chosen ? folder.label : null} detail={folder} onChange={chooseFolder} />
        {folder.chosen && (
          <div className={FOLDER_CARD_CLASS}>
            <ProjectSettingsRow label={t("projectDialog.edit.sandboxLabel")} detail={t("projectDialog.edit.sandboxHint")}>
              <Switch
                checked={draft.sandboxWorkingFolder ?? false}
                onCheckedChange={(sandboxWorkingFolder) => change({ sandboxWorkingFolder })}
                aria-label={t("projectDialog.edit.sandboxLabel")}
              />
            </ProjectSettingsRow>
          </div>
        )}
      </div>
      <Button type="button" variant="destructive" className="self-start" onClick={onDelete}>
        <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} data-icon="inline-start" />
        {t("projectsPage.deleteProject")}
      </Button>
    </div>
  );
}

export function ProjectSettingsDialog({ onClose, onDelete, ...panel }: Omit<Parameters<typeof ProjectSettingsPanel>[0], "className"> & {
  onClose: () => void;
}) {
  const t = useT();
  return (
    <Dialog open={true} onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        className="corner-squircle dialog-soft-surface grid-cols-[minmax(0,1fr)] sm:max-w-2xl"
      >
        <DialogHeader>
          <DialogTitle className="text-ui-21">{t("projectDialog.edit.title")}</DialogTitle>
        </DialogHeader>
        <ProjectSettingsPanel
          {...panel}
          onDelete={() => {
            onClose();
            onDelete();
          }}
        />
      </DialogContent>
    </Dialog>
  );
}
