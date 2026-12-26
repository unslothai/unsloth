// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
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
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { isModEnter } from "@/features/settings/lib/keyboard-shortcuts";
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { skillMentionText } from "@/components/assistant-ui/skill-mention-token";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useT } from "@/i18n";
import {
  ChevronLeftStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { useRevealLabel } from "@/features/library/reveal";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { FolderOpenIcon } from "@/lib/folder-icons";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { matchesSearch, searchTerms } from "@/lib/search-match";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  ArrowUpRight01Icon,
  BubbleChatIcon,
  Cancel01Icon,
  Copy01Icon,
  Download01Icon,
  Edit03Icon,
  MoreHorizontalIcon,
  PlusSignIcon,
  Refresh01Icon,
  Scroll01Icon,
  Search01Icon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  type ChangeEvent,
  type ReactElement,
  type ReactNode,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  createSkill,
  deleteSkill,
  exportSkill,
  getSkillManifest,
  getSkillSource,
  isValidSkillName,
  listSkills,
  saveSkillSource,
  setSkillEnabled,
  showSkillFile,
  type SkillManifest,
  type SkillRecord,
  updateSkill,
  useSkillsCatalog,
} from "../api/skills-api";
import { noteRecentSkills } from "../api/recent-skills";
import { askChatModel } from "../prompt-enhance";
import { useSkillsSwitchStore } from "../stores/skills-switch-store";
import {
  DRAFT_SYSTEM, type DraftedSkill, draftPrompt, freeSkillName, parseSkillDraft, revisePrompt,
} from "../utils/skill-draft";
import { ReadyPanel } from "./ready-panel";
import { SkillStart } from "./skill-start";

const DRAFT_LENGTH = 4000;

type EditDraft = { description: string; instructions: string };
export type SkillsDialogView =
  | { kind: "new" }
  | { kind: "skill"; key: string }
  | { kind: "ready"; key: string; example?: string };

const EMPTY_DRAFT: DraftedSkill = { name: "", description: "", instructions: "", example: "" };

export function SkillIcon({ className }: { className?: string }): ReactElement {
  return (
    <span
      className={cn(
        "flex size-10 shrink-0 items-center justify-center rounded-[10px] border border-border/70 bg-background text-muted-foreground dark:border-white/10 dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]",
        className,
      )}
    >
      <HugeiconsIcon icon={Scroll01Icon} strokeWidth={1.75} className="size-5" />
    </span>
  );
}

// Shadowed rows share a name, so skills are keyed by source too.
export const skillKey = (skill: SkillRecord) => `${skill.source}:${skill.name}`;

function describe(cause: unknown): string | undefined {
  return cause instanceof Error ? cause.message : undefined;
}

function isEditable(skill: SkillRecord): boolean {
  return skill.valid && skill.source === "agents" && !skill.linked;
}

export function ChatSkillsDialog({
  target,
  onClose,
  onImport,
}: {
  target: SkillsDialogView | null;
  onClose: () => void;
  onImport: (from: "github" | "file") => void;
}): ReactElement {
  const t = useT();
  const navigate = useNavigate();
  const open = target !== null;
  const { skills, loading } = useSkillsCatalog();
  const [view, setView] = useState<SkillsDialogView>(target ?? { kind: "new" });
  const [newDraft, setNewDraft] = useState<DraftedSkill>(EMPTY_DRAFT);
  const [starting, setStarting] = useState(true);
  const drafting = useRef<AbortController | null>(null);
  const [writing, setWriting] = useState(false);
  const [writeError, setWriteError] = useState<string | null>(null);
  const [change, setChange] = useState("");
  const [request, setRequest] = useState("");
  const [template, setTemplate] = useState<DraftedSkill | null>(null);
  const [draft, setDraft] = useState<EditDraft | null>(null);
  const [manifests, setManifests] = useState<ReadonlyMap<string, SkillManifest>>(
    () => new Map(),
  );
  const inflight = useRef(new Set<string>());
  // Bumped on catalog change so a stale read cannot land after it.
  const manifestGeneration = useRef(0);
  const [pending, setPending] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [sourceDirty, setSourceDirty] = useState(false);
  const [creating, setCreating] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [changing, setChanging] = useState<string | null>(null);
  const [confirmingDelete, setConfirmingDelete] = useState<SkillRecord | null>(null);
  const [confirmingDiscard, setConfirmingDiscard] = useState<(() => void) | null>(null);
  // Reseeded on render so the first frame after opening is already reset.
  const [seenTarget, setSeenTarget] = useState(target);
  if (target !== seenTarget) {
    setSeenTarget(target);
    if (target) {
      setView(target);
      setNewDraft(EMPTY_DRAFT);
      setStarting(true);
      setWriteError(null);
      setChange("");
      setRequest("");
      setTemplate(null);
      setDraft(null);
      setEditing(false);
      setSourceDirty(false);
      setManifests(new Map());
      setConfirmingDelete(null);
      setConfirmingDiscard(null);
    }
  }
  useEffect(() => {
    if (open) void listSkills(true).catch(() => undefined);
    else drafting.current?.abort();
  }, [open]);
  useEffect(() => () => drafting.current?.abort(), []);
  const sourceLabel = (source: SkillRecord["source"]) =>
    source === "agents"
      ? t("skills.sourceAgents")
      : source === "claude"
        ? t("skills.sourceClaude")
        : t("skills.sourceBundled");

  const selected =
    view.kind !== "new" ? (skills.find((skill) => skillKey(skill) === view.key) ?? null) : null;
  const readable = selected !== null && selected.valid && !selected.shadowed;
  const broken =
    selected !== null && !selected.valid && selected.source === "agents" && !selected.linked;

  const readManifest = (skill: SkillRecord, replace = false) => {
    const name = skill.name;
    if (!skill.valid || skill.shadowed || (!replace && inflight.current.has(name))) return;
    inflight.current.add(name);
    const generation = manifestGeneration.current;
    getSkillManifest(name)
      .then((manifest) => {
        if (generation !== manifestGeneration.current) return;
        setManifests((prev) =>
          replace || !prev.has(name) ? new Map(prev).set(name, manifest) : prev,
        );
      })
      .catch((cause: unknown) => {
        if (generation !== manifestGeneration.current) return;
        toast.error(t("skills.openError"), { description: describe(cause) });
        onClose();
      })
      .finally(() => {
        inflight.current.delete(name);
      });
  };

  // Only the winning row may use a name-keyed manifest; a shadowed copy shares the name.
  const manifest = readable ? (manifests.get(selected.name) ?? null) : null;

  const [seenSkills, setSeenSkills] = useState(skills);
  if (skills !== seenSkills) {
    setSeenSkills(skills);
    setManifests((prev) => {
      const kept = selected ? prev.get(selected.name) : undefined;
      return kept && selected ? new Map([[selected.name, kept]]) : new Map();
    });
  }
  useEffect(() => {
    manifestGeneration.current += 1;
    if (selected) readManifest(selected, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed on the catalog alone
  }, [skills]);
  const editable = selected !== null && isEditable(selected);
  const reading = view.kind === "skill" && selected !== null && !broken && !editing;
  const newStarted =
    newDraft !== template && (newDraft.name !== "" || newDraft.description !== "" || newDraft.instructions !== "");
  const dirty = view.kind === "new" ? newStarted || request.trim() !== "" : draft !== null || sourceDirty;
  const busy = pending !== null || creating || exporting;

  async function write(prompt: string, about: string, before: DraftedSkill | null) {
    const controller = new AbortController();
    drafting.current?.abort();
    drafting.current = controller;
    const taken = new Set(skills.map((skill) => skill.name));
    let shown = false;
    const show = (text: string) => {
      if (drafting.current !== controller) return;
      shown = true;
      const drafted = parseSkillDraft(text, about);
      setNewDraft({ ...drafted, name: freeSkillName(drafted.name, taken) });
    };
    setStarting(false);
    setWriting(true);
    setWriteError(null);
    try {
      show(await askChatModel(DRAFT_SYSTEM, prompt, DRAFT_LENGTH, controller.signal, show));
      setChange("");
    } catch (cause) {
      if (drafting.current === controller && !controller.signal.aborted) {
        setWriteError(describe(cause) ?? t("desktopStartup.somethingWrong"));
      }
      // Half a rewrite must not replace the draft it started from.
      if (before) setNewDraft(before);
      else if (drafting.current === controller && !shown) setStarting(true);
    } finally {
      if (drafting.current === controller) {
        drafting.current = null;
        setWriting(false);
      }
    }
  }

  function describeSkill() {
    setNewDraft(EMPTY_DRAFT);
    void write(draftPrompt(request), request, null);
  }

  function backToStart() {
    setNewDraft(EMPTY_DRAFT);
    setTemplate(null);
    setWriteError(null);
    setStarting(true);
  }

  function revise() {
    if (change.trim() && !writing) void write(revisePrompt(newDraft, change), newDraft.description, newDraft);
  }

  function stopWriting() {
    drafting.current?.abort();
    drafting.current = null;
    setWriting(false);
  }

  const trimmedName = newDraft.name.trim();
  const nameInvalid = trimmedName.length > 0 && !isValidSkillName(trimmedName);
  const canCreate =
    trimmedName.length > 0 &&
    !nameInvalid &&
    newDraft.description.trim().length > 0 &&
    newDraft.instructions.trim().length > 0;
  const canSave =
    editable &&
    draft !== null &&
    draft.description.trim().length > 0 &&
    draft.instructions.trim().length > 0;

  function handleOpenChange(next: boolean) {
    if (!next && busy) return;
    if (!next && dirty) {
      setConfirmingDiscard(() => onClose);
      return;
    }
    if (!next) onClose();
  }

  const toggle = async (name: string, enabled: boolean) => {
    setChanging(name);
    try {
      await setSkillEnabled(name, enabled);
      return true;
    } catch (cause) {
      toast.error(t("skills.updateError"), { description: describe(cause) });
      return false;
    } finally {
      setChanging(null);
    }
  };

  async function showFile(name: string, action: "open" | "reveal") {
    try {
      await showSkillFile(name, action);
    } catch (cause) {
      toast.error(t("skills.openError"), { description: describe(cause) });
    }
  }

  async function copyMarkdown(markdown: string) {
    if (await copyToClipboard(markdown)) toast.success(t("settings.agents.copied"));
    else toast.error(t("linkMenu.copyFailed"));
  }

  async function tryNow(skill: SkillRecord, prompt = "") {
    if (!skill.enabled && !(await toggle(skill.name, true))) return;
    const skillsSwitch = useSkillsSwitchStore.getState();
    if (skillsSwitch.on === false) skillsSwitch.setOn(true);
    noteRecentSkills([skill.name]);
    onClose();
    useSettingsDialogStore.getState().closeDialog();
    void navigate({ to: "/chat", search: { q: `${skillMentionText("", skill.name)}${prompt}` } });
  }

  const editDraft = (patch: Partial<EditDraft>) => {
    if (!manifest) return;
    setDraft((prev) => {
      const current = prev ?? {
        description: manifest.description,
        instructions: manifest.instructions,
      };
      const next = { ...current, ...patch };
      return next.description === manifest.description &&
        next.instructions === manifest.instructions
        ? null
        : next;
    });
  };

  async function save() {
    if (!selected || !manifest || !draft || !canSave || pending !== null) return;
    const name = selected.name;
    const description = draft.description.trim();
    const instructions = draft.instructions.trim();
    setPending(name);
    try {
      await updateSkill(name, { description, instructions });
      setManifests((prev) =>
        new Map(prev).set(name, { ...manifest, description, instructions }),
      );
      setDraft(null);
      setEditing(false);
      toast.success(t("skills.saved", { name }));
    } catch (cause) {
      toast.error(t("skills.saveError"), { description: describe(cause) });
    } finally {
      setPending(null);
    }
  }

  async function create() {
    if (creating || writing || !canCreate) return;
    setCreating(true);
    try {
      const created = await createSkill({
        name: trimmedName,
        description: newDraft.description.trim(),
        instructions: newDraft.instructions.trim(),
      });
      setView({ kind: "ready", key: skillKey(created), example: newDraft.example });
      setNewDraft(EMPTY_DRAFT);
      readManifest(created);
    } catch (cause) {
      toast.error(t("skills.saveError"), { description: describe(cause) });
    } finally {
      setCreating(false);
    }
  }

  async function exportSelected() {
    if (!selected || exporting) return;
    const name = selected.name;
    setExporting(true);
    try {
      const blob = await exportSkill(name);
      await downloadFile(blob, `${name}.zip`, "application/zip");
    } catch (cause) {
      if (!isDownloadCancelled(cause)) {
        toast.error(t("skills.exportError"), { description: describe(cause) });
      }
    } finally {
      setExporting(false);
    }
  }

  async function remove(skill: SkillRecord) {
    if (pending !== null) return;
    setPending(skill.name);
    try {
      await deleteSkill(skill.name, !skill.valid);
      setManifests((prev) => {
        const map = new Map(prev);
        map.delete(skill.name);
        return map;
      });
      setDraft(null);
      onClose();
      toast.success(t("skills.deleted", { name: skill.name }));
    } catch (cause) {
      toast.error(t("skills.deleteError"), { description: describe(cause) });
    } finally {
      setPending(null);
    }
  }

  const sourceBadge = (source: SkillRecord["source"]) => (
    <Badge variant={source === "agents" ? "secondary" : "outline"}>{sourceLabel(source)}</Badge>
  );

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent className="rounded-3xl shadow-border ring-0 max-sm:flex max-sm:flex-col max-sm:overflow-hidden sm:max-w-2xl">
        {view.kind === "ready" && selected ? (
          <>
            <DialogHeader className="sr-only">
              <DialogTitle>{t("settings.connectors.ready", { name: selected.name })}</DialogTitle>
              <DialogDescription>{selected.description}</DialogDescription>
            </DialogHeader>
            <ReadyPanel
              icon={<SkillIcon />}
              name={selected.name}
              detail={t("skills.readyHint", { name: selected.name })}
              prompts={[view.example?.trim() || t("settings.connectors.whatCan", { name: selected.name })]}
              onTry={(prompt) => void tryNow(selected, view.example?.trim() ? view.example : prompt)}
              secondary={{ label: t("skills.openSkill"), run: () => setView({ kind: "skill", key: view.key }) }}
            />
          </>
        ) : view.kind === "new" && starting ? (
          <>
            <DialogHeader className="pr-8">
              <DialogTitle>{t("skills.startTitle")}</DialogTitle>
              <DialogDescription>{t("skills.startHint")}</DialogDescription>
            </DialogHeader>
            <div className="hover-scrollbar min-h-0 min-w-0 max-h-[min(70dvh,680px)] -mr-7 overflow-y-auto pr-7 max-sm:flex-1 max-sm:max-h-none">
              <SkillStart
                request={request}
                error={writeError}
                onRequest={setRequest}
                onDescribe={describeSkill}
                onTemplate={({ name, description, instructions, example }) => {
                  const drafted = {
                    name: freeSkillName(name, new Set(skills.map((skill) => skill.name))), description, instructions, example,
                  };
                  setNewDraft(drafted);
                  setTemplate(drafted);
                  setWriteError(null);
                  setStarting(false);
                }}
                onByHand={() => {
                  setWriteError(null);
                  setStarting(false);
                }}
                onImport={onImport}
              />
            </div>
          </>
        ) : reading ? (
          <SkillView
            skill={selected}
            path={manifest?.path ?? selected.path ?? null}
            instructions={manifest?.instructions ?? null}
            loading={readable && !manifest}
            busy={busy || changing !== null}
            exporting={exporting}
            notice={
              !selected.valid
                ? (selected.error ?? t("skills.invalid"))
                : selected.shadowed
                  ? t("skills.shadowedBy", {
                      source: selected.shadowed_by ? sourceLabel(selected.shadowed_by) : "",
                    })
                  : null
            }
            onToggle={(checked) => void toggle(selected.name, checked)}
            onShowFile={readable ? (action) => void showFile(selected.name, action) : undefined}
            onCopy={manifest ? () => void copyMarkdown(manifest.markdown) : undefined}
            onEdit={editable && manifest ? () => setEditing(true) : undefined}
            onExport={readable ? () => void exportSelected() : undefined}
            onDelete={editable ? () => setConfirmingDelete(selected) : undefined}
            onTry={readable && selected.user_invocable !== false ? () => void tryNow(selected) : undefined}
          />
        ) : (
          <>
            <DialogHeader className="min-w-0 pr-8">
              <div className="flex min-w-0 items-center gap-2">
                <DialogTitle className="truncate">
                  {view.kind === "new" ? t("skills.newSkill") : (selected?.name ?? "")}
                </DialogTitle>
                {writing ? (
                  <span className="flex shrink-0 items-center gap-1.5 text-xs text-muted-foreground" role="status">
                    <Spinner className="size-3.5" /> {t("skills.writing")}
                  </span>
                ) : null}
                {selected ? sourceBadge(selected.source) : null}
                {selected?.user_invocable === false ? (
                  <Badge variant="outline" title={t("skills.agentOnlyHint")}>
                    {t("skills.agentOnly")}
                  </Badge>
                ) : null}
                {dirty && view.kind === "skill" ? (
                  <span className="shrink-0 text-xs text-muted-foreground">{t("skills.unsaved")}</span>
                ) : null}
              </div>
              <DialogDescription className={view.kind === "new" ? "sr-only" : "truncate"}>
                {view.kind === "new"
                  ? t("skills.createDescription")
                  : (manifest?.path ?? selected?.path ?? sourceLabel(selected?.source ?? "agents"))}
              </DialogDescription>
            </DialogHeader>

            <div className="hover-scrollbar min-h-0 min-w-0 max-h-[min(62dvh,640px)] -mr-7 overflow-y-auto pr-7 max-sm:flex-1 max-sm:max-h-none">
              {view.kind === "new" ? (
                <Editor
                  formId="skill-new-form"
                  nameField={
                    <Field
                      htmlFor="skill-name"
                      label={t("skills.nameLabel")}
                      hint={nameInvalid ? t("skills.nameInvalid") : t("skills.nameHint")}
                      invalid={nameInvalid}
                    >
                      <Input
                        id="skill-name"
                        value={newDraft.name}
                        autoFocus={true}
                        autoComplete="off"
                        spellCheck={false}
                        maxLength={64}
                        disabled={creating || writing}
                        aria-label={t("skills.nameLabel")}
                        aria-invalid={nameInvalid || undefined}
                        placeholder={t("skills.namePlaceholder")}
                        onChange={(event) =>
                          setNewDraft((prev) => ({ ...prev, name: event.target.value }))
                        }
                        className="font-mono text-sm"
                      />
                    </Field>
                  }
                  description={newDraft.description}
                  instructions={newDraft.instructions}
                  disabled={creating || writing}
                  onDescription={(value) => setNewDraft((prev) => ({ ...prev, description: value }))}
                  onInstructions={(value) =>
                    setNewDraft((prev) => ({ ...prev, instructions: value }))
                  }
                  onSubmit={() => void create()}
                />
              ) : selected && broken ? (
                <BrokenSkill
                  key={skillKey(selected)}
                  skill={selected}
                  disabled={pending !== null}
                  onDirty={setSourceDirty}
                  onSaved={(name) => {
                    setSourceDirty(false);
                    toast.success(t("skills.saved", { name }));
                  }}
                />
              ) : selected ? (
                <Editor
                  formId="skill-edit-form"
                  description={draft?.description ?? manifest?.description ?? selected.description}
                  instructions={draft?.instructions ?? manifest?.instructions ?? ""}
                  disabled={pending === selected.name}
                  onDescription={(value) => editDraft({ description: value })}
                  onInstructions={(value) => editDraft({ instructions: value })}
                  onSubmit={() => void save()}
                />
              ) : null}
            </div>

            {view.kind === "new" && writeError ? (
              <p role="alert" className="text-sm text-destructive">{writeError}</p>
            ) : null}
            <div className="flex flex-wrap items-center justify-end gap-2">
                {view.kind === "new" ? (
                  <>
                    {newDraft.instructions.trim() || writing ? (
                      <Input
                        value={change}
                        disabled={creating || writing}
                        aria-label={t("skills.askChange")}
                        placeholder={t("skills.askChange")}
                        onChange={(event) => setChange(event.target.value)}
                        onKeyDown={(event) => {
                          if (event.key !== "Enter" || event.nativeEvent.isComposing) return;
                          event.preventDefault();
                          revise();
                        }}
                        className="me-auto min-w-48 flex-1 rounded-full"
                        data-skill-change=""
                      />
                    ) : null}
                    {writing ? (
                      <Button type="button" variant="outline" onClick={stopWriting}>{t("characters.voice.stop")}</Button>
                    ) : change.trim() ? (
                      <Button type="button" variant="outline" disabled={creating} onClick={revise}>{t("skills.change")}</Button>
                    ) : (
                      <Button type="button" variant="ghost" disabled={creating} onClick={() => {
                        if (newStarted) setConfirmingDiscard(() => backToStart);
                        else backToStart();
                      }}>
                        {t("characters.editor.back")}
                      </Button>
                    )}
                    <Button variant="primary" type="submit" form="skill-new-form" disabled={creating || writing || !canCreate}>
                      {creating ? <Spinner /> : null}
                      {t("skills.create")}
                    </Button>
                  </>
                ) : broken ? (
                  <>
                    <Button
                      type="button"
                      variant="destructive"
                      disabled={busy}
                      onClick={() => setConfirmingDelete(selected)}
                      className="text-destructive hover:text-destructive"
                    >
                      {t("common.delete")}
                    </Button>
                    <Button type="submit" form={BROKEN_FORM} disabled={busy || !sourceDirty}>
                      {t("skills.save")}
                    </Button>
                  </>
                ) : (
                  <>
                    <Button
                      type="button"
                      variant="ghost"
                      disabled={pending !== null}
                      onClick={() => {
                        setDraft(null);
                        setEditing(false);
                      }}
                    >
                      {t("common.cancel")}
                    </Button>
                    <Button type="submit" form="skill-edit-form" disabled={pending !== null || !canSave}>
                      {pending !== null ? <Spinner /> : null}
                      {t("skills.save")}
                    </Button>
                  </>
                )}
            </div>
          </>
        )}
      </DialogContent>

      <AlertDialog
        open={open && confirmingDelete !== null}
        onOpenChange={(next) => {
          if (!next) setConfirmingDelete(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("skills.deleteTitle")}</AlertDialogTitle>
            <AlertDialogDescription>
              {t("skills.deleteDescription", { name: confirmingDelete?.name ?? "" })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                const skill = confirmingDelete;
                setConfirmingDelete(null);
                if (skill) void remove(skill);
              }}
            >
              {t("common.delete")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      <AlertDialog
        open={open && confirmingDiscard !== null}
        onOpenChange={(next) => {
          if (!next) setConfirmingDiscard(null);
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("skills.discardTitle")}</AlertDialogTitle>
            <AlertDialogDescription>
              {t("skills.discardDescription", {
                name: view.kind === "skill" ? (selected?.name ?? "") : t("skills.newSkill"),
              })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                const next = confirmingDiscard;
                setConfirmingDiscard(null);
                setSourceDirty(false);
                setDraft(null);
                setNewDraft(EMPTY_DRAFT);
                next?.();
              }}
            >
              {t("skills.discard")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </Dialog>
  );
}

function SkillView({
  skill,
  path,
  instructions,
  loading,
  busy,
  exporting,
  notice,
  onToggle,
  onShowFile,
  onCopy,
  onEdit,
  onExport,
  onDelete,
  onTry,
}: {
  skill: SkillRecord;
  path: string | null;
  instructions: string | null;
  loading: boolean;
  busy: boolean;
  exporting: boolean;
  notice: string | null;
  onToggle: (enabled: boolean) => void;
  onShowFile?: (action: "open" | "reveal") => void;
  onCopy?: () => void;
  onEdit?: () => void;
  onExport?: () => void;
  onDelete?: () => void;
  onTry?: () => void;
}): ReactElement {
  const t = useT();
  const usable = skill.valid && !skill.shadowed;
  const on = usable && skill.enabled;
  const details = detailsOf(skill, t);
  const revealLabel = useRevealLabel();
  return (
    <>
      <DialogHeader className="min-w-0 gap-4">
        <div className="flex items-start justify-between pr-9">
          <SkillIcon className="size-11" />
          <div className="-mt-2.5 flex h-8 items-center gap-2">
            <Switch
              checked={on}
              disabled={!usable || busy}
              aria-label={t(skill.enabled ? "skills.disable" : "skills.enable", { name: skill.name })}
              onCheckedChange={onToggle}
            />
            {onShowFile || onCopy || onEdit || onExport ? (
              <DropdownMenu>
                <DropdownMenuTrigger asChild={true}>
                  <Button
                    type="button"
                    size="icon-sm"
                    variant="ghost"
                    disabled={busy}
                    aria-label={`${t("library.menu.moreActions")} · ${skill.name}`}
                  >
                    {exporting ? <Spinner /> : <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={2} />}
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end">
                  {onShowFile && revealLabel ? (
                    <>
                      <DropdownMenuItem onSelect={() => onShowFile("open")}>
                        <HugeiconsIcon icon={ArrowUpRight01Icon} strokeWidth={1.75} />
                        {t("shell.search.footer.open")}
                      </DropdownMenuItem>
                      <DropdownMenuItem onSelect={() => onShowFile("reveal")}>
                        <HugeiconsIcon icon={FolderOpenIcon} strokeWidth={1.75} />
                        {revealLabel}
                      </DropdownMenuItem>
                    </>
                  ) : null}
                  {onCopy ? (
                    <DropdownMenuItem onSelect={onCopy}>
                      <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.75} />
                      {t("skills.copyMarkdown")}
                    </DropdownMenuItem>
                  ) : null}
                  {onCopy && (onEdit || onExport) ? <DropdownMenuSeparator /> : null}
                  {onEdit ? (
                    <DropdownMenuItem onSelect={onEdit}>
                      <HugeiconsIcon icon={Edit03Icon} strokeWidth={1.75} />
                      {t("settings.apiKeys.audioApi.edit")}
                    </DropdownMenuItem>
                  ) : null}
                  {onExport ? (
                    <DropdownMenuItem onSelect={onExport}>
                      <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} />
                      {t("common.export")}
                    </DropdownMenuItem>
                  ) : null}
                </DropdownMenuContent>
              </DropdownMenu>
            ) : null}
          </div>
        </div>
        <div className="flex min-w-0 flex-col gap-1.5">
          <div className="flex min-w-0 flex-wrap items-center gap-x-2.5 gap-y-1">
            <DialogTitle className="min-w-0 text-xl [overflow-wrap:anywhere]">{skill.name}</DialogTitle>
            {on ? null : <Badge variant="outline">{t("skills.off")}</Badge>}
            {skill.user_invocable === false ? (
              <Badge variant="outline" title={t("skills.agentOnlyHint")}>
                {t("skills.agentOnly")}
              </Badge>
            ) : null}
            <span className="text-xl text-muted-foreground">{t("skills.one")}</span>
          </div>
          <DialogDescription className="line-clamp-3 text-sm" title={skill.description}>
            {skill.description}
          </DialogDescription>
        </div>
      </DialogHeader>
      {notice ? (
        <p
          className={cn(
            "rounded-lg px-4 py-3 text-xs leading-relaxed",
            skill.valid
              ? "bg-muted/50 text-muted-foreground"
              : "border border-destructive/30 bg-destructive/5 text-destructive",
          )}
        >
          {notice}
        </p>
      ) : null}
      {loading ? (
        <div className="flex h-[min(26rem,46dvh)] items-center justify-center rounded-2xl border border-border bg-muted/60 dark:border-border/60 dark:bg-muted/20">
          <Spinner />
        </div>
      ) : instructions === null ? null : (
        <div className="flex h-[min(26rem,46dvh)] min-h-0 flex-col rounded-2xl border border-border bg-muted/60 py-3 pe-1.5 dark:border-border/60 dark:bg-muted/20 max-sm:h-auto max-sm:flex-1">
          <MarkdownPreview
            markdown={instructions}
            inert={true}
            className="min-h-0 max-h-none flex-1 rounded-none border-0 bg-transparent px-5 py-2 text-ui-13"
          />
        </div>
      )}
      {path || details.length > 0 ? (
        <div className="flex min-w-0 flex-col gap-1 text-xs text-muted-foreground">
          {path ? <span className="truncate font-mono" title={path}>{path}</span> : null}
          {details.length > 0 ? (
            <dl className="flex flex-wrap gap-x-6 gap-y-1">
              {details.map(([label, value]) => (
                <div key={label} className="flex min-w-0 gap-2">
                  <dt className="shrink-0">{label}</dt>
                  <dd className="truncate text-foreground">{value}</dd>
                </div>
              ))}
            </dl>
          ) : null}
        </div>
      ) : null}
      {onDelete || onTry ? (
        <div className="flex items-center justify-between gap-2">
          {onDelete ? (
            <Button
              type="button"
              variant="destructive"
              disabled={busy}
              onClick={onDelete}
              aria-label={t("skills.delete", { name: skill.name })}
            >
              {t("common.delete")}
            </Button>
          ) : (
            <span className="text-xs text-muted-foreground">{readOnlyReason(skill, t)}</span>
          )}
          {onTry ? (
            <Button
              type="button"
              disabled={busy}
              onClick={onTry}
              data-skill-try=""
              className="bg-action text-background hover:bg-action hover:text-background hover:opacity-90"
            >
              <HugeiconsIcon icon={BubbleChatIcon} strokeWidth={2} data-icon="inline-start" />
              {t("skills.tryNow")}
            </Button>
          ) : null}
        </div>
      ) : null}
    </>
  );
}

function readOnlyReason(skill: SkillRecord, t: ReturnType<typeof useT>): string {
  if (skill.linked) return t("skills.readOnlyLinked");
  return skill.source === "claude" ? t("skills.readOnlyClaude") : t("skills.readOnlyBundled");
}

const BROKEN_FORM = "skill-source-form";

function BrokenSkill({
  skill,
  disabled,
  onDirty,
  onSaved,
}: {
  skill: SkillRecord;
  disabled: boolean;
  onDirty: (dirty: boolean) => void;
  onSaved: (name: string) => void;
}): ReactElement {
  const t = useT();
  const [saved, setSaved] = useState<{ content: string; path: string } | null>(null);
  const [content, setContent] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(skill.error ?? t("skills.invalid"));
  useEffect(() => {
    let stopped = false;
    getSkillSource(skill.name).then(
      (source) => {
        if (stopped) return;
        setSaved(source);
        setContent(source.content);
      },
      (cause: unknown) => !stopped && setError(describe(cause) ?? t("skills.openError")),
    );
    return () => {
      stopped = true;
    };
  }, [skill.name, t]);
  return (
    <form
      id={BROKEN_FORM}
      className="flex flex-col gap-4 py-1"
      onSubmit={(event) => {
        event.preventDefault();
        if (saving || disabled || !saved) return;
        setSaving(true);
        saveSkillSource(skill.name, content)
          .then(
            (record) => {
              onSaved(record.name);
              if (!record.valid) setError(record.error ?? t("skills.invalid"));
            },
            (cause: unknown) => setError(describe(cause) ?? t("skills.saveError")),
          )
          .finally(() => setSaving(false));
      }}
    >
      <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/5 px-4 py-3 text-xs leading-relaxed text-destructive">
        {error}
      </p>
      {saved ? (
        <Field htmlFor="skill-source" label="SKILL.md" hint={saved.path}>
          <ScrollField htmlFor="skill-source">
            <Textarea
              id="skill-source"
              value={content}
              fieldSizing="fixed"
              disabled={saving || disabled}
              spellCheck={false}
              onChange={(event) => {
                setContent(event.target.value);
                onDirty(event.target.value !== saved.content);
              }}
              className={cn(SCROLL_FIELD_TEXTAREA, "h-[min(24rem,42dvh)] font-mono text-ui-12 leading-relaxed md:text-ui-12")}
            />
          </ScrollField>
        </Field>
      ) : null}
    </form>
  );
}

function detailsOf(
  skill: SkillRecord,
  t: ReturnType<typeof useT>,
): Array<[string, string]> {
  return [
    ...(skill.license ? [[t("skills.licenseLabel"), skill.license] as [string, string]] : []),
    ...(skill.compatibility
      ? [[t("skills.compatibilityLabel"), skill.compatibility] as [string, string]]
      : []),
    ...(skill.allowed_tools
      ? [[t("skills.allowedToolsLabel"), skill.allowed_tools] as [string, string]]
      : []),
    ...Object.entries(skill.metadata ?? {}).map(([key, value]) => [key, value] as [string, string]),
  ];
}

// Fill and padding live on the wrapper so the scrollbar clears the rounded corners.
function ScrollField({ htmlFor, children }: { htmlFor: string; children: ReactNode }): ReactElement {
  return (
    <label
      htmlFor={htmlFor}
      className="block cursor-text overflow-hidden rounded-xl border border-border bg-background py-3 pr-1.5 pl-3.5 transition-colors focus-within:border-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:focus-within:border-transparent dark:focus-within:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]"
    >
      {children}
    </label>
  );
}

const SCROLL_FIELD_TEXTAREA =
  "min-h-0 resize-none rounded-none border-0 bg-transparent p-0 pr-2 focus-visible:bg-transparent dark:bg-transparent dark:focus-visible:bg-transparent";

function Field({
  htmlFor,
  label,
  hint,
  trailing,
  invalid,
  className,
  children,
}: {
  htmlFor: string;
  label: string;
  hint?: string;
  trailing?: ReactNode;
  invalid?: boolean;
  className?: string;
  children: ReactNode;
}): ReactElement {
  return (
    <div className={cn("flex flex-col gap-1.5", className)}>
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={htmlFor} className="text-sm font-medium">
          {label}
        </label>
        {trailing}
      </div>
      {children}
      {hint ? (
        <p className={cn("text-xs", invalid ? "text-destructive" : "text-muted-foreground")}>
          {hint}
        </p>
      ) : null}
    </div>
  );
}

function Editor({
  formId,
  nameField,
  description,
  instructions,
  disabled,
  onDescription,
  onInstructions,
  onSubmit,
}: {
  formId: string;
  nameField?: ReactNode;
  description: string;
  instructions: string;
  disabled: boolean;
  onDescription: (value: string) => void;
  onInstructions: (value: string) => void;
  onSubmit: () => void;
}): ReactElement {
  const t = useT();
  return (
    <form
      id={formId}
      className="flex flex-col gap-4 py-1"
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit();
      }}
      onKeyDown={(event) => {
        if (isModEnter(event)) {
          event.preventDefault();
          onSubmit();
        }
      }}
    >
      {nameField}
      <Field
        htmlFor={`${formId}-description`}
        label={t("skills.descriptionLabel")}
        hint={t("skills.descriptionHint")}
        trailing={
          <span className="text-ui-11 tabular-nums text-muted-foreground/60">
            {description.length}/1024
          </span>
        }
      >
        <ScrollField htmlFor={`${formId}-description`}>
          <Textarea
            id={`${formId}-description`}
            value={description}
            rows={2}
            maxLength={1024}
            disabled={disabled}
            aria-label={t("skills.descriptionLabel")}
            placeholder={t("skills.descriptionPlaceholder")}
            onChange={(event) => onDescription(event.target.value)}
            className={cn(
              SCROLL_FIELD_TEXTAREA,
              "max-h-[min(12rem,30vh)] min-h-[calc(3rem*var(--ui-space-scale,1))] overflow-y-auto leading-relaxed",
            )}
          />
        </ScrollField>
      </Field>
      <Field
        htmlFor={`${formId}-instructions`}
        label={t("skills.instructionsLabel")}
        hint={t("skills.instructionsHint")}
        trailing={
          <span className="text-ui-11 tabular-nums text-muted-foreground/60">
            {t("skills.characters", { count: instructions.length.toLocaleString() })}
          </span>
        }
      >
        <ScrollField htmlFor={`${formId}-instructions`}>
          <Textarea
            id={`${formId}-instructions`}
            value={instructions}
            fieldSizing="fixed"
            disabled={disabled}
            spellCheck={false}
            aria-label={t("skills.instructionsLabel")}
            placeholder={t("skills.instructionsPlaceholder")}
            onChange={(event) => onInstructions(event.target.value)}
            className={cn(
              SCROLL_FIELD_TEXTAREA,
              "h-[min(13.5rem,29dvh)] min-h-22 font-mono text-ui-12 leading-relaxed md:text-ui-12",
            )}
          />
        </ScrollField>
      </Field>
    </form>
  );
}
