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
import { FlowActions, FlowContent, FlowHead, focusesFields } from "@/components/flow-dialog";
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
import { triggerShortcut } from "@/features/settings/hooks/use-shortcut";
import { isModEnter } from "@/features/settings/lib/keyboard-shortcuts";
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { skillMentionText } from "@/components/assistant-ui/skill-mention-token";
import { openAppsPage } from "@/features/connectors";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useT } from "@/i18n";
import { useRevealLabel } from "@/features/library/reveal";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { FolderOpenIcon } from "@/lib/folder-icons";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  ArrowUpRight01Icon,
  BubbleChatIcon,
  Copy01Icon,
  Download01Icon,
  Edit03Icon,
  GithubIcon,
  MagicWand01Icon,
  MoreHorizontalIcon,
  Scroll01Icon,
  Upload01Icon,
  ViewIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import {
  type ReactElement,
  type ReactNode,
  useEffect,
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
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { useSkillsSwitchStore } from "../stores/skills-switch-store";
import {
  DRAFT_SYSTEM, type DraftedSkill, draftPrompt, freeSkillName, nameAsTyped, parseSkillDraft, revisePrompt,
} from "../utils/skill-draft";
import type { SkillTemplate, TemplateAsk } from "../skill-templates";
import { ReadyPanel } from "./ready-panel";
import { SkillPreview } from "./skill-preview";
import { SkillStart } from "./skill-start";

const DRAFT_LENGTH = 4000;

type EditDraft = { description: string; instructions: string };
export type SkillsDialogView =
  | { kind: "new"; template?: SkillTemplate }
  | { kind: "skill"; key: string }
  | { kind: "ready"; key: string; example?: string };

// Kept while someone leaves to choose a model.
let unsent: { request: string; mine: DraftedSkill } | null = null;
const REMINDER_MS = 15 * 60_000;

const EMPTY_DRAFT: DraftedSkill = { name: "", description: "", instructions: "", example: "" };

export function SkillIcon({ className, large }: { className?: string; large?: boolean }): ReactElement {
  return (
    <span
      className={cn(
        "flex shrink-0 items-center justify-center border border-border/70 bg-background text-muted-foreground dark:border-white/10 dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]",
        large ? "size-16 rounded-2xl" : "size-10 rounded-[10px]",
        className,
      )}
    >
      <HugeiconsIcon icon={Scroll01Icon} strokeWidth={1.75} className={large ? "size-8" : "size-5"} />
    </span>
  );
}

// Shadowed rows share a name, so skills are keyed by source too.
export const skillKey = (skill: SkillRecord) => `${skill.source}:${skill.name}`;

const hasText = ({ name, description, instructions }: DraftedSkill) => `${name}${description}${instructions}`.trim() !== "";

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
  const canRewrite = useChatRuntimeStore((state) => Boolean(state.params.checkpoint));
  const { skills } = useSkillsCatalog();
  const [view, setView] = useState<SkillsDialogView>(target ?? { kind: "new" });
  const [newDraft, setNewDraft] = useState<DraftedSkill>(EMPTY_DRAFT);
  const [starting, setStarting] = useState(false);
  // What was typed on the blank form, kept while a draft is on screen.
  const [mine, setMine] = useState<DraftedSkill | null>(null);
  const drafting = useRef<AbortController | null>(null);
  const [writing, setWriting] = useState(false);
  const [writeError, setWriteError] = useState<string | null>(null);
  const [unchanged, setUnchanged] = useState(false);
  const [change, setChange] = useState("");
  const [request, setRequest] = useState("");
  const [template, setTemplate] = useState<DraftedSkill | null>(null);
  const [ask, setAsk] = useState<TemplateAsk | null>(null);
  const [answer, setAnswer] = useState("");
  const [byHand, setByHand] = useState(true);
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
      setWriteError(null);
      setChange("");
      setRequest(unsent?.request ?? "");
      resetNew();
      if (target.kind === "new" && target.template) startFrom(target.template);
      else if (target.kind === "new" && unsent) askForHelp(unsent.mine);
      setDraft(null);
      setEditing(false);
      setSourceDirty(false);
      setManifests(new Map());
      setConfirmingDelete(null);
      setConfirmingDiscard(null);
    }
  }
  function resetNew() {
    setNewDraft(EMPTY_DRAFT);
    setTemplate(null);
    setAsk(null);
    setAnswer("");
    setMine(null);
    setByHand(true);
    setStarting(false);
  }
  function askForHelp(typed: DraftedSkill) {
    setMine(typed);
    setNewDraft(EMPTY_DRAFT);
    setTemplate(null);
    setAsk(null);
    setAnswer("");
    setWriteError(null);
    setStarting(true);
  }
  function backToMine() {
    setNewDraft(mine ?? EMPTY_DRAFT);
    setMine(null);
    setWriteError(null);
    setByHand(true);
    setStarting(false);
  }
  function startFrom({ name, description, instructions, example, ask: asks }: SkillTemplate) {
    const drafted = { name: freeSkillName(name, new Set(skills.map((skill) => skill.name))), description, instructions, example };
    setNewDraft(drafted);
    setTemplate(drafted);
    setMine((typed) => typed ?? EMPTY_DRAFT);
    setAsk(asks ?? null);
    setAnswer("");
    setByHand(false);
    setWriteError(null);
    setStarting(false);
  }
  useEffect(() => {
    if (!open) {
      drafting.current?.abort();
      return;
    }
    unsent = null;
    void listSkills(true).catch(() => undefined);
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
  const isDraft = mine !== null;
  const newStarted = answer.trim() !== "" || newDraft !== template && hasText(newDraft);
  const dirty = view.kind === "new" ? newStarted || isDraft && hasText(mine) : draft !== null || sourceDirty;
  const busy = pending !== null || creating || exporting;

  async function write(prompt: string, about: string, before: DraftedSkill | null) {
    const controller = new AbortController();
    drafting.current?.abort();
    drafting.current = controller;
    const taken = new Set(skills.map((skill) => skill.name));
    const renames = /\b(re)?name|\bcall it\b/i.test(change);
    let hasSteps = false;
    const show = (text: string) => {
      if (drafting.current !== controller) return;
      const drafted = parseSkillDraft(text, about);
      // Small models rename a skill while changing it.
      const shown = { ...drafted, name: before && !renames ? before.name : freeSkillName(drafted.name, taken) };
      hasSteps = shown.instructions !== "";
      setNewDraft(shown);
      return shown;
    };
    setStarting(false);
    setWriting(true);
    setWriteError(null);
    setUnchanged(false);
    try {
      const answer = await askChatModel(DRAFT_SYSTEM, prompt, DRAFT_LENGTH, controller.signal, show);
      controller.signal.throwIfAborted();
      const after = show(answer);
      const same = before && after && after.instructions === before.instructions && after.description === before.description;
      if (same) setUnchanged(true);
      else setChange("");
    } catch (cause) {
      if (drafting.current === controller && !controller.signal.aborted) {
        setWriteError(describe(cause) ?? t("desktopStartup.somethingWrong"));
      }
      if (before) setNewDraft(before);
      // Null after Stop: with no steps yet there is no draft to stay on.
      else if ((drafting.current === controller || drafting.current === null) && !hasSteps) setStarting(true);
    } finally {
      if (drafting.current === controller) {
        drafting.current = null;
        setWriting(false);
      }
    }
  }

  function describeSkill() {
    setNewDraft(EMPTY_DRAFT);
    setByHand(false);
    void write(draftPrompt(request), request, null);
  }

  function leaveFor(from: "github" | "file") {
    if (newStarted) setConfirmingDiscard(() => () => onImport(from));
    else onImport(from);
  }

  function backToStart() {
    stopWriting();
    askForHelp(mine ?? EMPTY_DRAFT);
  }

  function pickModel() {
    unsent = { request, mine: mine ?? EMPTY_DRAFT };
    onClose();
    useSettingsDialogStore.getState().closeDialog();
    void navigate({ to: "/chat" });
    // The chat takes a moment to be the top layer again.
    let tries = 20;
    const openPicker = () => {
      if (!triggerShortcut("openModelPicker") && (tries -= 1) > 0) window.setTimeout(openPicker, 120);
    };
    window.setTimeout(openPicker, 200);
    if (!request.trim()) return;
    const before = useChatRuntimeStore.getState().params.checkpoint;
    const until = Date.now() + REMINDER_MS;
    const stop = useChatRuntimeStore.subscribe(({ params, modelLoading }) => {
      if (Date.now() > until) return stop();
      if (modelLoading || !params.checkpoint || params.checkpoint === before) return;
      stop();
      toast.success(t("skills.waiting"), {
        action: { label: t("settings.connectors.next"), onClick: () => openAppsPage({ tab: "skills", add: true }) },
      });
    });
  }

  const asksStill = ask !== null && newDraft.instructions.includes(ask.replaces) ? ask : null;
  const answered = (instructions: string) =>
    asksStill && answer.trim() ? instructions.replace(asksStill.replaces, () => answer.trim()) : instructions;

  function revise() {
    if (!change.trim() || writing) return;
    // The model has to see what was typed, not the line it stands in for.
    const current = { ...newDraft, instructions: answered(newDraft.instructions) };
    void write(revisePrompt(current, change), current.description, current);
  }

  function stopWriting() {
    drafting.current?.abort();
    drafting.current = null;
    setWriting(false);
  }

  const trimmedName = newDraft.name.trim();
  const nameTaken = skills.some((skill) => skill.source === "agents" && skill.name === trimmedName);
  const nameInvalid = nameTaken || (trimmedName.length > 0 && !isValidSkillName(trimmedName));
  const canCreate =
    trimmedName.length > 0 &&
    !nameInvalid &&
    newDraft.description.trim().length > 0 &&
    newDraft.instructions.trim().length > 0 &&
    (asksStill === null || answer.trim().length > 0);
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
        instructions: answered(newDraft.instructions).trim(),
      });
      setView({ kind: "ready", key: skillKey(created), example: newDraft.example });
      resetNew();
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
      {view.kind !== "skill" ? (
        <FlowContent data-skill-flow={view.kind}>
          {view.kind === "ready" ? selected && (
            <ReadyPanel
              icon={<SkillIcon large={true} />}
              name={selected.name}
              detail={t("skills.readyHint", { name: selected.name })}
              prompts={[view.example?.trim() || t("settings.connectors.whatCan", { name: selected.name })]}
              onTry={(prompt) => void tryNow(selected, view.example?.trim() ? view.example : prompt)}
              onDone={onClose}
              secondary={{ label: t("skills.openSkill"), run: () => setView({ kind: "skill", key: view.key }) }}
            />
          ) : starting ? (
            <SkillStart
              request={request}
              error={writeError}
              onRequest={setRequest}
              onDescribe={describeSkill}
              onPickModel={pickModel}
              onTemplate={startFrom}
              onBack={backToMine}
            />
          ) : (
            <>
              <FlowHead
                title={t("skills.newSkill")}
                description={t(writing ? "skills.writing" : isDraft ? "skills.checkDraft" : "settings.connectors.aboutSkills")}
                onBack={creating || !isDraft ? undefined : () => {
                  if (newStarted) setConfirmingDiscard(() => backToStart);
                  else backToStart();
                }}
              />
              {isDraft && (newDraft.instructions.trim() || writing) ? (
                <div className="flex min-w-0 items-center gap-3.5 pt-1 pb-5">
                  <SkillIcon />
                  <span className="min-w-0 flex-1 truncate font-heading text-lg font-medium" data-skill-name="">{trimmedName || t("skills.newSkill")}</span>
                  {writing ? <Spinner className="size-4 text-muted-foreground" /> : (
                    <Button type="button" size="sm" variant="ghost" disabled={creating} onClick={() => setByHand(!byHand)} data-skill-edit="">
                      <HugeiconsIcon icon={byHand ? ViewIcon : Edit03Icon} strokeWidth={1.75} data-icon="inline-start" />
                      {t(byHand ? "library.preview.preview" : "settings.apiKeys.audioApi.edit")}
                    </Button>
                  )}
                </div>
              ) : null}
              {byHand ? (
                <Editor
                  fill={true}
                  formId="skill-new-form"
                  nameField={
                    <Field
                      htmlFor="skill-name"
                      label={t("skills.nameLabel")}
                      hint={t(nameTaken ? "skills.nameTaken" : nameInvalid ? "skills.nameInvalid" : "skills.nameHint")}
                      invalid={nameInvalid}
                    >
                      <Input
                        id="skill-name"
                        value={newDraft.name}
                        autoFocus={focusesFields()}
                        autoComplete="off"
                        spellCheck={false}
                        maxLength={64}
                        disabled={creating || writing}
                        aria-label={t("skills.nameLabel")}
                        aria-invalid={nameInvalid || undefined}
                        placeholder={t("skills.namePlaceholder")}
                        onChange={(event) =>
                          setNewDraft((prev) => ({ ...prev, name: nameAsTyped(event.target.value) }))
                        }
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
              ) : (
                <SkillPreview draft={newDraft} writing={writing} ask={asksStill} answer={answer} onAnswer={setAnswer} />
              )}
              {writeError ? <p role="alert" className="pt-4 text-sm text-destructive">{writeError}</p> : null}
              {unchanged ? <p role="status" className="pt-4 text-sm text-muted-foreground" data-skill-unchanged="">{t("skills.noChange")}</p> : null}
              <FlowActions
                start={isDraft ? null : (
                  <div className="-ms-2 flex flex-wrap items-center gap-1">
                    {([
                      [MagicWand01Icon, "skills.helpMe", () => askForHelp(newDraft)],
                      [GithubIcon, "skills.fromGithub", () => leaveFor("github")],
                      [Upload01Icon, "skills.fromFile", () => leaveFor("file")],
                    ] as const).map(([icon, label, run]) => (
                      <Button key={label} type="button" variant="ghost" size="sm" disabled={creating} className="text-muted-foreground max-sm:px-2 max-sm:[&_svg]:hidden" onClick={run} data-skill-from={label}>
                        <HugeiconsIcon icon={icon} data-icon="inline-start" />
                        {t(label)}
                      </Button>
                    ))}
                  </div>
                )}
              >
                {isDraft && canRewrite && (newDraft.instructions.trim() || writing) ? (
                  <Input
                    value={change}
                    disabled={creating || writing}
                    aria-label={t("skills.askChange")}
                    placeholder={t("skills.askChange")}
                    onChange={(event) => {
                      setChange(event.target.value);
                      setUnchanged(false);
                    }}
                    onKeyDown={(event) => {
                      if (event.key !== "Enter" || event.nativeEvent.isComposing) return;
                      event.preventDefault();
                      revise();
                    }}
                    className="me-auto min-w-48 flex-1 rounded-full max-sm:basis-full"
                    data-skill-change=""
                  />
                ) : null}
                {writing ? (
                  <Button type="button" variant="outline" onClick={stopWriting}>{t("characters.voice.stop")}</Button>
                ) : change.trim() ? (
                  <Button type="button" variant="outline" disabled={creating} onClick={revise}>{t("skills.change")}</Button>
                ) : null}
                <Button type="button" variant="primary" disabled={creating || writing || !canCreate} onClick={() => void create()} data-skill-create="">
                  {creating ? <Spinner /> : null}
                  {t("skills.create")}
                </Button>
              </FlowActions>
            </>
          )}
        </FlowContent>
      ) : (
      <DialogContent className="rounded-3xl shadow-border ring-0 max-sm:flex max-sm:flex-col max-sm:overflow-hidden sm:max-w-2xl">
        {reading ? (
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
                  {selected?.name ?? ""}
                </DialogTitle>
                {selected ? sourceBadge(selected.source) : null}
                {selected?.user_invocable === false ? (
                  <Badge variant="outline" title={t("skills.agentOnlyHint")}>
                    {t("skills.agentOnly")}
                  </Badge>
                ) : null}
                {dirty ? (
                  <span className="shrink-0 text-xs text-muted-foreground">{t("skills.unsaved")}</span>
                ) : null}
              </div>
              <DialogDescription className="truncate">
                {manifest?.path ?? selected?.path ?? sourceLabel(selected?.source ?? "agents")}
              </DialogDescription>
            </DialogHeader>

            <div className="hover-scrollbar min-h-0 min-w-0 max-h-[min(62dvh,640px)] -mr-7 overflow-y-auto pr-7 max-sm:flex-1 max-sm:max-h-none">
              {selected && broken ? (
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

            <div className="flex flex-wrap items-center justify-end gap-2">
                {broken ? (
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
      )}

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
            <AlertDialogTitle>{t(view.kind === "skill" ? "skills.discardTitle" : "skills.discardDraft")}</AlertDialogTitle>
            <AlertDialogDescription>
              {view.kind === "skill" ? t("skills.discardDescription", { name: selected?.name ?? "" }) : t("skills.discardDraftHint")}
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
function ScrollField({ htmlFor, fill, children }: { htmlFor: string; fill?: boolean; children: ReactNode }): ReactElement {
  return (
    <label
      htmlFor={htmlFor}
      className={cn(
        "cursor-text overflow-hidden rounded-xl border border-border bg-background py-3 pr-1.5 pl-3.5 transition-colors focus-within:border-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:focus-within:border-transparent dark:focus-within:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]",
        fill ? "flex flex-1 flex-col" : "block",
      )}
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
  fill,
  formId,
  nameField,
  description,
  instructions,
  disabled,
  onDescription,
  onInstructions,
  onSubmit,
}: {
  fill?: boolean;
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
      className={cn("flex flex-col gap-4 py-1", fill && "flex-1")}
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
        className={fill ? "flex-1" : undefined}
        htmlFor={`${formId}-instructions`}
        label={t("skills.instructionsLabel")}
        hint={t("skills.instructionsHint")}
        trailing={
          <span className="text-ui-11 tabular-nums text-muted-foreground/60">
            {t("skills.characters", { count: instructions.length.toLocaleString() })}
          </span>
        }
      >
        <ScrollField htmlFor={`${formId}-instructions`} fill={fill}>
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
              fill ? "min-h-32 flex-1" : "h-[min(13.5rem,29dvh)] min-h-22",
              "font-mono text-ui-12 leading-relaxed md:text-ui-12",
            )}
          />
        </ScrollField>
      </Field>
    </form>
  );
}
