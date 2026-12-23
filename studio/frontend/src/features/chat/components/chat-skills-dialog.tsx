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
import { useT } from "@/i18n";
import {
  ChevronLeftStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { matchesSearch, searchTerms } from "@/lib/search-match";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  Cancel01Icon,
  Download01Icon,
  MoreHorizontalIcon,
  PlusSignIcon,
  Refresh01Icon,
  Scroll01Icon,
  Search01Icon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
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
  type SkillDraft,
  type SkillManifest,
  type SkillRecord,
  updateSkill,
  useSkillsCatalog,
} from "../api/skills-api";

type EditDraft = { description: string; instructions: string };
export type SkillsDialogView = { kind: "new" } | { kind: "skill"; key: string };

const EMPTY_DRAFT: SkillDraft = { name: "", description: "", instructions: "" };

// Shadowed rows share a name, so skills are keyed by source too.
export const skillKey = (skill: SkillRecord) => `${skill.source}:${skill.name}`;

function describe(cause: unknown): string | undefined {
  return cause instanceof Error ? cause.message : undefined;
}

function isEditable(skill: SkillRecord): boolean {
  return skill.valid && skill.source === "agents" && !skill.linked;
}

/** One skill, or the New skill form. The list is on the Apps & skills page. */
export function ChatSkillsDialog({
  target,
  onClose,
}: {
  target: SkillsDialogView | null;
  onClose: () => void;
}): ReactElement {
  const t = useT();
  const open = target !== null;
  const { skills, loading } = useSkillsCatalog();
  const [view, setView] = useState<SkillsDialogView>(target ?? { kind: "new" });
  const [newDraft, setNewDraft] = useState<SkillDraft>(EMPTY_DRAFT);
  const [draft, setDraft] = useState<EditDraft | null>(null);
  const [manifests, setManifests] = useState<ReadonlyMap<string, SkillManifest>>(
    () => new Map(),
  );
  const inflight = useRef(new Set<string>());
  // Bumped on catalog change so a stale read cannot land after it.
  const manifestGeneration = useRef(0);
  const [pending, setPending] = useState<string | null>(null);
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
      setDraft(null);
      setSourceDirty(false);
      setManifests(new Map());
      setConfirmingDelete(null);
      setConfirmingDiscard(null);
    }
  }
  useEffect(() => {
    if (open) void listSkills(true).catch(() => undefined);
  }, [open]);
  const sourceLabel = (source: SkillRecord["source"]) =>
    source === "agents"
      ? t("skills.sourceAgents")
      : source === "claude"
        ? t("skills.sourceClaude")
        : t("skills.sourceBundled");

  const selected =
    view.kind === "skill" ? (skills.find((skill) => skillKey(skill) === view.key) ?? null) : null;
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
  const newStarted =
    newDraft.name !== "" || newDraft.description !== "" || newDraft.instructions !== "";
  const dirty = view.kind === "new" ? newStarted : draft !== null || sourceDirty;
  const busy = pending !== null || creating || exporting;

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
    } catch (cause) {
      toast.error(t("skills.updateError"), { description: describe(cause) });
    } finally {
      setChanging(null);
    }
  };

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
      toast.success(t("skills.saved", { name }));
    } catch (cause) {
      toast.error(t("skills.saveError"), { description: describe(cause) });
    } finally {
      setPending(null);
    }
  }

  async function create() {
    if (creating || !canCreate) return;
    setCreating(true);
    try {
      const created = await createSkill({
        name: trimmedName,
        description: newDraft.description.trim(),
        instructions: newDraft.instructions.trim(),
      });
      toast.success(t("skills.created", { name: created.name }), {
        description: created.path ?? undefined,
      });
      setNewDraft(EMPTY_DRAFT);
      setView({ kind: "skill", key: skillKey(created) });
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
            <DialogHeader className="min-w-0 pr-8">
              <div className="flex min-w-0 items-center gap-2">
                <DialogTitle className="truncate">
                  {view.kind === "new" ? t("skills.newSkill") : (selected?.name ?? "")}
                </DialogTitle>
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
              <DialogDescription className="truncate">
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
                        disabled={creating}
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
                  readOnly={false}
                  disabled={creating}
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
                readable && !manifest ? (
                  <div className="flex justify-center p-10">
                    <Spinner />
                  </div>
                ) : (
                  <Editor
                    formId="skill-edit-form"
                    description={draft?.description ?? manifest?.description ?? selected.description}
                    instructions={draft?.instructions ?? manifest?.instructions ?? ""}
                    readOnly={!editable}
                    disabled={pending === selected.name}
                    notice={
                      !selected.valid
                        ? { tone: "error", text: selected.error ?? t("skills.invalid") }
                        : selected.shadowed
                          ? {
                              tone: "muted",
                              text: t("skills.shadowedBy", {
                                source: selected.shadowed_by
                                  ? sourceLabel(selected.shadowed_by)
                                  : "",
                              }),
                            }
                          : editable
                            ? null
                            : {
                                tone: "muted",
                                text: selected.linked
                                  ? t("skills.readOnlyLinked")
                                  : selected.source === "claude"
                                    ? t("skills.readOnlyClaude")
                                    : t("skills.readOnlyBundled"),
                              }
                    }
                    onDescription={(value) => editDraft({ description: value })}
                    onInstructions={(value) => editDraft({ instructions: value })}
                    details={detailsOf(selected, t)}
                    onSubmit={() => void save()}
                  />
                )
              ) : null}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {selected ? (
                <label className="flex items-center gap-2 text-sm text-muted-foreground">
                  <Switch
                    checked={selected.valid && !selected.shadowed && selected.enabled}
                    disabled={
                      !selected.valid ||
                      selected.shadowed ||
                      changing !== null
                    }
                    aria-label={t(selected.enabled ? "skills.disable" : "skills.enable", {
                      name: selected.name,
                    })}
                    onCheckedChange={(checked) => void toggle(selected.name, checked)}
                  />
                  {t("skills.enabledLabel")}
                </label>
              ) : null}
              <div className="ml-auto flex items-center gap-2">
                {readable ? (
                  <Button
                    type="button"
                    variant="outline"
                    disabled={busy}
                    onClick={() => void exportSelected()}
                  >
                    {exporting ? <Spinner /> : <HugeiconsIcon icon={Download01Icon} strokeWidth={2} />}
                    {t("common.export")}
                  </Button>
                ) : null}
                {view.kind === "new" ? (
                  <>
                    <Button type="button" variant="ghost" disabled={creating} onClick={() => handleOpenChange(false)}>
                      {t("common.cancel")}
                    </Button>
                    <Button variant="secondary" type="submit" form="skill-new-form" disabled={creating || !canCreate}>
                      <HugeiconsIcon icon={PlusSignIcon} data-icon="inline-start" />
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
                ) : editable && selected ? (
                  <>
                    <Button
                      type="button"
                      variant="destructive"
                      disabled={pending !== null}
                      onClick={() => setConfirmingDelete(selected)}
                      aria-label={t("skills.delete", { name: selected.name })}
                      className="text-destructive hover:text-destructive"
                    >
                      {t("common.delete")}
                    </Button>
                    <Button
                      type="button"
                      variant="outline"
                      disabled={!dirty || pending !== null}
                      onClick={() => setDraft(null)}
                    >
                      {t("skills.revert")}
                    </Button>
                    <Button type="submit" form="skill-edit-form" disabled={pending !== null || !canSave}>
                      {pending !== null ? <Spinner /> : null}
                      {t("skills.save")}
                    </Button>
                  </>
                ) : null}
              </div>
            </div>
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

const BROKEN_FORM = "skill-source-form";

/** The file itself, since a skill that does not load has no fields to fill in. */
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
  readOnly,
  disabled,
  notice,
  details,
  onDescription,
  onInstructions,
  onSubmit,
}: {
  formId: string;
  nameField?: ReactNode;
  description: string;
  instructions: string;
  readOnly: boolean;
  disabled: boolean;
  notice?: { tone: "muted" | "error"; text: string } | null;
  details?: Array<[string, string]>;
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
        if (!readOnly) onSubmit();
      }}
      onKeyDown={(event) => {
        if (isModEnter(event) && !readOnly) {
          event.preventDefault();
          onSubmit();
        }
      }}
    >
      {notice ? (
        <p
          className={cn(
            "rounded-lg px-4 py-3 text-xs leading-relaxed",
            notice.tone === "error"
              ? "border border-destructive/30 bg-destructive/5 text-destructive"
              : "bg-muted/50 text-muted-foreground",
          )}
        >
          {notice.text}
        </p>
      ) : null}
      {details && details.length > 0 ? (
        <dl className="flex flex-wrap gap-x-6 gap-y-1 text-xs">
          {details.map(([label, value]) => (
            <div key={label} className="flex min-w-0 gap-2">
              <dt className="shrink-0 text-muted-foreground">{label}</dt>
              <dd className="truncate">{value}</dd>
            </div>
          ))}
        </dl>
      ) : null}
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
            readOnly={readOnly}
            disabled={disabled}
            aria-label={t("skills.descriptionLabel")}
            placeholder={t("skills.descriptionPlaceholder")}
            onChange={(event) => onDescription(event.target.value)}
            className={cn(
              SCROLL_FIELD_TEXTAREA,
              "max-h-[min(12rem,30vh)] min-h-[calc(3rem*var(--ui-space-scale,1))] overflow-y-auto leading-relaxed",
              readOnly && "text-muted-foreground",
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
            readOnly={readOnly}
            disabled={disabled}
            spellCheck={false}
            aria-label={t("skills.instructionsLabel")}
            placeholder={t("skills.instructionsPlaceholder")}
            onChange={(event) => onInstructions(event.target.value)}
            className={cn(
              SCROLL_FIELD_TEXTAREA,
              "h-[min(13.5rem,29dvh)] min-h-22 font-mono text-ui-12 leading-relaxed md:text-ui-12",
              readOnly && "text-muted-foreground",
            )}
          />
        </ScrollField>
      </Field>
    </form>
  );
}
