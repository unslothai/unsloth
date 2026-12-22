// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useTimeFormat } from "@/lib/time-format";
import { Cancel01Icon, } from "@hugeicons/core-free-icons";
import { Folder01Icon } from "@/lib/folder-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useId, useMemo, useRef, useState } from "react";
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
import { useScrollFades } from "@/hooks/use-scroll-fades";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  buildExternalModelId,
  type ExternalProviderConfig,
  externalReasoningTakesEffort,
  getExternalReasoningCapabilities,
  listMcpServers,
  listSkills,
  type McpServerConfig,
  useChatProjects,
  useModelDisplayNamesVersion,
  useExternalProvidersStore,
  useSkillsCatalog,
} from "@/features/chat";
import { ThinkingNote } from "@/features/chat/components/thinking-note";
import { useLoadedThinking } from "@/features/chat/hooks/use-loaded-thinking";
import {
  closestThinkingLevel,
  isThinkingLevel,
  type ModelThinking,
  THINKING_LEVELS,
  type ThinkingLevel,
  thinkingLevelLabel,
  thinkingLevelsOf,
} from "@/features/chat/thinking-levels";
import { useTextareaSkillMentions } from "@/components/assistant-ui/skill-mentions";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { primeNativeNotificationPermission } from "@/lib/native-notifications";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import type { ScheduledTask, ScheduledTaskPatch, TaskNotify, TaskReasoningEffort } from "./api";
import {
  type ScheduleForm,
  type TaskToolForm,
  browserTimeZone,
  defaultScheduleForm,
  defaultTaskToolForm,
  formFromSchedule,
  formUsesZone,
  rezoneForm,
  sameSchedule,
  scheduleFormComplete,
  scheduleFromForm,
  taskToolFormFromTask,
  taskToolPatch,
  titleFromPrompt,
} from "./schedule";
import { useScheduledTasksStore } from "./store";
import { taskModelSelection } from "./task-model-pick";
import { TaskModelPicker, useTaskModelMissing } from "./task-model-picker";
import { BARE_SELECT, CARD, PeriodRows, LONG_LIST, Row, ScheduleFields } from "./schedule-fields";
import { ZonePicker } from "./zone-picker";

const NOTIFY_LABELS: Record<TaskNotify, TranslationKey> = {
  all: "scheduledTasks.form.notifyAll",
  failures: "scheduledTasks.form.notifyFailures",
  none: "scheduledTasks.form.notifyNone",
};
const NOTIFY_CHOICES: readonly TaskNotify[] = ["all", "failures", "none"];
function scrollBehavior(): ScrollBehavior {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
}

/** Ask for notification permission from the save click: browsers prompt only during a user gesture. */
function askToNotify(): void {
  if (isTauri) {
    void primeNativeNotificationPermission();
    return;
  }
  if ("Notification" in window && Notification.permission === "default") {
    void Notification.requestPermission().catch(() => undefined);
  }
}

// The shared destructive red is under 4.5:1 on the card at this size.
const ERROR_TEXT = "text-[#c23b30] dark:text-[#f28b84]";

const SKILL_FILTER_FROM = 10;

const NUMBER_FIELD = "w-15 pl-3 pr-7 text-center text-ui-15 tabular-nums shadow-none dark:[color-scheme:dark]";
const NO_PROJECT = "__none__";
const DEFAULT_EFFORT = "__default__";
// Saved by tasks made before named levels; still shown and run for them.
const RELATIVE_LABELS: Partial<Record<TaskReasoningEffort, TranslationKey>> = {
  lowest: "scheduledTasks.form.reasoningLowest",
  highest: "scheduledTasks.form.reasoningHighest",
};

/** A connection's level as the Chat composer names it (formatReasoningEffortLabel). */
function levelLabel(level: TaskReasoningEffort, modelId: string | undefined): string {
  if (level === "max") return "Max";
  if (level === "xhigh") {
    const normalized = modelId?.trim().toLowerCase() ?? "";
    return normalized.startsWith("claude-opus-4-6") || normalized.startsWith("claude-sonnet-4-6")
      ? "Max"
      : "Extra High";
  }
  return level.charAt(0).toUpperCase() + level.slice(1);
}

type ConnectionChoice = { id: string; modelId: string; provider: ExternalProviderConfig };

function useTaskConnection(model: string | null): ConnectionChoice | undefined {
  const providers = useExternalProvidersStore((state) => state.providers);
  const connectionsEnabled = useExternalProvidersStore((state) => state.connectionsEnabled);
  return useMemo(() => {
    if (model === null || !connectionsEnabled) return undefined;
    for (const provider of providers) {
      for (const modelId of provider.models) {
        const id = buildExternalModelId(provider.id, modelId);
        if (id === model) return { id, modelId, provider };
      }
    }
    return undefined;
  }, [model, providers, connectionsEnabled]);
}

type EffortMenu = {
  thinking: ModelThinking | null;
  levels: readonly ThinkingLevel[];
  model: string;
  connection: boolean;
};

function effortMenu(
  connection: ConnectionChoice | undefined,
  loaded: (ModelThinking & { model: string }) | null,
): EffortMenu | null {
  if (!connection) {
    const levels = loaded?.thinks && loaded.levels.length > 0 ? loaded.levels : THINKING_LEVELS;
    return { thinking: loaded, levels, model: loaded?.model ?? "", connection: false };
  }
  const { provider, modelId } = connection;
  const caps = getExternalReasoningCapabilities(provider.providerType, modelId, {
    isReasoningProvider: provider.isReasoningModel === true,
    baseUrl: provider.baseUrl ?? null,
    apiType: provider.apiType,
    reasoningConfig: provider.reasoningConfig,
  });
  if (!externalReasoningTakesEffort(caps)) return null;
  const levels = thinkingLevelsOf(caps.reasoningEffortLevels as readonly string[]);
  return {
    thinking: { thinks: true, canTurnOff: caps.supportsReasoningOff, levels },
    levels,
    model: modelId,
    connection: true,
  };
}

export function TaskDialog({
  task,
  initialProjectId = null,
  chat = null,
  onClose,
  onDelete,
}: {
  task: ScheduledTask | null;
  initialProjectId?: string | null;
  chat?: { id: string; title: string } | null;
  onClose: () => void;
  onDelete?: (task: ScheduledTask) => void;
}) {
  // Re-render when a listing learns model names.
  useModelDisplayNamesVersion();
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const ids = useId();
  const promptRef = useRef<HTMLTextAreaElement>(null);
  const create = useScheduledTasksStore((state) => state.create);
  const update = useScheduledTasksStore((state) => state.update);
  const [now] = useState(() => new Date());
  // A task named after its instructions edits with an empty name, so the name keeps following them.
  const [title, setTitle] = useState(task?.named ? task.title : "");
  const [prompt, setPrompt] = useState(task?.prompt ?? "");
  const [form, setForm] = useState<ScheduleForm>(() =>
    task ? formFromSchedule(task.schedule, now, task.timezone) : defaultScheduleForm(now, browserTimeZone()),
  );
  const [notify, setNotify] = useState<TaskNotify>(task?.notify ?? "all");
  const [model, setModel] = useState<string | null>(task?.model ?? null);
  const [allowLoad, setAllowLoad] = useState(task?.allowModelLoad ?? false);
  const [archiveSuccessful, setArchiveSuccessful] = useState(task?.archiveSuccessful ?? false);
  const newChatPerRun = task ? !task.threadId : !chat;
  const [tools, setTools] = useState<TaskToolForm>(() =>
    task ? taskToolFormFromTask(task) : defaultTaskToolForm(),
  );
  const patchTools = (patch: Partial<TaskToolForm>) => setTools((current) => ({ ...current, ...patch }));
  // Undefined until the list loads: the switch stays usable and the server decides.
  const computerUnavailable = useScheduledTasksStore((state) => state.computerUseUnavailable) ?? null;
  const computerUnavailableCode = useScheduledTasksStore((state) => state.computerUseUnavailableCode);
  const computerUnavailableText =
    computerUnavailable === null
      ? undefined
      : computerUnavailableCode === "off"
        ? t("scheduledTasks.form.computerUseOff")
        : computerUnavailableCode === "no_idle_time"
          ? t("scheduledTasks.form.computerUseNoIdleTime")
          : `${t("scheduledTasks.form.computerUseUnavailableHere")} ${computerUnavailable}`;
  const accessBeforeComputer = useRef<TaskToolForm["access"] | null>(null);
  const chosenBeforeAll = useRef<string[]>([]);
  const refreshTasks = useScheduledTasksStore((state) => state.refresh);
  useEffect(() => {
    void refreshTasks();
  }, [refreshTasks]);
  const { skills: skillCatalog, initialized: skillsListed, error: skillsError } = useSkillsCatalog();
  const chosenSkills = tools.skills === "*" ? [] : tools.skills;
  const [skillFilter, setSkillFilter] = useState("");
  const skillOptions = skillCatalog
    .filter((skill) => skill.valid && skill.enabled && !skill.shadowed)
    .map((skill) => ({ name: skill.name, label: skill.name }));
  const skillCatalogKnown = skillsListed && !skillsError;
  for (const name of chosenSkills) {
    if (!skillOptions.some((skill) => skill.name === name)) {
      skillOptions.push({ name, label: skillCatalogKnown ? t("scheduledTasks.form.skillUnavailable", { name }) : name });
    }
  }
  const filterWord = skillFilter.trim().toLocaleLowerCase();
  const shownSkillOptions = filterWord
    ? skillOptions.filter((skill) => chosenSkills.includes(skill.name) || skill.label.toLocaleLowerCase().includes(filterWord))
    : skillOptions;
  function toggleSkill(name: string, checked: boolean): void {
    setTools((current) => {
      const saved = current.skills === "*" ? [] : current.skills;
      return { ...current, skills: checked ? [...saved, name] : saved.filter((entry) => entry !== name) };
    });
  }
  const runsCode = tools.code || tools.computer;
  const composingRef = useRef(false);
  const mentions = useTextareaSkillMentions({
    text: prompt,
    setText: setPrompt,
    inputRef: promptRef,
    composingRef,
    enabled: tools.skillsOn,
    only: tools.skills === "*" ? null : tools.skills,
    placement: "below",
  });
  const mentionsSkills = /(^|\s)@[a-z0-9]/.test(prompt);
  const [mcpServerIds, setMcpServerIds] = useState(task?.mcpServerIds ?? []);
  const [mcpServers, setMcpServers] = useState<McpServerConfig[] | "error" | null>(null);
  // A task may use a custom server switched off in chat; a managed integration needs its consent on.
  const mcpUsable = (server: McpServerConfig) => server.is_enabled || !server.builtin_id;
  const mcpOptions = Array.isArray(mcpServers)
    ? mcpServers
      .filter((server) => mcpUsable(server) || mcpServerIds.includes(server.id))
      .map((server) => ({
        id: server.id,
        label: mcpUsable(server)
          ? server.display_name
          : t("scheduledTasks.form.mcpServerUnavailable", { name: server.display_name }),
      }))
    : [];
  for (const id of mcpServerIds) {
    if (!mcpOptions.some((server) => server.id === id)) {
      mcpOptions.push({ id, label: t("scheduledTasks.form.mcpServerUnavailable", { name: id }) });
    }
  }

  function toggleMcpServer(id: string, checked: boolean): void {
    setMcpServerIds((ids) => (checked ? [...ids, id] : ids.filter((saved) => saved !== id)));
  }
  const [projectId, setProjectId] = useState<string | null>(task?.projectId ?? initialProjectId);
  const { projects } = useChatProjects();
  const openProjects = projects.filter((project) => !project.archived || project.id === projectId);
  const [chosenEffort, setEffort] = useState<TaskReasoningEffort | null>(task?.reasoningEffort ?? null);
  const connection = useTaskConnection(model);
  const modelMissing = useTaskModelMissing(model);
  const loadedThinking = useLoadedThinking();
  const menu = effortMenu(
    connection,
    loadedThinking && (model === null || taskModelSelection(model).id === loadedThinking.model)
      ? loadedThinking
      : null,
  );
  const effort =
    chosenEffort === null || !menu?.connection
      ? chosenEffort
      : (chosenEffort === "off" ? menu.thinking?.canTurnOff : menu.levels.includes(chosenEffort as ThinkingLevel))
        ? chosenEffort
        : null;
  const offUnavailable = menu?.thinking != null && (!menu.thinking.thinks || !menu.thinking.canTurnOff);
  const { scrolled, moreBelow, attach: attachBody, onScroll: onBodyScroll } = useScrollFades();
  const { attach: attachPrompt, onScroll: onPromptScroll, className: promptFade } = useScrollFades();
  const [advanced, setAdvanced] = useState(() =>
    task === null
      ? initialProjectId !== null
      : task.notify !== "all" ||
        (newChatPerRun && task.archiveSuccessful) ||
        task.projectId !== null ||
        tools.maxToolCalls !== defaultTaskToolForm().maxToolCalls ||
        tools.maxRunMinutes !== defaultTaskToolForm().maxRunMinutes ||
        task.timezone !== browserTimeZone() ||
        form.until !== "",
  );
  useEffect(() => {
    let active = true;
    void listMcpServers().then(
      (servers) => { if (active) setMcpServers(servers); },
      () => { if (active) setMcpServers("error"); },
    );
    return () => { active = false; };
  }, []);
  const [busy, setBusy] = useState(false);
  const [timezone, setTimezone] = useState(() => task?.timezone ?? browserTimeZone());
  const inLimit = (value: number, max: number) => Number.isInteger(value) && value >= 1 && value <= max;
  const toolCallsValid = inLimit(tools.maxToolCalls, 200);
  const minutesValid = inLimit(tools.maxRunMinutes, 360);
  const advancedLocked = !toolCallsValid || !minutesValid;
  const advancedOpen = advanced || advancedLocked;
  const [limitsLeft, setLimitsLeft] = useState(() => ({ calls: !toolCallsValid, minutes: !minutesValid }));
  const [announcement, setAnnouncement] = useState("");
  const announce = (text: string) => {
    // Cleared first, so the same text is read again.
    setAnnouncement("");
    requestAnimationFrame(() => setAnnouncement(text));
  };
  const limitError = (label: TranslationKey, error: TranslationKey) => `${t(label)}: ${t(error)}`;
  const clearLimitError = (label: TranslationKey, error: TranslationKey) =>
    setAnnouncement((current) => (current === limitError(label, error) ? "" : current));
  const showCallsError = !toolCallsValid && limitsLeft.calls;
  const showMinutesError = !minutesValid && limitsLeft.minutes;
  const valid =
    prompt.trim() !== "" && scheduleFormComplete(form) && toolCallsValid && minutesValid &&
    !(tools.computer && tools.access !== "full") &&
    !(tools.skillsOn && tools.skills !== "*" && tools.skills.length === 0);
  const named = title.trim() !== "";
  const finalTitle = named ? title.trim() : titleFromPrompt(prompt);

  const zoned = formUsesZone(form);

  async function save() {
    if (!valid || busy) return;
    if (notify !== "none" && (!task || task.notify === "none")) askToNotify();
    setBusy(true);
    const schedule = scheduleFromForm(form);
    try {
      if (task) {
        // Only what changed: a rename must not move a run that is already due.
        const patch: ScheduledTaskPatch = {};
        if (finalTitle !== task.title) patch.title = finalTitle;
        if (prompt.trim() !== task.prompt) patch.prompt = prompt.trim();
        if (!sameSchedule(schedule, task.schedule)) patch.schedule = schedule;
        if (timezone !== task.timezone && zoned) patch.timezone = timezone;
        if (named !== task.named) patch.named = named;
        if (notify !== task.notify) patch.notify = notify;
        if (model !== task.model) patch.model = model;
        // Only a changed choice: a saved level the current model does not offer is kept, not cleared.
        if (chosenEffort !== task.reasoningEffort) patch.reasoningEffort = effort;
        if (allowLoad !== task.allowModelLoad) patch.allowModelLoad = allowLoad;
        if (archiveSuccessful !== task.archiveSuccessful) patch.archiveSuccessful = archiveSuccessful;
        if (projectId !== task.projectId) patch.projectId = projectId;
        Object.assign(patch, taskToolPatch(task, tools));
        if (mcpServerIds !== task.mcpServerIds && (mcpServerIds.length || task.mcpServerIds?.length)) {
          patch.mcpServerIds = mcpServerIds;
        }
        if (Object.keys(patch).length > 0) await update(task.id, patch);
      } else {
        await create({
          title: finalTitle,
          prompt: prompt.trim(),
          schedule,
          timezone,
          notify,
          named,
          model,
          reasoningEffort: effort,
          allowModelLoad: allowLoad,
          archiveSuccessful,
          projectId,
          ...taskToolPatch({} as ScheduledTask, tools),
          ...(mcpServerIds.length ? { mcpServerIds } : {}),
          ...(chat ? { threadId: chat.id } : {}),
        });
      }
      onClose();
    } catch (error) {
      toast.error(t("scheduledTasks.errors.saveFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog
      open={true}
      onOpenChange={(open) => {
        if (!open && !busy) onClose();
      }}
    >
      <DialogContent
        className="dialog-soft-surface flex flex-col gap-0 overflow-hidden px-0 pb-6 sm:max-w-xl"
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          const field = promptRef.current;
          field?.focus();
          field?.setSelectionRange(field.value.length, field.value.length);
        }}
        onEscapeKeyDown={(event) => {
          if (mentions.inputProps["aria-expanded"]) {
            event.preventDefault();
            mentions.close();
          }
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
            event.preventDefault();
            void save();
          }
        }}
      >
        <DialogHeader
          className={cn("border-b px-7 pb-4 transition-colors", scrolled ? "border-border" : "border-transparent")}
        >
          <DialogTitle className="text-ui-21">
            {task ? t("scheduledTasks.form.editTitle") : t("scheduledTasks.form.createTitle")}
          </DialogTitle>
          <DialogDescription className="sr-only">{t("scheduledTasks.description")}</DialogDescription>
          {chat && !task ? (
            <p className="text-ui-13 text-muted-foreground">
              {t("scheduledTasks.form.repliesInChat", { title: chat.title })}
            </p>
          ) : null}
        </DialogHeader>
        <div ref={attachBody} onScroll={onBodyScroll} className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-7 pt-1">
        {/* One child, so the scroll edges see every row that comes and goes. */}
        <div className="flex flex-col gap-4">
        <div className="flex flex-col gap-2">
          <div className={cn(CARD, "rounded-full")}>
            <Input
              id={`${ids}-name`}
              name="title"
              autoComplete="off"
              aria-label={t("scheduledTasks.form.name")}
              value={title}
              onChange={(event) => setTitle(event.target.value)}
              maxLength={120}
              disabled={busy}
              placeholder={t("scheduledTasks.form.namePlaceholder")}
              dir="auto"
              className="h-12 rounded-none border-none bg-transparent px-5 text-ui-15 font-medium shadow-none focus-visible:ring-0 dark:bg-transparent dark:focus-visible:bg-transparent"
            />
          </div>
          <div className="relative">
          <div className={CARD}>
            <Textarea
              {...mentions.inputProps}
              ref={(node) => {
                promptRef.current = node;
                attachPrompt(node);
              }}
              onScroll={onPromptScroll}
              dir="auto"
              id={`${ids}-prompt`}
              aria-label={t("scheduledTasks.form.instructions")}
              aria-describedby={`${ids}-prompt-hint`}
              value={prompt}
              onChange={(event) => {
                setPrompt(event.target.value);
                mentions.update(event.target.value, event.target.selectionStart ?? event.target.value.length);
              }}
              onSelect={(event) =>
                mentions.update(
                  event.currentTarget.value,
                  event.currentTarget.selectionStart ?? event.currentTarget.value.length,
                )
              }
              onKeyDown={(event) => {
                if (mentions.onKeyDown(event)) event.stopPropagation();
              }}
              onCompositionStart={() => {
                composingRef.current = true;
              }}
              onCompositionEnd={() => {
                composingRef.current = false;
              }}
              onBlur={() => {
                composingRef.current = false;
                mentions.close();
              }}
              maxLength={20_000}
              rows={5}
              disabled={busy}
              placeholder={t("scheduledTasks.form.instructionsPlaceholder")}
              className={cn(promptFade, "panel-scroll-fade max-h-60 min-h-32 resize-none rounded-none border-none bg-transparent px-5 py-3.5 text-ui-15 shadow-none focus-visible:ring-0 dark:bg-transparent dark:focus-visible:bg-transparent")}
            />
          </div>
          {mentions.popover}
          </div>
          {!tools.skillsOn && mentionsSkills && (
            <p className="px-1 text-ui-13 text-muted-foreground"><bdi>{t("scheduledTasks.form.mentionsNeedSkills")}</bdi></p>
          )}
        </div>
        <p id={`${ids}-prompt-hint`} className="sr-only">
          {t("scheduledTasks.form.instructionsHint")}
        </p>
        <p role="status" className="sr-only">{announcement}</p>
        <div className={CARD}>
          <Row id={`${ids}-model`} label={t("scheduledTasks.form.model")}>
            <div className="flex min-w-0 max-w-full items-center justify-end gap-1 [&>button:first-child]:min-w-0">
              <TaskModelPicker value={model} onChange={setModel} disabled={busy} />
              {model !== null && (
                <Tooltip>
                  <TooltipTrigger asChild={true}>
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon-sm"
                      aria-label={t("scheduledTasks.form.modelLoaded")}
                      onClick={() => setModel(null)}
                      disabled={busy}
                      className="shrink-0 text-muted-foreground"
                    >
                      <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3.5" />
                    </Button>
                  </TooltipTrigger>
                  <TooltipContent>{t("scheduledTasks.form.modelLoaded")}</TooltipContent>
                </Tooltip>
              )}
            </div>
          </Row>
          {model !== null && !connection && (
            <Row
              id={`${ids}-allow-load`}
              label={t("scheduledTasks.form.allowLoad")}
              hint={t("scheduledTasks.form.allowLoadHint")}
            >
              <Switch
                id={`${ids}-allow-load`}
                checked={allowLoad}
                onCheckedChange={setAllowLoad}
                disabled={busy}
                className="mr-2"
              />
            </Row>
          )}
          {menu && (
            // One child, so no divider runs between the row and its note.
            <div>
              <Row id={`${ids}-effort`} label={t("scheduledTasks.form.reasoning")}>
                <Select
                  value={effort ?? DEFAULT_EFFORT}
                  onValueChange={(value) =>
                    setEffort(value === DEFAULT_EFFORT ? null : (value as TaskReasoningEffort))
                  }
                  disabled={busy}
                >
                  <SelectTrigger id={`${ids}-effort`} className={BARE_SELECT}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent align="end" className="pill-menu">
                    <SelectItem value={DEFAULT_EFFORT}>{t("scheduledTasks.form.reasoningDefault")}</SelectItem>
                    <SelectItem value="off" disabled={offUnavailable && effort !== "off"}>
                      {t("thinkingLevels.off")}
                    </SelectItem>
                    {effort && RELATIVE_LABELS[effort] && (
                      <SelectItem value={effort}>{t(RELATIVE_LABELS[effort])}</SelectItem>
                    )}
                    {isThinkingLevel(effort) && !menu.levels.includes(effort) && (
                      <SelectItem value={effort}>
                        {t("thinkingLevels.usesLevel", {
                          level: thinkingLevelLabel(effort),
                          closest: thinkingLevelLabel(closestThinkingLevel(effort, menu.levels)),
                        })}
                      </SelectItem>
                    )}
                    {menu.levels.map((choice) => (
                      <SelectItem key={choice} value={choice}>
                        {levelLabel(choice, connection?.modelId)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </Row>
              <ThinkingNote
                thinking={menu.thinking}
                model={menu.model}
                className="-mt-2 px-5 pb-3 text-ui-13 text-muted-foreground"
              />
            </div>
          )}
        </div>
        {modelMissing && (
          <p role="status" className="-mt-2 px-1 text-ui-13 text-destructive">
            {t("scheduledTasks.form.modelMissing", { model: model ?? "" })}
          </p>
        )}
        {model !== null && !connection && (
          <p className="-mt-2 px-1 text-ui-13 text-muted-foreground">
            {allowLoad ? t("scheduledTasks.form.modelNoteAllowed") : t("scheduledTasks.form.modelNote")}
          </p>
        )}
        <ScheduleFields form={form} onChange={setForm} timeZone={timezone} now={now} disabled={busy} />
        <div className={CARD}>
          <Row id={`${ids}-web-search`} label={t("scheduledTasks.form.webSearch")}>
            <Switch
              id={`${ids}-web-search`}
              checked={tools.webSearch}
              onCheckedChange={(webSearch) => patchTools({ webSearch })}
              disabled={busy}
              className="mr-2"
            />
          </Row>
          <Row id={`${ids}-code`} label={t("scheduledTasks.form.code")} hint={t("scheduledTasks.form.codeHint")}>
            <Switch
              id={`${ids}-code`}
              checked={tools.code}
              onCheckedChange={(code) => patchTools({ code })}
              disabled={busy}
              className="mr-2"
            />
          </Row>
          <Row
            id={`${ids}-computer`}
            label={t("scheduledTasks.form.computerUse")}
            hint={t("scheduledTasks.form.computerUseHint")}
            description={computerUnavailableText}
            descriptionId={`${ids}-computer-note`}
          >
            <Switch
              id={`${ids}-computer`}
              checked={tools.computer}
              onCheckedChange={(computer) => {
                if (computer) {
                  accessBeforeComputer.current = tools.access === "full" ? null : tools.access;
                  patchTools({ computer, access: "full" });
                } else {
                  const previous = accessBeforeComputer.current;
                  accessBeforeComputer.current = null;
                  patchTools(previous ? { computer, access: previous } : { computer });
                }
                if (computer && tools.access !== "full") {
                  announce(`${t("scheduledTasks.form.computerUseNeedsFull")} ${t("scheduledTasks.form.fullAccessWarning")}`);
                }
                if (computer) requestAnimationFrame(() => document.getElementById(`${ids}-access-note`)?.scrollIntoView({ behavior: scrollBehavior(), block: "nearest" }));
              }}
              disabled={busy || (computerUnavailable !== null && !tools.computer)}
              aria-describedby={
                [computerUnavailable !== null && `${ids}-computer-note`, tools.computer && `${ids}-access-note`]
                  .filter(Boolean)
                  .join(" ") || undefined
              }
              className="mr-2"
            />
          </Row>
          {runsCode && (
            <Row
              id={`${ids}-access`}
              label={t("scheduledTasks.form.access")}
              descriptionId={`${ids}-access-note`}
              description={tools.access === "full" ? (
                <>
                  <span className={ERROR_TEXT}>{t("scheduledTasks.form.fullAccessWarning")}</span>
                  {tools.computer && <><br />{t("scheduledTasks.form.computerUseNeedsFull")}</>}
                </>
              ) : undefined}
            >
              <Select
                value={tools.access}
                onValueChange={(value) => patchTools({ access: value as TaskToolForm["access"] })}
                disabled={busy}
              >
                <SelectTrigger
                  id={`${ids}-access`}
                  aria-describedby={tools.access === "full" ? `${ids}-access-note` : undefined}
                  className={BARE_SELECT}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent align="end" className="pill-menu">
                  <SelectItem value="sandboxed" disabled={tools.computer}>
                    {t("scheduledTasks.form.accessSandboxed")}
                  </SelectItem>
                  <SelectItem value="full">{t("scheduledTasks.form.accessFull")}</SelectItem>
                </SelectContent>
              </Select>
            </Row>
          )}
          {tools.code && tools.access === "sandboxed" && (
            <Row id={`${ids}-sandbox`} label={t("scheduledTasks.form.sandbox")} hint={t("scheduledTasks.form.sandboxHint")}>
              <Select
                value={tools.sandboxLevel}
                onValueChange={(value) => patchTools({ sandboxLevel: value as TaskToolForm["sandboxLevel"] })}
                disabled={busy}
              >
                <SelectTrigger id={`${ids}-sandbox`} className={BARE_SELECT}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent align="end" className="pill-menu">
                  <SelectItem value="high">{t("scheduledTasks.form.sandboxHigh")}</SelectItem>
                  <SelectItem value="low">{t("scheduledTasks.form.sandboxLow")}</SelectItem>
                </SelectContent>
              </Select>
            </Row>
          )}
          <Row id={`${ids}-skills`} label={t("scheduledTasks.form.skills")} hint={t("scheduledTasks.form.skillsHint")}>
            <Switch
              id={`${ids}-skills`}
              checked={tools.skillsOn}
              onCheckedChange={(skillsOn) => patchTools({ skillsOn })}
              disabled={busy}
              className="mr-2"
            />
          </Row>
          {tools.skillsOn && (
            <Row id={`${ids}-skills-which`} label={t("scheduledTasks.form.skillsWhich")}>
              <Select
                value={tools.skills === "*" ? "all" : "chosen"}
                onValueChange={(value) => {
                  if (value === "all") {
                    if (tools.skills !== "*") chosenBeforeAll.current = tools.skills;
                    patchTools({ skills: "*" });
                  } else if (tools.skills === "*") {
                    patchTools({ skills: chosenBeforeAll.current });
                  }
                }}
                disabled={busy}
              >
                <SelectTrigger id={`${ids}-skills-which`} className={BARE_SELECT}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent align="end" className="pill-menu">
                  <SelectItem value="all">{t("scheduledTasks.form.skillsAll")}</SelectItem>
                  <SelectItem value="chosen">{t("scheduledTasks.form.skillsChosen")}</SelectItem>
                </SelectContent>
              </Select>
            </Row>
          )}
          {tools.skillsOn && tools.skills !== "*" && (
            <div
              role="group"
              aria-label={t("scheduledTasks.form.skillsChosen")}
              aria-describedby={!chosenSkills.length && skillOptions.length ? `${ids}-skills-note` : undefined}
              className="space-y-2 px-5 py-3 dark:border-t dark:border-border/60"
            >
              {skillOptions.length > SKILL_FILTER_FROM && (
                <search>
                  <Input
                    type="search"
                    value={skillFilter}
                    onChange={(event) => setSkillFilter(event.target.value)}
                    placeholder={t("scheduledTasks.form.skillsFilter")}
                    aria-label={t("scheduledTasks.form.skillsFilter")}
                    autoCorrect="off"
                    autoCapitalize="none"
                    spellCheck={false}
                    disabled={busy}
                    className="h-9 text-base md:text-ui-14"
                  />
                </search>
              )}
              <div className="-mx-1 max-h-74 space-y-2 overflow-y-auto overscroll-contain px-1">
              {shownSkillOptions.map((skill) => (
                <div key={skill.name} className="flex min-h-8 items-center">
                  <Checkbox
                    id={`${ids}-skill-${skill.name}`}
                    checked={chosenSkills.includes(skill.name)}
                    onCheckedChange={(checked) => toggleSkill(skill.name, checked === true)}
                    disabled={busy}
                  />
                  <label
                    htmlFor={`${ids}-skill-${skill.name}`}
                    className="min-w-0 flex-1 break-words py-1 ps-3 text-ui-15 text-foreground peer-enabled:cursor-pointer"
                  >
                    {skill.label}
                  </label>
                </div>
              ))}
              </div>
              {filterWord && !skillOptions.some((skill) => skill.label.toLocaleLowerCase().includes(filterWord)) && (
                <p className="text-ui-13 text-muted-foreground"><bdi>{t("skills.noMatch", { query: skillFilter.trim() })}</bdi></p>
              )}
              {skillsError && !skillCatalog.length ? (
                <p className="text-ui-13 text-muted-foreground">
                  {t("scheduledTasks.form.skillsLoadError")}{" "}
                  <button
                    type="button"
                    onClick={() => void listSkills(true).catch(() => undefined)}
                    disabled={busy}
                    className="rounded text-foreground underline underline-offset-2 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  >
                    {t("scheduledTasks.retry")}
                  </button>
                </p>
              ) : skillCatalogKnown && !skillOptions.length ? (
                <p className="text-ui-13 text-muted-foreground">{t("scheduledTasks.form.skillsEmpty")}</p>
              ) : null}
              {!chosenSkills.length && skillOptions.length > 0 && (
                <p id={`${ids}-skills-note`} className="pt-2 text-ui-13 leading-snug text-muted-foreground"><bdi>{t("scheduledTasks.form.skillsPickOne")}</bdi></p>
              )}
            </div>
          )}
          {mcpOptions.length > 0 ? (
            <div
              role="group"
              aria-labelledby={`${ids}-mcp-heading`}
              aria-describedby={`${ids}-mcp-hint`}
              className="space-y-2 px-5 py-3 dark:border-t dark:border-border/60"
            >
              <p id={`${ids}-mcp-heading`} className="text-ui-15 text-foreground">
                {t("scheduledTasks.form.mcpServers")}
              </p>
              {mcpOptions.map((server) => (
                <div key={server.id} className="flex min-h-8 items-center">
                  <Checkbox
                    id={`${ids}-mcp-${server.id}`}
                    checked={mcpServerIds.includes(server.id)}
                    onCheckedChange={(checked) => toggleMcpServer(server.id, checked === true)}
                    disabled={busy}
                  />
                  <label
                    htmlFor={`${ids}-mcp-${server.id}`}
                    className="min-w-0 flex-1 break-words py-1 ps-3 text-ui-15 text-foreground peer-enabled:cursor-pointer"
                  >
                    {server.label}
                  </label>
                </div>
              ))}
              {mcpServers === "error" && (
                <p className="text-ui-13 text-muted-foreground">{t("scheduledTasks.form.mcpServersLoadError")}</p>
              )}
              <p id={`${ids}-mcp-hint`} className="text-ui-13 leading-snug text-muted-foreground">
                {t("scheduledTasks.form.mcpServersHint")}
              </p>
            </div>
          ) : mcpServers !== null && (
            <Row
              id={`${ids}-mcp`}
              label={t("scheduledTasks.form.mcpServers")}
              description={t(mcpServers === "error" ? "scheduledTasks.form.mcpServersLoadError" : "scheduledTasks.form.mcpServersEmpty")}
              descriptionId={`${ids}-mcp-note`}
            >
              <Switch
                id={`${ids}-mcp`}
                checked={false}
                disabled={true}
                aria-describedby={`${ids}-mcp-note`}
                className="mr-2"
              />
            </Row>
          )}
        </div>
        <div className="pb-5">
          <button
            type="button"
            aria-expanded={advancedOpen}
            aria-controls={advancedOpen ? `${ids}-advanced` : undefined}
            aria-disabled={advancedLocked || undefined}
            onClick={() => {
              if (advancedLocked) return;
              setAdvanced(!advancedOpen);
              if (!advancedOpen) requestAnimationFrame(() => document.getElementById(`${ids}-advanced`)?.scrollIntoView({ behavior: scrollBehavior(), block: "nearest" }));
            }}
            className="flex cursor-pointer items-center gap-1 rounded-md px-1 text-ui-14 text-muted-foreground transition-colors hover:text-foreground aria-disabled:cursor-default aria-disabled:hover:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {t("scheduledTasks.form.advanced")}
            <HugeiconsIcon
              icon={ChevronRightStandardIcon}
              strokeWidth={2}
              className={cn("size-4 transition-transform motion-reduce:transition-none", advancedOpen ? "rotate-90" : "rtl:rotate-180")}
            />
          </button>
          {advancedOpen && (
            <div id={`${ids}-advanced`} className="mt-3 flex flex-col gap-3">
            <div className={CARD}>
              {zoned && (
                <Row id={`${ids}-zone`} label={t("scheduledTasks.form.timeZone")}>
                  <ZonePicker
                    id={`${ids}-zone`}
                    value={timezone}
                    onChange={(zone) => {
                      if (!task) setForm((current) => rezoneForm(current, now, timezone, zone));
                      setTimezone(zone);
                    }}
                    disabled={busy} now={now.getTime()} className={BARE_SELECT} />
                </Row>
              )}
              <PeriodRows form={form} onChange={setForm} timeZone={timezone} now={now} disabled={busy} />
            </div>
            <div className={CARD}>
              <Row id={`${ids}-notify`} label={t("scheduledTasks.form.notifications")}>
                <Select
                  value={notify}
                  onValueChange={(value) => setNotify(value as TaskNotify)}
                  disabled={busy}
                >
                  <SelectTrigger id={`${ids}-notify`} className={BARE_SELECT}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent align="end" className="pill-menu">
                    {NOTIFY_CHOICES.map((choice) => (
                      <SelectItem key={choice} value={choice}>
                        {t(NOTIFY_LABELS[choice])}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </Row>
              {newChatPerRun && (
                <Row id={`${ids}-archive`} label={t("scheduledTasks.form.archiveSuccessful")}>
                  <Switch
                    id={`${ids}-archive`}
                    checked={archiveSuccessful}
                    onCheckedChange={setArchiveSuccessful}
                    disabled={busy}
                    className="mr-2"
                  />
                </Row>
              )}
              <Row id={`${ids}-project`} label={t("scheduledTasks.form.project")}>
                <Select
                  value={projectId ?? NO_PROJECT}
                  onValueChange={(value) => setProjectId(value === NO_PROJECT ? null : value)}
                  disabled={busy}
                >
                  <SelectTrigger id={`${ids}-project`} className={cn(BARE_SELECT, "max-w-[60%] [&_[data-slot=select-value]>span]:truncate")}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent align="end" className={cn(LONG_LIST, "max-w-72")}>
                    {openProjects.map((project) => (
                      <SelectItem key={project.id} value={project.id}>
                        <HugeiconsIcon icon={Folder01Icon} strokeWidth={1.75} className="size-icon" />
                        <span dir="auto" className="min-w-0 whitespace-normal [overflow-wrap:anywhere]">{project.name}</span>
                      </SelectItem>
                    ))}
                    <SelectItem value={NO_PROJECT}>{t("scheduledTasks.form.projectNone")}</SelectItem>
                  </SelectContent>
                </Select>
              </Row>
            </div>
            <div className={CARD}>
              <Row
                id={`${ids}-max-tool-calls`}
                label={t("scheduledTasks.form.maxToolCalls")}
                descriptionId={`${ids}-max-tool-calls-error`}
                description={showCallsError ? <span className={ERROR_TEXT}>{t("scheduledTasks.form.toolCallsRange")}</span> : undefined}
              >
                <Input
                  id={`${ids}-max-tool-calls`}
                  name="maxToolCalls"
                  autoComplete="off"
                  aria-invalid={showCallsError}
                  aria-describedby={showCallsError ? `${ids}-max-tool-calls-error` : undefined}
                  type="number"
                  min={1}
                  max={200}
                  step={1}
                  value={Number.isNaN(tools.maxToolCalls) ? "" : tools.maxToolCalls}
                  inputMode="numeric"
                  onChange={(event) => {
                    const maxToolCalls = event.target.valueAsNumber;
                    patchTools({ maxToolCalls });
                    if (inLimit(maxToolCalls, 200)) clearLimitError("scheduledTasks.form.maxToolCalls", "scheduledTasks.form.toolCallsRange");
                  }}
                  onBlur={() => {
                    if (!toolCallsValid && !showCallsError) announce(limitError("scheduledTasks.form.maxToolCalls", "scheduledTasks.form.toolCallsRange"));
                    setLimitsLeft((left) => ({ ...left, calls: true }));
                  }}
                  disabled={busy}
                  className={cn(NUMBER_FIELD, "w-18")}
                />
              </Row>
              <Row
                id={`${ids}-time-limit`}
                label={t("scheduledTasks.form.timeLimit")}
                descriptionId={`${ids}-time-limit-error`}
                description={showMinutesError ? <span className={ERROR_TEXT}>{t("scheduledTasks.form.timeLimitRange")}</span> : undefined}
              >
                <Input
                  id={`${ids}-time-limit`}
                  name="maxRunMinutes"
                  autoComplete="off"
                  aria-invalid={showMinutesError}
                  aria-describedby={showMinutesError ? `${ids}-time-limit-error` : undefined}
                  type="number"
                  min={1}
                  max={360}
                  step={1}
                  value={Number.isNaN(tools.maxRunMinutes) ? "" : tools.maxRunMinutes}
                  inputMode="numeric"
                  onChange={(event) => {
                    const maxRunMinutes = event.target.valueAsNumber;
                    patchTools({ maxRunMinutes });
                    if (inLimit(maxRunMinutes, 360)) clearLimitError("scheduledTasks.form.timeLimit", "scheduledTasks.form.timeLimitRange");
                  }}
                  onBlur={() => {
                    if (!minutesValid && !showMinutesError) announce(limitError("scheduledTasks.form.timeLimit", "scheduledTasks.form.timeLimitRange"));
                    setLimitsLeft((left) => ({ ...left, minutes: true }));
                  }}
                  disabled={busy}
                  className={cn(NUMBER_FIELD, "w-18")}
                />
              </Row>
            </div>
            </div>
          )}
        </div>
        </div>
        </div>
        <DialogFooter
          className={cn("flex-wrap gap-2 border-t px-7 pt-4 transition-colors sm:justify-between", moreBelow ? "border-border" : "border-transparent")}
        >
          {task && onDelete ? (
            <Button
              type="button"
              variant="destructive"
              disabled={busy}
              onClick={() => {
                onClose();
                onDelete(task);
              }}
            >
              {t("common.delete")}
            </Button>
          ) : (
            <span />
          )}
          <span className="flex flex-wrap gap-2">
            <Button type="button" variant="muted" disabled={busy} onClick={onClose}>
              {t("common.cancel")}
            </Button>
            <Button type="button" disabled={!valid || busy} onClick={() => void save()}>
              {busy
                ? t("common.saving")
                : task
                  ? t("common.save")
                  : t("scheduledTasks.form.create")}
            </Button>
          </span>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
