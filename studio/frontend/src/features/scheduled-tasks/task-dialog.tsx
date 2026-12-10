// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useTimeFormat } from "@/lib/time-format";
import { Cancel01Icon, InformationCircleIcon, MinusSignIcon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { Folder01Icon } from "@/lib/folder-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useId, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Calendar } from "@/components/ui/calendar";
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
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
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
  useChatRuntimeStore,
  useExternalProvidersStore,
  useSkillsCatalog,
} from "@/features/chat";
import { useTextareaSkillMentions } from "@/components/assistant-ui/skill-mentions";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { primeNativeNotificationPermission } from "@/lib/native-notifications";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import type { ScheduledTask, ScheduledTaskPatch, TaskNotify, TaskReasoningEffort } from "./api";
import {
  INTERVAL_UNITS,
  ISO_WEEKDAYS,
  type IntervalUnit,
  MAX_EVERY,
  REPEAT_KINDS,
  type RepeatKind,
  type ScheduleForm,
  type TaskToolForm,
  browserTimeZone,
  clockFace,
  defaultScheduleForm,
  defaultTaskToolForm,
  formatDay,
  formFromSchedule,
  formUsesStart,
  formUsesZone,
  intervalUnitName,
  localDateKey,
  nextMonthDateKey,
  rezoneForm,
  zoneDateKey,
  sameSchedule,
  scheduleFormComplete,
  scheduleFromForm,
  taskToolFormFromTask,
  taskToolPatch,
  titleFromPrompt,
  weekdayName,
} from "./schedule";
import { useScheduledTasksStore } from "./store";
import { taskModelSelection } from "./task-model-pick";
import { TaskModelPicker, useTaskModelMissing } from "./task-model-picker";
import { ZonePicker } from "./zone-picker";

const REPEAT_LABELS: Record<RepeatKind, TranslationKey> = {
  once: "scheduledTasks.form.once",
  hourly: "scheduledTasks.form.hourly",
  daily: "scheduledTasks.form.daily",
  weekdays: "scheduledTasks.form.weekdays",
  weekly: "scheduledTasks.form.weekly",
  monthly: "scheduledTasks.form.monthly",
  custom: "scheduledTasks.form.custom",
};
const NOTIFY_LABELS: Record<TaskNotify, TranslationKey> = {
  all: "scheduledTasks.form.notifyAll",
  failures: "scheduledTasks.form.notifyFailures",
  none: "scheduledTasks.form.notifyNone",
};
const NOTIFY_CHOICES: readonly TaskNotify[] = ["all", "failures", "none"];
const DAYS_OF_MONTH = Array.from({ length: 31 }, (_, index) => index + 1);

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

function Row({
  id,
  label,
  hint,
  description,
  descriptionId,
  children,
}: {
  id?: string;
  label: string;
  hint?: string;
  /** A line under the row, for what the value means or why it can't change. */
  description?: ReactNode;
  descriptionId?: string;
  children: ReactNode;
}) {
  const line = (
    // A control that wraps under its label stays on the value edge, like the ones that fit beside it.
    <div className={cn("flex min-h-14 flex-wrap items-center justify-between gap-x-4 gap-y-2 px-5 py-2 [&>:last-child]:ms-auto", description && "min-h-12 pb-0")}>
      <span className="flex items-center gap-1.5">
        {/* A row whose control names itself (a group, or a button with its own label) gets plain text, not a label tied to nothing. */}
        {id ? (
          <label htmlFor={id} className="text-ui-15 text-foreground">
            {label}
          </label>
        ) : (
          <span className="text-ui-15 text-foreground">{label}</span>
        )}
        {hint && (
          <Tooltip>
            <TooltipTrigger asChild={true}>
              <button
                type="button"
                aria-label={hint}
                // The hit area reaches 24px around the small icon without moving it.
                className="relative inline-flex rounded text-muted-foreground transition-colors after:absolute after:-inset-1.5 after:content-[''] hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
              >
                <HugeiconsIcon icon={InformationCircleIcon} className="size-[var(--ui-icon-size-hint)]" />
              </button>
            </TooltipTrigger>
            <TooltipContent className="max-w-[calc(300px*var(--ui-space-scale,1))] text-ui-11 leading-snug">
              {hint}
            </TooltipContent>
          </Tooltip>
        )}
      </span>
      {children}
    </div>
  );
  if (!description) return line;
  return (
    <div>
      {line}
      <p id={descriptionId} role="note" className="px-5 pb-3 text-ui-13 leading-snug text-muted-foreground"><bdi>{description}</bdi>
      </p>
    </div>
  );
}

// Small error text: the shared destructive red is under 4.5:1 on the card at this size, in both themes.
const ERROR_TEXT = "text-[#c23b30] dark:text-[#f28b84]";

// Past this many skills, the picked list gets a filter field.
const SKILL_FILTER_FROM = 10;

// Dark mode separates by fill, not outline: a white wash on the card surface, no borders or dividers.
const CARD =
  "flex flex-col divide-y divide-border overflow-hidden rounded-[20px] border border-border dark:divide-y-0 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]";
const BARE_SELECT =
  "-mr-1.5 h-9 w-auto gap-1.5 border-none bg-transparent px-3.5 text-ui-15 text-muted-foreground shadow-none hover:text-foreground focus-visible:ring-1 dark:bg-transparent";
// Keeps the input's own field shape, so it reads as editable among the bare selects, and leaves
// room on the right for the stepper that shows on hover and focus.
const NUMBER_FIELD = "w-15 pl-3 pr-7 text-center text-ui-15 tabular-nums shadow-none dark:[color-scheme:dark]";
// A count with its own − and + buttons. The buttons sit inside the pill, inset evenly so their
// circles follow its curve; the field steps with the arrow keys, so they stay out of the tab order.
const STEPPER =
  "flex h-7 shrink-0 items-center rounded-full border border-border bg-background p-0.5 transition-colors has-[input:focus-visible]:border-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:has-[input:focus-visible]:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]";
// The ::after reaches above and below the 24px circle, for a taller touch target that doesn't overlap the field.
const STEP_BUTTON =
  "relative after:absolute after:inset-x-0 after:-inset-y-1.5 after:content-[''] flex aspect-square h-full cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-[rgb(0_0_0_/_calc(0.06*var(--contrast-wash-gain,1)))] hover:text-foreground active:bg-[rgb(0_0_0_/_calc(0.1*var(--contrast-wash-gain,1)))] disabled:cursor-default disabled:bg-transparent disabled:opacity-35 dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:active:bg-[rgb(255_255_255_/_calc(0.15*var(--contrast-wash-gain,1)))] [-webkit-tap-highlight-color:transparent]";

function CountStepper({
  id,
  value,
  min,
  max,
  disabled,
  onChange,
}: {
  id: string;
  value: number;
  min: number;
  max: number;
  disabled?: boolean;
  onChange: (value: number) => void;
}) {
  const step = (direction: 1 | -1) => {
    const from = Number.isNaN(value) ? min - direction : value;
    onChange(Math.min(max, Math.max(min, Math.round(from) + direction)));
  };
  const button = (direction: 1 | -1) => (
    <button
      type="button"
      tabIndex={-1}
      aria-hidden={true}
      disabled={disabled || (direction === -1 ? value <= min : value >= max)}
      // Keeps focus in the field (or wherever it was) instead of on a button that is not in the tab order.
      onMouseDown={(event) => event.preventDefault()}
      onClick={() => step(direction)}
      className={STEP_BUTTON}
    >
      <HugeiconsIcon icon={direction === 1 ? PlusSignIcon : MinusSignIcon} strokeWidth={2} className="size-3" />
    </button>
  );
  return (
    <span className={cn(STEPPER, disabled && "opacity-50")}>
      {button(-1)}
      <input
        id={id}
        type="number"
        inputMode="numeric"
        min={min}
        max={max}
        step={1}
        autoComplete="off"
        value={Number.isNaN(value) ? "" : value}
        onChange={(event) => onChange(event.target.valueAsNumber)}
        disabled={disabled}
        className="h-full w-6 min-w-0 bg-transparent text-center text-ui-14 text-foreground tabular-nums outline-none disabled:cursor-not-allowed dark:[color-scheme:dark]"
      />
      {button(1)}
    </span>
  );
}

// Its scroll buttons paint the base popover colour, which shows as bands on the lifted dark menu.
const LONG_LIST =
  "max-h-[min(--spacing(72),var(--radix-select-content-available-height))] [&_[data-slot^=select-scroll]]:bg-transparent";

const HOURS = Array.from({ length: 24 }, (_, hour) => hour);
const MINUTES = Array.from({ length: 60 }, (_, minute) => minute);
const NO_ICON = "hidden";
const SEGMENT =
  "h-9 w-auto gap-0 border-none bg-transparent px-0.5 text-ui-15 text-muted-foreground tabular-nums shadow-none hover:text-foreground focus-visible:ring-1 dark:bg-transparent";

function ClockPicker({
  id,
  label,
  value,
  onChange,
  disabled,
}: { id?: string; label: string; value: string; onChange: (next: string) => void; disabled: boolean }) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const face = clockFace(locale);
  const [hour, minute] = value.split(":").map(Number);
  const set = (nextHour: number, nextMinute: number) =>
    onChange(`${String(nextHour).padStart(2, "0")}:${String(nextMinute).padStart(2, "0")}`);
  const pm = hour >= 12;
  const hourItems = face.twelve ? HOURS.slice(0, 12).map((h) => h + (pm ? 12 : 0)) : HOURS;
  const period = face.twelve && (
    <Select value={pm ? "pm" : "am"} onValueChange={(next) => set((hour % 12) + (next === "pm" ? 12 : 0), minute)} disabled={disabled}>
      <SelectTrigger aria-label={`${label}, ${face.periods[0]}/${face.periods[1]}`} className={cn(SEGMENT, face.periodFirst ? "mr-1" : "ml-1")} iconClassName={NO_ICON}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent align="end">
        <SelectItem value="am">{face.periods[0]}</SelectItem>
        <SelectItem value="pm">{face.periods[1]}</SelectItem>
      </SelectContent>
    </Select>
  );
  return (
    <span className="flex items-center">
      {face.periodFirst && period}
      <Select value={String(hour)} onValueChange={(next) => set(Number(next), minute)} disabled={disabled}>
        <SelectTrigger id={id} aria-label={`${label}, ${t("scheduledTasks.form.hour")}`} className={SEGMENT} iconClassName={NO_ICON}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent align="end" className={LONG_LIST}>
          {hourItems.map((h) => (
            <SelectItem key={h} value={String(h)}>
              {face.twelve ? String(h % 12 || 12) : String(h).padStart(2, "0")}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <span aria-hidden={true} className="text-ui-15 text-muted-foreground">:</span>
      <Select value={String(minute)} onValueChange={(next) => set(hour, Number(next))} disabled={disabled}>
        <SelectTrigger aria-label={`${label}, ${t("scheduledTasks.form.minute")}`} className={SEGMENT} iconClassName={NO_ICON}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent align="end" className={LONG_LIST}>
          {MINUTES.map((m) => (
            <SelectItem key={m} value={String(m)}>
              {String(m).padStart(2, "0")}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {!face.periodFirst && period}
    </span>
  );
}

function keyDay(key: string): Date {
  const [year, month, day] = key.split("-").map(Number);
  return new Date(year, month - 1, day);
}

function DateField({
  id,
  label,
  value,
  min,
  onChange,
  disabled,
  className,
}: {
  id?: string;
  label: string;
  value: string;
  min?: string;
  onChange: (day: string) => void;
  disabled: boolean;
  className?: string;
}) {
  const locale = useLocale();
  const [open, setOpen] = useState(false);
  const day = keyDay(value);
  const first = min ? keyDay(min) : undefined;
  const text = formatDay(value, locale);
  return (
    <Popover open={open} onOpenChange={setOpen} modal={true}>
      <PopoverTrigger asChild={true}>
        <button
          id={id}
          type="button"
          aria-label={`${label}, ${text}`}
          disabled={disabled}
          className={cn(BARE_SELECT, "flex cursor-pointer items-center disabled:cursor-not-allowed", className)}
        >
          <bdi>{text}</bdi>
          <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={2} className="size-4 shrink-0 text-muted-foreground" />
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" sideOffset={4} className="w-auto rounded-lg p-2">
        <Calendar
          mode="single"
          required={true}
          selected={day}
          defaultMonth={day}
          startMonth={first}
          showOutsideDays={false}
          // Six rows in every month, so paging months never resizes the popover and flips its side.
          fixedWeeks={true}
          disabled={first && { before: first }}
          onSelect={(picked) => {
            onChange(localDateKey(picked));
            setOpen(false);
          }}
        />
      </PopoverContent>
    </Popover>
  );
}

function WeekdayToggles({
  selected,
  onToggle,
  disabled,
}: { selected: readonly number[]; onToggle: (day: number) => void; disabled: boolean }) {
  const t = useT();
  const locale = useLocale();
  return (
    <div role="group" aria-label={t("scheduledTasks.form.days")} className="flex flex-wrap justify-end gap-1">
      {ISO_WEEKDAYS.map((day) => {
        const on = selected.includes(day);
        return (
          <button
            key={day}
            type="button"
            aria-pressed={on}
            title={weekdayName(day, locale, "long")}
            disabled={disabled}
            onClick={() => onToggle(day)}
            className={cn(
              "h-8 min-w-11 cursor-pointer rounded-full px-2.5 text-ui-13 font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50",
              on
                ? "bg-primary text-primary-foreground"
                : "bg-muted text-muted-foreground hover:text-foreground dark:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:text-foreground/75",
            )}
          >
            {weekdayName(day, locale, "short")}
          </button>
        );
      })}
    </div>
  );
}

// Select values cannot be empty, so null (the model's default, no project) has a stand-in.
const NO_PROJECT = "__none__";
const DEFAULT_EFFORT = "__default__";
const RELATIVE_LABELS: Partial<Record<TaskReasoningEffort, TranslationKey>> = {
  off: "scheduledTasks.form.reasoningOff",
  lowest: "scheduledTasks.form.reasoningLowest",
  highest: "scheduledTasks.form.reasoningHighest",
};
const ALL_EFFORTS: readonly TaskReasoningEffort[] = ["off", "lowest", "highest"];
const CONNECTION_LEVELS: readonly TaskReasoningEffort[] = ["minimal", "low", "medium", "high", "xhigh", "max"];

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

type LoadedReasoning = { supportsReasoning: boolean; reasoningStyle: string; reasoningAlwaysOn: boolean };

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

/** Efforts the task's model takes; all of them for an unloaded model (a run resolves it), empty when none. */
function effortChoices(
  connection: ConnectionChoice | undefined,
  loaded: LoadedReasoning | null,
): readonly TaskReasoningEffort[] {
  if (!connection) {
    if (!loaded) return ALL_EFFORTS;
    if (!loaded.supportsReasoning) return [];
    return loaded.reasoningAlwaysOn || loaded.reasoningStyle === "reasoning_effort"
      ? ["lowest", "highest"]
      : ALL_EFFORTS;
  }
  const { provider, modelId } = connection;
  const caps = getExternalReasoningCapabilities(provider.providerType, modelId, {
    isReasoningProvider: provider.isReasoningModel === true,
    baseUrl: provider.baseUrl ?? null,
    apiType: provider.apiType,
    reasoningConfig: provider.reasoningConfig,
  });
  if (!externalReasoningTakesEffort(caps)) return [];
  const levels = CONNECTION_LEVELS.filter((level) =>
    (caps.reasoningEffortLevels as readonly string[]).includes(level),
  );
  return caps.supportsReasoningOff ? ["off", ...levels] : levels;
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
  // Undefined until the task list loads: no reason yet, so the switch stays usable and the server decides.
  const computerUnavailable = useScheduledTasksStore((state) => state.computerUseUnavailable) ?? null;
  const computerUnavailableCode = useScheduledTasksStore((state) => state.computerUseUnavailableCode);
  // The two scheduled-only reasons are worded here; any other comes from the server, after a lead-in.
  const computerUnavailableText =
    computerUnavailable === null
      ? undefined
      : computerUnavailableCode === "off"
        ? t("scheduledTasks.form.computerUseOff")
        : computerUnavailableCode === "no_idle_time"
          ? t("scheduledTasks.form.computerUseNoIdleTime")
          : `${t("scheduledTasks.form.computerUseUnavailableHere")} ${computerUnavailable}`;
  // The Access that computer use replaced with Full access, restored when computer use is turned off again.
  const accessBeforeComputer = useRef<TaskToolForm["access"] | null>(null);
  const chosenBeforeAll = useRef<string[]>([]);
  // The computer-use reason may be stale (Settings changed since the list loaded, or opened from a chat).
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
  // Only a loaded catalog can say a picked skill is gone; while loading, or after a failed load, it keeps its plain name.
  const skillCatalogKnown = skillsListed && !skillsError;
  for (const name of chosenSkills) {
    if (!skillOptions.some((skill) => skill.name === name)) {
      skillOptions.push({ name, label: skillCatalogKnown ? t("scheduledTasks.form.skillUnavailable", { name }) : name });
    }
  }
  const filterWord = skillFilter.trim().toLocaleLowerCase();
  // Picked skills stay in view, so a filter never hides what the task will get.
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
  const mcpOptions = Array.isArray(mcpServers)
    ? mcpServers
      .filter((server) => server.is_enabled || mcpServerIds.includes(server.id))
      .map((server) => ({
        id: server.id,
        label: server.is_enabled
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
  const checkpoint = useChatRuntimeStore((state) => state.params.checkpoint);
  const supportsReasoning = useChatRuntimeStore((state) => state.supportsReasoning);
  const reasoningStyle = useChatRuntimeStore((state) => state.reasoningStyle);
  const reasoningAlwaysOn = useChatRuntimeStore((state) => state.reasoningAlwaysOn);
  const loadedReasoning =
    checkpoint && !connection && (model === null || taskModelSelection(model).id === checkpoint)
      ? { supportsReasoning, reasoningStyle, reasoningAlwaysOn }
      : null;
  const efforts = effortChoices(connection, loadedReasoning);
  const effort = chosenEffort !== null && efforts.includes(chosenEffort) ? chosenEffort : null;
  const { scrolled, moreBelow, attach: attachBody, onScroll: onBodyScroll } = useScrollFades();
  // Fades the prompt's cut edge, so text past it shows there is more.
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
  // An out-of-range limit keeps Advanced open, so the field saying why Create is off stays in view.
  const advancedLocked = !toolCallsValid || !minutesValid;
  const advancedOpen = advanced || advancedLocked;
  // A limit says it's out of range once its field is left, or at once when the saved task already is.
  const [limitsLeft, setLimitsLeft] = useState(() => ({ calls: !toolCallsValid, minutes: !minutesValid }));
  // Read out what shows up after focus has moved on: a limit's error, or Access switching to Full access.
  const [announcement, setAnnouncement] = useState("");
  const announce = (text: string) => {
    // Cleared first, so the same text is read again.
    setAnnouncement("");
    requestAnimationFrame(() => setAnnouncement(text));
  };
  const limitError = (label: TranslationKey, error: TranslationKey) => `${t(label)}: ${t(error)}`;
  // A fixed limit takes its error out of the live region, so it isn't found later.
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

  const unit = form.repeat === "custom" ? form.unit : null;
  const pickDays = form.repeat === "weekly" || unit === "weeks";
  const pickMonthDay = form.repeat === "monthly" || unit === "months";
  const hourWindow = form.repeat === "hourly" && form.windowed;
  const zoned = formUsesZone(form);
  const patchForm = (patch: Partial<ScheduleForm>) => setForm((current) => ({ ...current, ...patch }));
  const toggleDay = (field: "days" | "hourDays", day: number) =>
    setForm((current) => ({
      ...current,
      [field]: current[field].includes(day)
        ? current[field].filter((entry) => entry !== day)
        : [...current[field], day],
    }));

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
          // Only what differs from the server's defaults (a task with no tool fields).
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
        className="corner-squircle dialog-soft-surface flex flex-col gap-0 overflow-hidden px-0 pb-6 sm:max-w-xl"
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
                // The picker takes Enter, Tab, the arrows and Escape while it is open.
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
          {efforts.length > 0 && (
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
                <SelectContent align="end">
                  {efforts.includes("off") && (
                    <SelectItem value="off">{t("scheduledTasks.form.reasoningOff")}</SelectItem>
                  )}
                  <SelectItem value={DEFAULT_EFFORT}>{t("scheduledTasks.form.reasoningDefault")}</SelectItem>
                  {efforts.filter((choice) => choice !== "off").map((choice) => (
                    <SelectItem key={choice} value={choice}>
                      {RELATIVE_LABELS[choice]
                        ? t(RELATIVE_LABELS[choice])
                        : levelLabel(choice, connection?.modelId)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Row>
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
        <div className={CARD}>
          <Row id={`${ids}-repeat`} label={t("scheduledTasks.form.repeat")}>
            <Select
              value={form.repeat}
              onValueChange={(value) => patchForm({ repeat: value as RepeatKind })}
              disabled={busy}
            >
              <SelectTrigger id={`${ids}-repeat`} className={BARE_SELECT}>
                <SelectValue />
              </SelectTrigger>
              <SelectContent align="end">
                {REPEAT_KINDS.map((kind) => (
                  <SelectItem key={kind} value={kind}>
                    {t(REPEAT_LABELS[kind])}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Row>
          {form.repeat === "custom" && (
            <Row id={`${ids}-every`} label={t("scheduledTasks.form.every")}>
              {/* On a very narrow row the unit drops under the count instead of shrinking to an ellipsis. */}
              <span className="flex min-w-0 flex-wrap items-center justify-end gap-x-0.5 gap-y-1">
                <CountStepper
                  id={`${ids}-every`}
                  value={form.every}
                  min={1}
                  max={MAX_EVERY}
                  disabled={busy}
                  onChange={(every) => patchForm({ every })}
                />
                <Select
                  value={form.unit}
                  onValueChange={(value) => patchForm({ unit: value as IntervalUnit })}
                  disabled={busy}
                >
                  <SelectTrigger aria-label={t("scheduledTasks.form.every")} className={cn(BARE_SELECT, "min-w-0 ps-2.5 *:data-[slot=select-value]:block *:data-[slot=select-value]:truncate")}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent align="end">
                    {INTERVAL_UNITS.map((unit) => (
                      <SelectItem key={unit} value={unit}>
                        {intervalUnitName(unit, form.every, locale)}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </span>
            </Row>
          )}
          {form.repeat === "hourly" && (
            <Row id={`${ids}-hours`} label={t("scheduledTasks.form.intervalHours")}>
              <CountStepper
                id={`${ids}-hours`}
                value={form.hours}
                min={1}
                max={24}
                disabled={busy}
                onChange={(hours) => patchForm({ hours })}
              />
            </Row>
          )}
          {form.repeat === "hourly" && (
            <Row id={`${ids}-between`} label={t("scheduledTasks.form.between")}>
              <span className="flex items-center gap-2">
                {form.windowed && (
                  <span className="flex items-center">
                    <ClockPicker
                      label={`${t("scheduledTasks.form.between")}, ${t("scheduledTasks.form.windowFrom")}`}
                      value={form.windowFrom}
                      onChange={(windowFrom) => patchForm({ windowFrom })}
                      disabled={busy}
                    />
                    <span aria-hidden={true} className="px-1.5 text-ui-15 text-muted-foreground">–</span>
                    <ClockPicker
                      label={`${t("scheduledTasks.form.between")}, ${t("scheduledTasks.form.windowTo")}`}
                      value={form.windowTo}
                      onChange={(windowTo) => patchForm({ windowTo })}
                      disabled={busy}
                    />
                  </span>
                )}
                <Switch
                  id={`${ids}-between`}
                  checked={form.windowed}
                  onCheckedChange={(windowed) => patchForm({ windowed })}
                  disabled={busy}
                />
              </span>
            </Row>
          )}
          {hourWindow && (
            <Row label={t("scheduledTasks.form.days")}>
              <WeekdayToggles selected={form.hourDays} onToggle={(day) => toggleDay("hourDays", day)} disabled={busy} />
            </Row>
          )}
          {form.repeat === "once" && (
            <Row id={`${ids}-date`} label={t("scheduledTasks.form.date")}>
              <DateField
                id={`${ids}-date`}
                value={form.date}
                label={t("scheduledTasks.form.date")}
                min={zoneDateKey(now, timezone)}
                onChange={(date) => patchForm({ date })}
                disabled={busy}
              />
            </Row>
          )}
          {pickMonthDay && (
            <Row id={`${ids}-day`} label={t("scheduledTasks.form.dayOfMonth")}>
              <Select
                value={String(form.dayOfMonth)}
                onValueChange={(value) => patchForm({ dayOfMonth: Number(value) })}
                disabled={busy}
              >
                <SelectTrigger id={`${ids}-day`} className={BARE_SELECT}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent align="end" className={LONG_LIST}>
                  {DAYS_OF_MONTH.map((day) => (
                    <SelectItem key={day} value={String(day)}>
                      {day}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Row>
          )}
          {pickDays && (
            <Row label={t("scheduledTasks.form.days")}>
              <WeekdayToggles selected={form.days} onToggle={(day) => toggleDay("days", day)} disabled={busy} />
            </Row>
          )}
          {formUsesStart(form) && (
            <Row id={`${ids}-start`} label={t("scheduledTasks.form.starts")} hint={t("scheduledTasks.form.startsHint")}>
              <DateField
                id={`${ids}-start`}
                label={t("scheduledTasks.form.starts")}
                value={form.start}
                onChange={(start) => patchForm({ start })}
                disabled={busy}
              />
            </Row>
          )}
          {form.repeat !== "hourly" && (
            <Row id={`${ids}-time`} label={t("scheduledTasks.form.time")}>
              <ClockPicker
                id={`${ids}-time`}
                label={t("scheduledTasks.form.time")}
                value={form.time}
                onChange={(time) => patchForm({ time })}
                disabled={busy}
              />
            </Row>
          )}
        </div>
        {form.repeat === "hourly" && !form.windowed && (
          <p className="-mt-2 px-1 text-ui-13 text-muted-foreground">
            {t("scheduledTasks.form.hourlyNote")}
          </p>
        )}
        {pickMonthDay && form.dayOfMonth > 28 && (
          <p className="-mt-2 px-1 text-ui-13 text-muted-foreground">
            {t("scheduledTasks.form.lastDayNote")}
          </p>
        )}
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
              // Computer use runs only with Full access, so turning it on sets that too.
              onCheckedChange={(computer) => {
                if (computer) {
                  accessBeforeComputer.current = tools.access === "full" ? null : tools.access;
                  patchTools({ computer, access: "full" });
                } else {
                  const previous = accessBeforeComputer.current;
                  accessBeforeComputer.current = null;
                  patchTools(previous ? { computer, access: previous } : { computer });
                }
                // It also switched Access to Full access; say so, and bring the warning into view.
                if (computer && tools.access !== "full") {
                  announce(`${t("scheduledTasks.form.computerUseNeedsFull")} ${t("scheduledTasks.form.fullAccessWarning")}`);
                }
                if (computer) requestAnimationFrame(() => document.getElementById(`${ids}-access-note`)?.scrollIntoView({ behavior: scrollBehavior(), block: "nearest" }));
              }}
              // A task that already has it can still turn it off.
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
              // Next to the value it explains, so turning on computer use can't switch it out of sight.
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
                <SelectContent align="end">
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
                <SelectContent align="end">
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
                  // The picks come back when Only skills you pick is chosen again.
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
                <SelectContent align="end">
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
              {/* Seven and a half rows, so the cut row shows the list scrolls: in spacing units, so the cut holds at every UI scale; the inline padding keeps focus rings unclipped. */}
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
                    // Padding, not a gap: the space beside the box toggles it too.
                    className="min-w-0 flex-1 break-words py-1 ps-3 text-ui-15 text-foreground peer-enabled:cursor-pointer"
                  >
                    {skill.label}
                  </label>
                </div>
              ))}
              </div>
              {/* The picked skills stay listed, so say when none of the list matched. */}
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
              {/* Says why Create is off, in the neutral voice of a hint; only when there is something to pick. */}
              {!chosenSkills.length && skillOptions.length > 0 && (
                <p id={`${ids}-skills-note`} className="pt-2 text-ui-13 leading-snug text-muted-foreground"><bdi>{t("scheduledTasks.form.skillsPickOne")}</bdi></p>
              )}
            </div>
          )}
          {/* With no server to pick, a plain row still says MCP tools exist and where to turn them on, like an unavailable computer use. */}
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
            // An out-of-range limit holds the section open, so the toggle can't seem to do nothing.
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
              icon={ChevronDownStandardIcon}
              strokeWidth={2}
              className={cn("size-4 transition-transform motion-reduce:transition-none", advancedOpen && "rotate-180")}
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
              {form.repeat !== "once" && (
                <Row id={`${ids}-ends`} label={t("scheduledTasks.form.ends")}>
                  <span className="flex flex-wrap items-center justify-end">
                    {form.until !== "" && (
                      <DateField
                        label={t("scheduledTasks.form.endsOn")}
                        value={form.until}
                        min={zoneDateKey(now, timezone)}
                        onChange={(until) => patchForm({ until })}
                        disabled={busy}
                        className="mr-0"
                      />
                    )}
                    <Select
                      value={form.until === "" ? "never" : "on"}
                      onValueChange={(value) => patchForm({ until: value === "never" ? "" : nextMonthDateKey(now, timezone) })}
                      disabled={busy}
                    >
                      <SelectTrigger id={`${ids}-ends`} className={BARE_SELECT}>
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent align="end">
                        <SelectItem value="never">{t("scheduledTasks.form.endsNever")}</SelectItem>
                        <SelectItem value="on">{t("scheduledTasks.form.endsOn")}</SelectItem>
                      </SelectContent>
                    </Select>
                  </span>
                </Row>
              )}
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
                  <SelectContent align="end">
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
