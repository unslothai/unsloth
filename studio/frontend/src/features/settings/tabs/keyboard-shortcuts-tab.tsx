// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
import { useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { TrashIcon } from "@/lib/hugeicons-derived";
import {
  createHaystackCache,
  haystackHasTerms,
  searchTerms,
} from "@/lib/search-match";
import { cn } from "@/lib/utils";
import {
  Edit03Icon,
  EnergyRectangleIcon,
  PlusSignIcon,
  Search01Icon,
  UndoIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  memo,
  type ReactNode,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  SHORTCUT_DEFS,
  SHORTCUT_DEF_BY_ID,
  SHORTCUT_GROUPS,
  SHORTCUT_SLOTS,
  type ShortcutBinding,
  type ShortcutDef,
  type ShortcutGroupId,
  type ShortcutId,
  type ShortcutSlot,
  bindingFromEvent,
  bindingMatchesQuery,
  formatBindingLabel,
  formatBindingValue,
  isAcceptableBinding,
  isBrowserReservedBinding,
  isBrowserUnreachableBinding,
  isMacPlatform,
  keystrokeMatchesBinding,
  parseBinding,
  unrecordableModifier,
} from "../lib/keyboard-shortcuts";
import { SettingsResetButton } from "../components/settings-reset-button";
import {
  assignedBinding,
  findConflicts,
  isShortcutEnabled,
  resolveBinding,
  shortcutOwningBinding,
  useKeyboardShortcutsStore,
} from "../stores/keyboard-shortcuts-store";

/** Which row and which of its two chords the recorder is listening for. */
interface RecordingTarget {
  id: ShortcutId;
  slot: ShortcutSlot;
}

const ICON_BUTTON =
  "inline-flex size-[calc(32px*var(--ui-space-scale,1))] shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring";

function IconButton({
  icon,
  label,
  onClick,
  className,
}: {
  icon: typeof Edit03Icon;
  label: string;
  onClick: () => void;
  className?: string;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={onClick}
          className={cn(ICON_BUTTON, className)}
        >
          <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
        </button>
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

function Chord({ label, note }: { label: string; note?: string }) {
  const cap = (
    <span className="inline-flex h-[calc(30px*var(--ui-space-scale,1))] shrink-0 items-center rounded-full bg-muted px-[calc(11px*var(--ui-space-scale,1))] text-ui-13 font-medium tabular-nums text-muted-foreground">
      {label}
    </span>
  );
  if (!note) return cap;
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>{cap}</TooltipTrigger>
      <TooltipContent className="max-w-[calc(260px*var(--ui-space-scale,1))] leading-snug">
        {note}
      </TooltipContent>
    </Tooltip>
  );
}

function useShortcutEditor() {
  const t = useT();
  const overrides = useKeyboardShortcutsStore((s) => s.overrides);
  const setBinding = useKeyboardShortcutsStore((s) => s.setBinding);
  const setEnabled = useKeyboardShortcutsStore((s) => s.setEnabled);
  const clearBinding = useKeyboardShortcutsStore((s) => s.clearBinding);
  const resetAction = useKeyboardShortcutsStore((s) => s.resetAction);
  const resetAll = useKeyboardShortcutsStore((s) => s.resetAll);

  const [recording, setRecording] = useState<RecordingTarget | null>(null);
  const [recordingError, setRecordingError] = useState<string | null>(null);
  const [justRecorded, setJustRecorded] = useState<RecordingTarget | null>(
    null,
  );
  const sendShortcut = useChatPreferencesStore((s) => s.sendShortcut);
  const setSendShortcut = useChatPreferencesStore((s) => s.setSendShortcut);
  const mac = isMacPlatform();
  const conflicts = useMemo(() => findConflicts(overrides), [overrides]);

  const stopRecording = useCallback(() => {
    setRecording(null);
    setRecordingError(null);
  }, []);

  useEffect(() => {
    if (!recording) return;
    const def = SHORTCUT_DEFS.find((entry) => entry.id === recording.id);
    const onKeyDown = (event: KeyboardEvent) => {
      // Bare Tab is the way out where Escape records; not prevented, so the box's blur ends recording.
      if (
        event.code === "Tab" &&
        !event.metaKey &&
        !event.ctrlKey &&
        !event.altKey
      ) {
        setRecording(null);
        setRecordingError(null);
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      // A row that takes bare keys ships Escape as its chord, so there Escape records instead.
      if (
        event.code === "Escape" &&
        !event.metaKey &&
        !event.ctrlKey &&
        !event.altKey &&
        !event.shiftKey &&
        !def?.allowBareKey
      ) {
        setRecording(null);
        setRecordingError(null);
        return;
      }
      const binding = bindingFromEvent(event);
      if (!binding) {
        const refused = unrecordableModifier(event);
        if (refused) {
          setRecordingError(
            t(
              refused === "meta"
                ? "settings.keyboardShortcuts.metaUnsupported"
                : "settings.keyboardShortcuts.altGraphUnsupported",
            ),
          );
        }
        return;
      }
      const bare =
        !binding.mod && !binding.ctrl && !binding.alt && !binding.shift;
      if (bare && (binding.code === "Backspace" || binding.code === "Delete")) {
        clearBinding(recording.id, recording.slot);
        setJustRecorded(null);
        setRecording(null);
        setRecordingError(null);
        return;
      }
      if (!isAcceptableBinding(binding, def?.allowBareKey)) {
        setRecordingError(t("settings.keyboardShortcuts.needsModifier"));
        return;
      }
      setBinding(recording.id, recording.slot, formatBindingValue(binding));
      setJustRecorded(recording);
      setRecording(null);
      setRecordingError(null);
    };
    window.addEventListener("keydown", onKeyDown, { capture: true });
    return () =>
      window.removeEventListener("keydown", onKeyDown, { capture: true });
  }, [recording, setBinding, clearBinding, t]);

  const rowProps = {
    t, mac, overrides, conflicts, setEnabled, clearBinding, resetAction,
    sendShortcut, setSendShortcut, setRecording, setRecordingError,
    setJustRecorded, stopRecording,
  };

  return { rowProps, recording, recordingError, justRecorded, resetAll };
}

type ShortcutRowProps = ReturnType<typeof useShortcutEditor>["rowProps"] & {
  def: ShortcutDef;
  recording: RecordingTarget | null;
  recordingError: string | null;
  justRecorded: RecordingTarget | null;
};

const ShortcutRow = memo(function ShortcutRow({
  def, t, mac, overrides, conflicts, setEnabled, clearBinding, resetAction,
  sendShortcut, setSendShortcut, setRecording, setRecordingError, setJustRecorded,
  stopRecording, recording, recordingError, justRecorded,
}: ShortcutRowProps) {
  const startRecording = (def: ShortcutDef, slot: ShortcutSlot) => {
    setRecordingError(null);
    setJustRecorded(null);
    setRecording({ id: def.id, slot });
  };

  const removeShortcut = (id: ShortcutId) => {
    if (recording?.id === id) stopRecording();
    setJustRecorded(null);
    for (const slot of SHORTCUT_SLOTS) clearBinding(id, slot);
    setEnabled(id, true);
  };

  const addShortcut = (def: ShortcutDef, slot: ShortcutSlot) => {
    // A row switched off by the old per-row switch would bring its other chord back on record.
    if (!isShortcutEnabled(overrides, def.id)) {
      for (const other of SHORTCUT_SLOTS) clearBinding(def.id, other);
      setEnabled(def.id, true);
    }
    startRecording(def, slot);
  };

  const modLabel = mac ? "⌘" : "Ctrl";

  const conflictingLabels = (id: ShortcutId): string => {
    const values = new Set(
      SHORTCUT_SLOTS.map((slot) => resolveBinding(overrides, id, slot)).filter(
        (value): value is string => value !== null,
      ),
    );
    return SHORTCUT_DEFS.filter(
      (other) =>
        other.id !== id &&
        SHORTCUT_SLOTS.some((slot) => {
          const value = resolveBinding(overrides, other.id, slot);
          return value !== null && values.has(value);
        }),
    )
      .map((other) => t(other.labelKey))
      .join(", ");
  };

  const renderRecorder = (label: string): ReactNode => (
    <div className="flex items-center gap-3">
      <input
        readOnly={true}
        // biome-ignore lint/a11y/noAutofocus: the box exists only once the user picked this chord.
        autoFocus={true}
        onBlur={stopRecording}
        placeholder={t("settings.keyboardShortcuts.recording")}
        aria-label={`${t("settings.keyboardShortcuts.edit")}: ${label}`}
        className="h-[calc(36px*var(--ui-space-scale,1))] w-[calc(13rem*var(--ui-space-scale,1))] min-w-0 rounded-xl border border-control-accent bg-background px-3 text-ui-13p5 text-foreground caret-transparent outline-none placeholder:text-foreground"
      />
      <button
        type="button"
        // Keeps focus in the box until the click lands, so blur does not unmount this button first.
        onMouseDown={(event) => event.preventDefault()}
        onClick={stopRecording}
        className="shrink-0 rounded-md px-1 text-ui-13p5 text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        {t("common.cancel")}
      </button>
    </div>
  );

  const renderSendRow = (def: ShortcutDef) => {
    const label = t(def.labelKey);
    // Dropdown-only, but a chord saved before that still fires, so it stays editable and removable.
    const legacySlots = SHORTCUT_SLOTS.filter(
      (slot) =>
        (recording?.id === def.id && recording.slot === slot) ||
        resolveBinding(overrides, def.id, slot),
    );
    return (
      <div
        key={def.id}
        data-settings-label={label}
        className="flex items-center gap-6 py-4"
      >
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <span className="text-ui-14 font-medium text-foreground">
            {label}
          </span>
          <span className="text-ui-13 leading-snug text-muted-foreground">
            {sendShortcut === "mod-enter-multiline"
              ? t("settings.keyboardShortcuts.sendMultilineDescription", {
                  mod: mac ? "⌘⏎" : "Ctrl+Enter",
                })
              : t(
                  sendShortcut === "mod-enter"
                    ? "composerSettings.sendAlwaysDescription"
                    : "composerSettings.sendEnterDescription",
                  { mod: modLabel },
                )}
          </span>
        </div>
        {legacySlots.length > 0 ? (
          <div className="flex shrink-0 items-center gap-1.5">
            {legacySlots.map((slot) => {
              if (recording?.id === def.id && recording.slot === slot) {
                return <div key={slot}>{renderRecorder(label)}</div>;
              }
              const parsed = parseBinding(resolveBinding(overrides, def.id, slot));
              return (
                <div key={slot} className="flex items-center gap-1.5">
                  <Chord label={parsed ? formatBindingLabel(parsed, mac) : ""} />
                  <IconButton
                    icon={Edit03Icon}
                    label={`${t("settings.keyboardShortcuts.edit")}: ${label}`}
                    onClick={() => startRecording(def, slot)}
                  />
                </div>
              );
            })}
            {recording?.id === def.id ? null : (
              <IconButton
                icon={TrashIcon}
                label={`${t("settings.keyboardShortcuts.remove")}: ${label}`}
                onClick={() => removeShortcut(def.id)}
              />
            )}
          </div>
        ) : null}
        <Select
          value={sendShortcut}
          onValueChange={(value) =>
            setSendShortcut(
              value === "mod-enter" || value === "mod-enter-multiline"
                ? value
                : "enter",
            )
          }
        >
          <SelectTrigger
            className="w-auto max-w-72"
            aria-label={t("composerSettings.sendShortcut")}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="end">
            <SelectItem value="enter">Enter</SelectItem>
            <SelectItem value="mod-enter-multiline">
              {t("composerSettings.sendMultiline", { mod: modLabel })}
            </SelectItem>
            <SelectItem value="mod-enter">
              {t("composerSettings.sendAlways", { mod: modLabel })}
            </SelectItem>
          </SelectContent>
        </Select>
      </div>
    );
  };

  const renderRow = () => {
    if (def.id === "sendMessage") return renderSendRow(def);
    const label = t(def.labelKey);
    const isRecording = recording?.id === def.id;
    const conflicted = conflicts.has(def.id) && !isRecording;
    const shadowed =
      conflicted &&
      SHORTCUT_SLOTS.every((slot) => {
        const value = resolveBinding(overrides, def.id, slot);
        return !value || shortcutOwningBinding(overrides, value) !== def.id;
      });
    const clashesWith = conflicted ? conflictingLabels(def.id) : "";
    const inForce = SHORTCUT_SLOTS.map((slot) =>
      resolveBinding(overrides, def.id, slot),
    );
    const desktopOnly = isTauri
      ? ""
      : inForce
          .filter((value) => isBrowserUnreachableBinding(value, mac))
          .map((value) => {
            const parsed = parseBinding(value);
            return parsed ? formatBindingLabel(parsed, mac) : "";
          })
          .join(", ");
    const recordedValue =
      justRecorded?.id === def.id && !isRecording
        ? resolveBinding(overrides, def.id, justRecorded.slot)
        : null;
    const recordedReserved =
      !isTauri &&
      isBrowserReservedBinding(recordedValue, mac) &&
      !isBrowserUnreachableBinding(recordedValue, mac);

    const recordingSlot = isRecording ? recording.slot : null;
    const shownSlots = SHORTCUT_SLOTS.filter(
      (slot) =>
        slot === recordingSlot || resolveBinding(overrides, def.id, slot),
    );
    const freeSlot = SHORTCUT_SLOTS.find((slot) => !shownSlots.includes(slot));
    const hasChord = inForce.some(Boolean);

    const description = t(def.descriptionKey);
    const note: ReactNode = isRecording ? (
      recordingError ? (
        <span className="text-destructive">{recordingError}</span>
      ) : null
    ) : conflicted ? (
      <span className="text-amber-600 dark:text-amber-500">
        {shadowed
          ? t("settings.keyboardShortcuts.conflictShadowed")
          : t("settings.keyboardShortcuts.conflict")}
        {clashesWith ? `: ${clashesWith}` : null}
      </span>
    ) : recordedReserved ? (
      t("settings.keyboardShortcuts.browserReserved")
    ) : desktopOnly ? (
      `${desktopOnly}: ${t("settings.keyboardShortcuts.desktopOnly")}`
    ) : null;

    const lines: ReactNode[] = [];
    if (def.id === "clearChatSelection") {
      lines.push(<Chord key="builtin" label="Esc" />);
    }
    for (const slot of shownSlots) {
      if (slot === recordingSlot) {
        lines.push(<div key={slot}>{renderRecorder(label)}</div>);
        continue;
      }
      const value = resolveBinding(overrides, def.id, slot);
      const parsed = parseBinding(value);
      lines.push(
        <div key={slot} className="flex items-center gap-1.5">
          <Chord
            label={parsed ? formatBindingLabel(parsed, mac) : ""}
            note={
              !isTauri && isBrowserReservedBinding(value, mac)
                ? t("settings.keyboardShortcuts.browserReserved")
                : undefined
            }
          />
          <IconButton
            icon={Edit03Icon}
            label={`${t("settings.keyboardShortcuts.edit")}: ${label}`}
            onClick={() => startRecording(def, slot)}
          />
        </div>,
      );
    }
    if (freeSlot && !isRecording) {
      const plus = (
        <IconButton
          key="add"
          icon={PlusSignIcon}
          label={`${t("settings.keyboardShortcuts.addShortcut")}: ${label}`}
          onClick={() => addShortcut(def, freeSlot)}
          className={
            lines.length > 0
              ? "opacity-0 focus-visible:opacity-100 group-hover/row:opacity-100"
              : undefined
          }
        />
      );
      const last = lines.length - 1;
      if (last >= 0) {
        lines[last] = (
          <div key="last" className="flex items-center gap-1.5">
            {lines[last]}
            {plus}
          </div>
        );
      } else {
        lines.push(plus);
      }
    }

    return (
      <div
        key={def.id}
        data-settings-label={label}
        className="group/row flex items-center gap-6 py-4"
      >
        <div className="flex min-w-0 flex-1 basis-0 flex-col gap-1">
          <span className="text-ui-14 font-medium text-foreground">
            {label}
          </span>
          <span className="text-ui-13 leading-snug text-muted-foreground">
            {description}
          </span>
          {note ? (
            <span className="text-xs leading-snug text-muted-foreground">
              {note}
            </span>
          ) : null}
        </div>
        <div className="flex min-w-0 flex-1 basis-0 items-center gap-2">
          <div className="flex min-w-0 flex-1 flex-col items-start gap-2">
            {lines}
          </div>
          {Object.hasOwn(overrides, def.id) && !isRecording ? (
            <IconButton
              icon={UndoIcon}
              label={`${t("settings.keyboardShortcuts.reset")}: ${label}`}
              onClick={() => {
                setJustRecorded(null);
                resetAction(def.id);
              }}
              className="opacity-0 focus-visible:opacity-100 group-hover/row:opacity-100"
            />
          ) : null}
          {hasChord ? (
            <IconButton
              icon={TrashIcon}
              label={`${t("settings.keyboardShortcuts.remove")}: ${label}`}
              onClick={() => removeShortcut(def.id)}
            />
          ) : (
            <span aria-hidden={true} className={cn(ICON_BUTTON, "invisible")} />
          )}
        </div>
      </div>
    );
  };

  return renderRow();
});

export function KeyboardShortcutsTab() {
  const { rowProps, recording, recordingError, justRecorded, resetAll } =
    useShortcutEditor();
  const {
    t, mac, overrides, sendShortcut, setSendShortcut, setJustRecorded, stopRecording,
  } = rowProps;
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<ShortcutGroupId | "all">("all");

  const [byKeystroke, setByKeystroke] = useState(false);
  const [keystroke, setKeystroke] = useState<ShortcutBinding | null>(null);
  const searchRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!byKeystroke || recording) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (document.activeElement !== searchRef.current) return;

      const binding = bindingFromEvent(event);
      if (!binding) return;
      const bare = !binding.mod && !binding.ctrl && !binding.alt;
      // Tab still moves focus, or the keyboard would be trapped here.
      if (binding.code === "Tab" && bare) return;
      event.preventDefault();
      event.stopPropagation();
      // Escape clears the chord, then the mode, never the dialog; decline's bare Escape is found by name.
      if (binding.code === "Escape" && bare && !binding.shift) {
        if (keystroke) setKeystroke(null);
        else setByKeystroke(false);
        return;
      }
      setKeystroke(binding);
    };
    window.addEventListener("keydown", onKeyDown, { capture: true });
    return () =>
      window.removeEventListener("keydown", onKeyDown, { capture: true });
  }, [byKeystroke, recording, keystroke]);

  const toggleByKeystroke = () => {
    setByKeystroke((on) => !on);
    setQuery("");
    setKeystroke(null);
    searchRef.current?.focus();
  };

  const haystackFor = useMemo(
    () => createHaystackCache<ShortcutDef>((def) => [
      t(def.labelKey),
      t(def.descriptionKey),
    ]),
    [t],
  );
  const matches = useMemo(() => {
    if (byKeystroke) {
      if (!keystroke) return null;
      return new Set(
        SHORTCUT_DEFS.filter((def) =>
          SHORTCUT_SLOTS.some((slot) => {
            const parsed = parseBinding(assignedBinding(overrides, def.id, slot));
            return parsed ? keystrokeMatchesBinding(keystroke, parsed) : false;
          }),
        ).map((def) => def.id),
      );
    }
    const q = query.trim().toLowerCase();
    if (!q) return null;
    const terms = searchTerms(q);
    return new Set(
      SHORTCUT_DEFS.filter((def) => {
        if (haystackHasTerms(haystackFor(def), terms)) return true;
        return SHORTCUT_SLOTS.some((slot) => {
          const parsed = parseBinding(assignedBinding(overrides, def.id, slot));
          return parsed ? bindingMatchesQuery(parsed, q, mac) : false;
        });
      }).map((def) => def.id),
    );
  }, [query, haystackFor, overrides, mac, byKeystroke, keystroke]);

  const visibleGroups = SHORTCUT_GROUPS.filter(
    (group) => category === "all" || group.id === category,
  )
    .map((group) => ({
      group,
      defs: group.ids
        .map((id) => SHORTCUT_DEF_BY_ID[id])
        .filter(
          (def) =>
            (!matches || matches.has(def.id)) && !(isTauri && def.webOnly),
        ),
    }))
    .filter(({ defs }) => defs.length > 0);

  const pristine =
    Object.keys(overrides).length === 0 && sendShortcut === "enter";

  const categories: { id: ShortcutGroupId | "all"; label: string }[] = [
    { id: "all", label: t("settings.keyboardShortcuts.all") },
    ...SHORTCUT_GROUPS.map((group) => ({
      id: group.id,
      label: t(group.labelKey),
    })),
  ];

  return (
    <div className="settings-page">
      <header className="flex items-start justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1.5">
          <h1
            data-settings-label={t("settings.keyboardShortcuts.title")}
            className="text-2xl font-semibold font-heading"
          >
            {t("settings.keyboardShortcuts.title")}
          </h1>
          <p className="text-ui-14 text-muted-foreground">
            {t("settings.keyboardShortcuts.intro")}
          </p>
        </div>
        <SettingsResetButton
          pristine={pristine}
          label={t("settings.keyboardShortcuts.resetAll")}
          onReset={() => {
            stopRecording();
            setJustRecorded(null);
            resetAll();
            setSendShortcut("enter");
          }}
        />
      </header>

      <div className="flex flex-col gap-4">
        <div className="relative">
          <HugeiconsIcon
            icon={Search01Icon}
            strokeWidth={2}
            className="pointer-events-none absolute left-4 top-1/2 size-4 -translate-y-1/2 text-muted-foreground"
          />
          <Input
            ref={searchRef}
            value={
              byKeystroke
                ? keystroke
                  ? formatBindingLabel(keystroke, mac)
                  : ""
                : query
            }
            onChange={(e) => setQuery(e.target.value)}
            readOnly={byKeystroke}
            placeholder={t(
              byKeystroke
                ? "settings.keyboardShortcuts.keystrokePlaceholder"
                : "settings.keyboardShortcuts.searchPlaceholder",
            )}
            className={cn(
              "h-11 rounded-full bg-muted/50 pl-11 pr-12 text-ui-14",
              byKeystroke && "font-medium tabular-nums",
            )}
            aria-label={t(
              byKeystroke
                ? "settings.keyboardShortcuts.keystrokePlaceholder"
                : "settings.keyboardShortcuts.searchPlaceholder",
            )}
          />
          <Tooltip>
            <TooltipTrigger asChild={true}>
              <button
                type="button"
                aria-pressed={byKeystroke}
                aria-label={t(
                  byKeystroke
                    ? "settings.keyboardShortcuts.searchByName"
                    : "settings.keyboardShortcuts.searchByKeystrokes",
                )}
                onClick={toggleByKeystroke}
                className={cn(
                  "absolute right-2 top-1/2 inline-flex size-8 -translate-y-1/2 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                  byKeystroke && "bg-muted text-foreground",
                )}
              >
                <HugeiconsIcon
                  icon={EnergyRectangleIcon}
                  strokeWidth={1.75}
                  className="size-4"
                />
              </button>
            </TooltipTrigger>
            <TooltipContent>
              {t(
                byKeystroke
                  ? "settings.keyboardShortcuts.searchByName"
                  : "settings.keyboardShortcuts.searchByKeystrokes",
              )}
            </TooltipContent>
          </Tooltip>
        </div>

        <div className="flex flex-wrap gap-2">
          {categories.map(({ id, label }) => {
            const selected = category === id;
            return (
              <button
                key={id}
                type="button"
                data-shortcut-category={id}
                aria-pressed={selected}
                onClick={() => setCategory(id)}
                className={cn(
                  "inline-flex h-[calc(34px*var(--ui-space-scale,1))] items-center rounded-full border px-4 text-ui-13p5 font-medium transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                  selected
                    ? "border-transparent bg-foreground text-background"
                    : "border-border text-foreground hover:bg-accent",
                )}
              >
                {label}
              </button>
            );
          })}
        </div>
      </div>

      {visibleGroups.length === 0 ? (
        <p className="text-sm text-muted-foreground">
          {t("settings.keyboardShortcuts.noResults")}
        </p>
      ) : null}

      {visibleGroups.map(({ group, defs }) => (
        <section
          key={group.id}
          data-settings-label={t(group.labelKey)}
          className="flex flex-col"
        >
          <h2 className="border-b border-border/60 pb-4 text-ui-17 font-medium text-foreground">
            {t(group.labelKey)}
          </h2>
          <div className="divide-y divide-border/60">
            {defs.map((def) => (
              <ShortcutRow
                key={def.id}
                {...rowProps}
                def={def}
                recording={recording?.id === def.id ? recording : null}
                recordingError={recording?.id === def.id ? recordingError : null}
                justRecorded={justRecorded?.id === def.id ? justRecorded : null}
              />
            ))}
          </div>
        </section>
      ))}

    </div>
  );
}
