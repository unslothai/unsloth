// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedPill } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { useIsAccountOwner } from "@/features/auth";
import {
  FullAccessConfirmDialog,
  SandboxSetupDialog,
  type SandboxSetupJob,
  type SandboxSetupOperation,
  forgetSandboxCapability,
  loadSandboxSetup,
  pickSandboxLevel,
  SANDBOX_DOCS_URL,
  sandboxSwitchState,
  startSandboxSetup,
  useActivePermissionMode,
  useChatRuntimeStore,
  usePermissionModeChoice,
  useSandboxCapability,
} from "@/features/chat";
import { FolderBrowser } from "@/features/model-picker";
import { type TranslationKey, useT } from "@/i18n";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { FolderAddIcon } from "@/lib/folder-icons";
import { ShieldIcon } from "@/lib/shield-cog-icon";
import { cn } from "@/lib/utils";
import { ArrowUpRight01Icon, Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useCallback, useEffect, useId, useRef, useState } from "react";
import { toast } from "sonner";
import {
  type HostPrepJob,
  type SandboxFileSizeStatus,
  type SandboxMemoryStatus,
  type SandboxSettingsUpdate,
  type SandboxStatus,
  type SandboxToolStatus,
  loadHostPreparation,
  loadSandboxStatus,
  startHostPreparation,
  updateSandboxSettings,
} from "../api/sandbox-isolation";
import { isSettingsRouteAbsent } from "../api/settings-route-absent";
import {
  addAllowedCommand,
  loadCommandAllowlist,
  removeAllowedCommand,
} from "../api/terminal-command-allowlist";
import {
  appendTrustedFolder,
  loadTrustedToolFolders,
  parseTrustedFolders,
  updateTrustedToolFolders,
} from "../api/trusted-tool-folders";
import { ModelChecksSection } from "../components/model-checks-section";
import { NetworkFirewallSection } from "../components/network-firewall-section";
import { SettingsRow } from "../components/settings-row";
import { SettingsSection } from "../components/settings-section";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";
import {
  HOST_PREP_POLL_MS,
  type HostPrepStatus,
  isOlderJob,
  jobOutputLines,
  jobResult,
  setupRowView,
  shouldPollJob,
  toolRowView,
  toolRowsQuiet,
  windowsView,
} from "./sandbox-tab-state";

const PREP_STATUS_KEYS: Record<HostPrepStatus, TranslationKey | null> = {
  runtimeMissing: null,
  off: null,
  prepared: "settings.sandbox.prepPrepared",
  needsPreparing: "settings.sandbox.prepNeeds",
  needsPreparingAgain: "settings.sandbox.prepNeedsAgain",
  unknown: "settings.sandbox.prepUnknown",
};

const NOTE_CLASS =
  "max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs";

function ToolRow({
  label,
  tool,
  shell,
  quiet = false,
  withRemediation = true,
}: {
  label: string;
  tool: SandboxToolStatus;
  shell?: SandboxStatus["terminalShell"];
  quiet?: boolean;
  /** Off on Windows: the generic MXC remediation repeats the Windows section. */
  withRemediation?: boolean;
}) {
  const t = useT();
  const view = toolRowView(tool, shell ?? null);
  const reason = view.reason || t("settings.sandbox.noReason");
  const description = quiet && !view.isolated ? undefined : view.isolated ? (
    view.runsInCmd ? (
      t("settings.sandbox.runsInCmd")
    ) : undefined
  ) : withRemediation && view.remediation ? (
    <>
      <span className="block">{reason}</span>
      <span className="mt-1 block">{view.remediation}</span>
    </>
  ) : (
    reason
  );
  return (
    <SettingsRow label={label} description={description}>
      <SandboxStatus>
        {view.isolated ? <HugeiconsIcon icon={ShieldIcon} strokeWidth={1.75} /> : null}
        {view.isolated
          ? t("settings.sandbox.osIsolation", { backend: view.backendLabel })
          : t("settings.sandbox.softwareSafeguards")}
      </SandboxStatus>
    </SettingsRow>
  );
}

// A read-only value, not a control: plain text, so it is not mistaken for a button.
function SandboxStatus({ children }: { children: ReactNode }) {
  return (
    <span className="inline-flex shrink-0 items-center gap-1.5 text-sm text-muted-foreground [&>svg]:size-3.5">
      {children}
    </span>
  );
}

function MemoryLimitRow({
  memory,
  saving,
  error,
  onSave,
  onAuto,
}: {
  memory: SandboxMemoryStatus;
  saving: boolean;
  error: string | null;
  onSave: (memoryLimitGb: number) => void;
  onAuto: () => void;
}) {
  const t = useT();
  const locked = memory.lockedByEnvironment;
  const canAuto = memory.auto !== null && !locked;
  const [auto, setAuto] = useState(memory.auto === true && !locked);
  const shown = locked ? memory.limitGb : memory.savedGb;
  const [draft, setDraft] = useState(shown === null ? "" : String(shown));
  const [invalid, setInvalid] = useState(false);
  const submit = () => {
    const value = Number(draft.trim());
    if (
      !Number.isInteger(value) ||
      value < memory.minGb ||
      value > memory.maxGb
    ) {
      setInvalid(true);
      return;
    }
    setInvalid(false);
    if (memory.auto || value !== memory.savedGb) onSave(value);
  };
  const toggleAuto = (on: boolean) => {
    setInvalid(false);
    if (on && !memory.auto) {
      // The switch turns on once the save lands, so a failed save leaves it off.
      onAuto();
      return;
    }
    setAuto(on);
  };
  const note = locked
    ? t("settings.sandbox.memoryLocked")
    : invalid
      ? t("settings.sandbox.memoryInvalid", {
          min: String(memory.minGb),
          max: String(memory.maxGb),
        })
      : error;
  return (
    <SettingsRow
      label={t("settings.sandbox.memoryLabel")}
      description={t("settings.sandbox.memoryDescription", {
        defaultSize: String(memory.defaultGb),
      })}
      below={
        note ? (
          <span
            className={cn(
              NOTE_CLASS,
              locked ? "text-muted-foreground" : "text-destructive",
            )}
          >
            {note}
          </span>
        ) : null
      }
    >
      <div className="flex items-center gap-3">
        {canAuto ? (
          <label className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
            <Switch
              aria-label={t("settings.sandbox.memoryAuto")}
              checked={auto}
              disabled={saving}
              onCheckedChange={toggleAuto}
            />
            {t("settings.sandbox.memoryAuto")}
          </label>
        ) : null}
        <div className="flex items-center gap-1.5">
          <Input
            type="number"
            min={memory.minGb}
            max={memory.maxGb}
            step={1}
            value={auto ? String(memory.defaultGb) : draft}
            disabled={locked || auto}
            aria-label={t("settings.sandbox.memoryLabel")}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") submit();
            }}
            className="h-control w-24"
          />
          <span className="text-xs font-medium text-muted-foreground">
            GB
          </span>
        </div>
        {locked || auto ? null : (
          <Button
            variant="outline"
            size="sm"
            disabled={saving}
            onClick={submit}
          >
            {saving ? t("common.saving") : t("common.save")}
          </Button>
        )}
      </div>
    </SettingsRow>
  );
}

function FileSizeLimitRow({
  fileSize,
  saving,
  error,
  onSave,
}: {
  fileSize: SandboxFileSizeStatus;
  saving: boolean;
  error: string | null;
  onSave: (fileSizeLimitMb: number) => void;
}) {
  const t = useT();
  const locked = fileSize.lockedByEnvironment;
  const [draft, setDraft] = useState(
    String(locked ? fileSize.limitMb : fileSize.savedMb),
  );
  const [invalid, setInvalid] = useState(false);
  const submit = () => {
    const value = Number(draft.trim());
    if (
      !Number.isInteger(value) ||
      value < fileSize.minMb ||
      value > fileSize.maxMb
    ) {
      setInvalid(true);
      return;
    }
    setInvalid(false);
    if (value !== fileSize.savedMb) onSave(value);
  };
  const note = locked
    ? t("settings.sandbox.fileSizeLocked")
    : invalid
      ? t("settings.sandbox.memoryInvalid", {
          min: String(fileSize.minMb),
          max: String(fileSize.maxMb),
        })
      : error;
  return (
    <SettingsRow
      label={t("settings.sandbox.fileSizeLabel")}
      description={t("settings.sandbox.fileSizeDescription", {
        defaultSize: String(fileSize.defaultMb),
      })}
      below={
        note ? (
          <span
            className={cn(
              NOTE_CLASS,
              locked ? "text-muted-foreground" : "text-destructive",
            )}
          >
            {note}
          </span>
        ) : null
      }
    >
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-1.5">
          <Input
            type="number"
            min={fileSize.minMb}
            max={fileSize.maxMb}
            step={1}
            value={draft}
            disabled={locked}
            aria-label={t("settings.sandbox.fileSizeLabel")}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") submit();
            }}
            className="h-control w-24"
          />
          <span className="text-xs font-medium text-muted-foreground">
            MB
          </span>
        </div>
        {locked ? null : (
          <Button
            variant="outline"
            size="sm"
            disabled={saving}
            onClick={submit}
          >
            {saving ? t("common.saving") : t("common.save")}
          </Button>
        )}
      </div>
    </SettingsRow>
  );
}

const SANDBOX_LEVEL_TEXT = {
  off: { name: "settings.sandbox.levelOff", detail: "settings.sandbox.levelFullAccessNote" },
  low: { name: "settings.sandbox.levelLow", detail: "settings.sandbox.levelLowDetail" },
  high: { name: "settings.sandbox.levelHigh", detail: "settings.sandbox.levelHighDetail" },
} as const satisfies Record<string, { name: TranslationKey; detail: TranslationKey }>;

/** "Name: detail", so the text clearly describes the selected option. */
function SelectedOptionDescription({ name, detail }: { name: string; detail: string }) {
  return (
    <>
      <span className="font-medium text-foreground">{name}:</span> {detail}
    </>
  );
}

// Drops the edge-to-edge glyph to the label's cap line.
const ROW_ICON_CLASS =
  "me-1.5 mt-[calc(0.2rem*var(--ui-font-scale,1))] size-[calc(22px*var(--ui-space-scale,1))]";

/** The user's own allowlist: terminal commands that skip the approval prompt in Ask and Auto modes.
 *  Installation-global and owner-managed, like the trusted folders further down. */
function CommandAllowlistSection() {
  const t = useT();
  const [commands, setCommands] = useState<string[] | null>(null);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  // The state flag flips only after a re-render; the ref makes the guard true within this tick.
  const savingRef = useRef(false);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  // useT is memoized per locale (useCallback), so the [t] dep below re-runs this on a language
  // change only — not on every render.
  useEffect(() => {
    let live = true;
    loadCommandAllowlist(t("settings.sandbox.commandListLoadError"))
      .then((entries) => {
        if (!live) return;
        setCommands(entries);
        setError(null);
      })
      .catch((loadError) => {
        // An older backend simply has no such route: the section stays hidden.
        if (!live || isSettingsRouteAbsent(loadError)) return;
        setError(loadError instanceof Error ? loadError.message : String(loadError));
      });
    return () => {
      live = false;
    };
  }, [t]);

  const mutate = (run: () => Promise<string[]>, clearDraftAfter = false) => {
    if (saving || savingRef.current) return;
    savingRef.current = true;
    setSaving(true);
    run()
      .then((entries) => {
        if (!mounted.current) return;
        setCommands(entries);
        // Only an add consumes the draft; a Remove must not wipe what is being typed.
        if (clearDraftAfter) setDraft("");
        setError(null);
      })
      .catch((saveError) => {
        if (!mounted.current) return;
        setError(saveError instanceof Error ? saveError.message : String(saveError));
      })
      .finally(() => {
        savingRef.current = false;
        if (mounted.current) setSaving(false);
      });
  };

  if (commands === null && error === null) return null;

  return (
    <SettingsSection title={t("settings.sandbox.commandListTitle")}>
      <SettingsRow
        label={t("settings.sandbox.commandListLabel")}
        description={t("settings.sandbox.commandListDescription")}
        className="pb-2"
      />
      <div className="flex flex-col gap-2 pb-3">
        {commands !== null && commands.length === 0 ? (
          <p className="text-xs text-muted-foreground" data-testid="command-list-empty">
            {t("settings.sandbox.commandListEmpty")}
          </p>
        ) : null}
        {commands !== null && commands.length > 0 ? (
          <div
            className="flex flex-col divide-y divide-border/60 rounded-2xl border border-border/80 px-4"
            data-testid="command-list"
          >
            {commands.map((command) => (
              <div
                key={command}
                className="flex items-center justify-between gap-4 py-2"
                data-settings-label={command}
              >
                <span className="min-w-0 truncate font-mono text-xs text-foreground">{command}</span>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  disabled={saving}
                  aria-label={t("settings.sandbox.commandListRemove", { command })}
                  onClick={() =>
                    mutate(() => removeAllowedCommand(command, t("settings.sandbox.commandListSaveError")))
                  }
                >
                  {t("settings.sandbox.commandListRemoveButton")}
                </Button>
              </div>
            ))}
          </div>
        ) : null}
        <div className="flex items-center gap-2">
          <Input
            value={draft}
            disabled={saving || commands === null}
            autoComplete="off"
            autoCapitalize="none"
            spellCheck={false}
            aria-label={t("settings.sandbox.commandListLabel")}
            placeholder={t("settings.sandbox.commandListPlaceholder")}
            onChange={(event) => {
              setDraft(event.target.value);
              if (error) setError(null);
            }}
            onKeyDown={(event) => {
              if (event.key !== "Enter") return;
              event.preventDefault();
              const command = draft.trim();
              if (!command) return;
              mutate(
                () => addAllowedCommand(command, t("settings.sandbox.commandListSaveError")),
                true,
              );
            }}
            className="font-mono text-xs"
            data-testid="command-list-input"
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={saving || commands === null || draft.trim().length === 0}
            onClick={() =>
              mutate(
                () => addAllowedCommand(draft.trim(), t("settings.sandbox.commandListSaveError")),
                true,
              )
            }
            data-testid="command-list-add"
          >
            {t("settings.sandbox.commandListAdd")}
          </Button>
        </div>
        {error ? (
          <p role="alert" className="break-words text-xs text-destructive" data-testid="command-list-error">
            {error}
          </p>
        ) : null}
      </div>
    </SettingsSection>
  );
}

/** Per account, so every account sees it; the OS sandbox sections below are the owner's. */
function PermissionsSection() {
  const t = useT();
  const permissionsRef = useRef<HTMLElement | null>(null);
  const choice = usePermissionModeChoice();
  const scrollTarget = useSettingsDialogStore((s) => s.scrollTarget);
  const consumeScrollTarget = useSettingsDialogStore((s) => s.consumeScrollTarget);

  useEffect(() => {
    if (scrollTarget !== "sandbox-permissions") return;
    const frame = window.requestAnimationFrame(() => {
      permissionsRef.current?.scrollIntoView({ block: "start", behavior: "smooth" });
      consumeScrollTarget("sandbox-permissions");
    });
    return () => window.cancelAnimationFrame(frame);
  }, [consumeScrollTarget, scrollTarget]);

  return (
    <SettingsSection
      ref={permissionsRef}
      title={t("settings.general.permissions.sectionTitle")}
    >
      {/* Exclusive: switching the active one off is a no-op. */}
      {choice.options.map((option) => (
        <SettingsRow
          key={option.value}
          icon={<option.icon className={cn(ROW_ICON_CLASS, option.value === "ask" && "scale-[0.94]")} strokeWidth={1.75} />}
          iconAlign="top"
          label={t(`settings.general.permissions.names.${option.value}`)}
          description={t(`settings.general.permissions.details.${option.value}`)}
        >
          <Switch
            aria-label={t(`settings.general.permissions.names.${option.value}`)}
            checked={choice.permissionMode === option.value}
            onCheckedChange={(on) => {
              if (on) choice.choose(option.value);
            }}
          />
        </SettingsRow>
      ))}
      <FullAccessConfirmDialog open={choice.confirmOpen} onOpenChange={choice.setConfirmOpen} />
    </SettingsSection>
  );
}

function SandboxLevelSection() {
  const t = useT();
  const activePermission = useActivePermissionMode();
  const sandboxLevel = useChatRuntimeStore((s) => s.sandboxLevel);
  const setSandboxLevel = useChatRuntimeStore((s) => s.setSandboxLevel);
  const capability = useSandboxCapability(sandboxLevel === "high");
  const { checked, disabled } = sandboxSwitchState(
    sandboxLevel,
    activePermission.value,
    capability,
  );
  const [setupOpen, setSetupOpen] = useState(false);
  const levelDescriptionId = useId();
  const pillId = useId();

  // Full access turns the sandbox off: show Disabled and lock Low and High.
  const activeLevel = disabled ? "off" : checked ? "high" : "low";
  const levels = disabled ? (["off", "low", "high"] as const) : (["low", "high"] as const);

  return (
    <SettingsSection
      title={t("settings.sandbox.levelLabel")}
    >
      <SettingsRow
        label={t("settings.sandbox.levelRowLabel")}
        description={
          <span id={levelDescriptionId}>
            <SelectedOptionDescription
              name={t(SANDBOX_LEVEL_TEXT[activeLevel].name)}
              detail={t(SANDBOX_LEVEL_TEXT[activeLevel].detail)}
            />
          </span>
        }
      >
        {/* Same toggle as Follow-up behavior. */}
        <div
          className="hub-tab-toggle inline-flex h-8 items-center rounded-full"
          role="group"
          aria-label={t("settings.sandbox.levelLabel")}
          aria-describedby={levelDescriptionId}
        >
          {levels.map((level) => {
            const selected = level === activeLevel;
            return (
              <button
                key={level}
                type="button"
                aria-pressed={selected}
                disabled={disabled && !selected}
                onClick={() => {
                  if (selected || level === "off") return;
                  void pickSandboxLevel(level, setSandboxLevel, () => setSetupOpen(true));
                }}
                className={cn(
                  "relative inline-flex h-8 cursor-pointer items-center rounded-full px-3.5 text-ui-12 font-medium transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50",
                  selected
                    ? "cursor-default text-foreground"
                    : "text-muted-foreground hover:text-foreground disabled:hover:text-muted-foreground",
                )}
              >
                {selected && <SegmentedPill group={`${pillId}-level`} />}
                {t(SANDBOX_LEVEL_TEXT[level].name)}
              </button>
            );
          })}
        </div>
      </SettingsRow>
      {/* Its own instance: the chat-page root dialog is not mounted on every page. */}
      <SandboxSetupDialog open={setupOpen} onOpenChange={setSetupOpen} />
    </SettingsSection>
  );
}

export function SandboxTab() {
  const t = useT();
  const isOwner = useIsAccountOwner();
  return (
    <div className="settings-page">
      <header className="flex min-w-0 flex-col gap-1">
        <div className="flex min-w-0 items-baseline gap-2">
          <h1
            data-settings-label={t("settings.sandbox.title")}
            className="text-xl font-semibold font-heading"
          >
            {t("settings.sandbox.title")}
          </h1>
          {/* title, not aria-label, so the accessible name stays the visible text. */}
          <a
            href={SANDBOX_DOCS_URL}
            target="_blank"
            rel="noreferrer"
            title={t("settings.sandbox.docsLabel")}
            className="inline-flex shrink-0 items-center gap-1 rounded-full px-1.5 py-0.5 text-ui-11 font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
          >
            {t("settings.sandbox.docs")}
            <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
          </a>
        </div>
        <p
          data-settings-label={t("settings.sandbox.description")}
          className="text-xs text-muted-foreground"
        >
          {t("settings.sandbox.description")}
        </p>
      </header>
      <PermissionsSection />
      <SandboxLevelSection />
      {/* The two "runs without asking" lists sit together: commands, then folders. */}
      {isOwner ? <CommandAllowlistSection /> : null}
      {isOwner ? <TrustedFoldersSection /> : null}
      {isOwner ? <NetworkFirewallSection /> : null}
      {isOwner ? <ModelChecksSection /> : null}
      {/* Not mounted for managed accounts, so none of the owner-only sandbox routes are called. */}
      {isOwner ? (
        <OsSandboxSections />
      ) : (
        <p className="text-xs text-muted-foreground">{t("settings.sandbox.managedNote")}</p>
      )}
    </div>
  );
}

function OsSandboxSections() {
  const t = useT();
  const sectionRef = useRef<HTMLElement | null>(null);
  const scrollTarget = useSettingsDialogStore((s) => s.scrollTarget);
  const consumeScrollTarget = useSettingsDialogStore((s) => s.consumeScrollTarget);
  const [status, setStatus] = useState<SandboxStatus | null>(null);
  const [job, setJob] = useState<HostPrepJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  // The limit rows share one save: a failed file size save shows under its own row only.
  const [lastSaveWasFileSize, setLastSaveWasFileSize] = useState(false);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [restored, setRestored] = useState<number | null>(null);
  const [absent, setAbsent] = useState(false);
  // Linux install and Windows runtime install use setupJob; the Windows prepare step keeps job.
  const [setupJob, setSetupJob] = useState<SandboxSetupJob | null>(null);
  const [setupError, setSetupError] = useState<string | null>(null);
  const mounted = useRef(true);
  // Bumped by every read and save so an older read cannot overwrite a newer answer.
  const statusGeneration = useRef(0);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  // Waits for the first status read: before it the section is too short to scroll to.
  const settled = status !== null || error !== null || absent;
  useEffect(() => {
    if (scrollTarget !== "sandbox-os" || !settled) return;
    const frame = window.requestAnimationFrame(() => {
      sectionRef.current?.scrollIntoView({ block: "start", behavior: "smooth" });
      consumeScrollTarget("sandbox-os");
    });
    return () => window.cancelAnimationFrame(frame);
  }, [consumeScrollTarget, scrollTarget, settled]);

  // Callers set `loading`: a synchronous setState from the mount effect would cascade a render.
  const refresh = useCallback(
    (force: boolean) => {
      const generation = ++statusGeneration.current;
      const current = () =>
        mounted.current && generation === statusGeneration.current;
      return loadSandboxStatus(force, t("settings.sandbox.loadError"))
        .then((loaded) => {
          if (!current()) return;
          setStatus(loaded);
          setError(null);
        })
        .catch((loadError) => {
          if (!current()) return;
          if (isSettingsRouteAbsent(loadError)) {
            setAbsent(true);
            return;
          }
          setError(
            loadError instanceof Error
              ? loadError.message
              : t("settings.sandbox.loadError"),
          );
        })
        .finally(() => {
          if (current()) setLoading(false);
        });
    },
    [t],
  );

  useEffect(() => {
    void refresh(false);
    // A job started elsewhere keeps reporting here.
    void loadHostPreparation(t("settings.sandbox.prepareError"))
      .then((current) => {
        if (!mounted.current || current.state === "idle") return;
        setJob((shown) => (isOlderJob(current, shown) ? shown : current));
      })
      .catch(() => undefined);
    void loadSandboxSetup(t("sandboxSetup.startError"))
      .then((current) => {
        if (!mounted.current || current.state === "idle") return;
        setSetupJob((shown) => (isOlderJob(current, shown) ? shown : current));
      })
      .catch(() => undefined);
  }, [refresh, t]);

  useEffect(() => {
    if (!shouldPollJob(setupJob)) return;
    const timer = window.setTimeout(() => {
      void loadSandboxSetup(t("sandboxSetup.startError"))
        .then((next) => {
          if (!mounted.current) return;
          setSetupJob(next);
          if (!shouldPollJob(next)) {
            forgetSandboxCapability();
            setLoading(true);
            void refresh(true);
          }
        })
        .catch((pollError) => {
          if (!mounted.current) return;
          setSetupError(
            pollError instanceof Error
              ? pollError.message
              : t("sandboxSetup.startError"),
          );
          setSetupJob(null);
        });
    }, HOST_PREP_POLL_MS);
    return () => window.clearTimeout(timer);
  }, [setupJob, refresh, t]);

  useEffect(() => {
    if (!shouldPollJob(job)) return;
    const timer = window.setTimeout(() => {
      void loadHostPreparation(t("settings.sandbox.prepareError"))
        .then((next) => {
          if (!shouldPollJob(next)) forgetSandboxCapability();
          if (!mounted.current) return;
          setJob(next);
          if (!shouldPollJob(next)) {
            setLoading(true);
            void refresh(true);
          }
        })
        .catch((pollError) => {
          if (!mounted.current) return;
          setActionError(
            pollError instanceof Error
              ? pollError.message
              : t("settings.sandbox.prepareError"),
          );
          setJob(null);
        });
    }, HOST_PREP_POLL_MS);
    return () => window.clearTimeout(timer);
  }, [job, refresh, t]);

  const save = async (update: SandboxSettingsUpdate) => {
    const generation = ++statusGeneration.current;
    setSaving(true);
    setActionError(null);
    setRestored(null);
    try {
      const next = await updateSandboxSettings(
        update,
        t("settings.sandbox.saveError"),
      );
      // The chat picker's cached answer predates this change (the opt-in decides MXC).
      forgetSandboxCapability();
      if (!mounted.current) return;
      if (generation === statusGeneration.current) setStatus(next);
      setLoading(false);
      if (next.restored) setRestored(next.restored);
    } catch (saveError) {
      if (!mounted.current) return;
      setActionError(
        saveError instanceof Error
          ? saveError.message
          : t("settings.sandbox.saveError"),
      );
    } finally {
      if (mounted.current) setSaving(false);
    }
  };

  const prepare = async () => {
    setActionError(null);
    try {
      const started = await startHostPreparation(
        t("settings.sandbox.prepareError"),
      );
      if (!mounted.current) return;
      setJob(started);
      if (!shouldPollJob(started)) {
        setLoading(true);
        void refresh(true);
      }
    } catch (prepareError) {
      if (!mounted.current) return;
      setActionError(
        prepareError instanceof Error
          ? prepareError.message
          : t("settings.sandbox.prepareError"),
      );
    }
  };

  const runSetup = async (
    operation: SandboxSetupOperation,
    consentDaclFallback: boolean,
  ) => {
    setSetupError(null);
    try {
      const started = await startSandboxSetup(
        operation,
        { consentDaclFallback },
        t("sandboxSetup.startError"),
      );
      if (!mounted.current) return;
      setSetupJob(started);
      if (!shouldPollJob(started)) {
        forgetSandboxCapability();
        setLoading(true);
        void refresh(true);
      }
    } catch (startError) {
      if (!mounted.current) return;
      setSetupError(
        startError instanceof Error
          ? startError.message
          : t("sandboxSetup.startError"),
      );
    }
  };

  const copyCommand = async (command: string) => {
    if (await copyToClipboard(command)) {
      toast.success(t("sandboxSetup.copied"));
    } else {
      toast.error(t("sandboxSetup.copyFailed"));
    }
  };

  const windows = status?.windows ?? null;
  const view = windows ? windowsView(windows, job, saving) : null;
  const runtimeJob = setupJob?.operation === "windows-runtime" ? setupJob : null;
  const runtimeRunning = runtimeJob?.state === "running";
  const runtimeFailed = jobResult(runtimeJob) === "failed";
  const runtimeOutput = jobOutputLines(runtimeJob);
  const result = jobResult(job);
  const outputLines = jobOutputLines(job);
  const prepKey = view ? PREP_STATUS_KEYS[view.prep] : null;
  const setupRow = status
    ? setupRowView(status, setupJob, setupJob?.manualCommand ?? "")
    : null;
  const quietTools = toolRowsQuiet(setupRow?.show ?? false, view);
  const setupResult = jobResult(setupJob);
  const setupOutput = jobOutputLines(setupJob);
  const setupNote =
    setupResult === "declined" || setupResult === "failed"
      ? (setupJob?.note ?? "")
      : "";
  const setupRunning = setupJob?.state === "running";

  return (
    <>
      {absent ? (
        <p className="text-sm text-muted-foreground">
          {t("settings.sandbox.unsupported")}
        </p>
      ) : (
        <>
          <SettingsSection
            ref={sectionRef}
            title={t("settings.sandbox.toolsSection")}
            action={
              <Button
                size="sm"
                variant="ghost"
                className="text-muted-foreground"
                // A read started mid-save can see the old value and would drop the save's answer.
                disabled={loading || saving}
                onClick={() => {
                  setLoading(true);
                  void refresh(true);
                }}
              >
                {loading ? (
                  <Spinner />
                ) : (
                  <HugeiconsIcon strokeWidth={1.75} icon={Refresh01Icon} />
                )}
                {t("settings.sandbox.refresh")}
              </Button>
            }
          >
            {status ? (
              <>
                <ToolRow
                  label={t("settings.sandbox.python")}
                  tool={status.python}
                  quiet={quietTools}
                  withRemediation={!windows}
                />
                <ToolRow
                  label={t("settings.sandbox.terminal")}
                  tool={status.terminal}
                  shell={status.terminalShell}
                  quiet={quietTools}
                  withRemediation={!windows}
                />
                {setupRow?.show ? (
                  <SettingsRow
                    label={t("settings.sandbox.setupLabel")}
                    description={
                      setupRow.builtIn ? (
                        <>
                          <span className="block">
                            {t("settings.sandbox.macosBuiltIn")}
                          </span>
                          {setupRow.reason ? (
                            <span className="mt-1 block">
                              {setupRow.reason}
                            </span>
                          ) : null}
                        </>
                      ) : (
                        setupRow.reason || status.python.reason || undefined
                      )
                    }
                  >
                    <div className="flex flex-col items-end gap-1">
                      {setupRow.showInstall ? (
                        <Button
                          size="sm"
                          variant="outline"
                          disabled={setupRow.installDisabled}
                          onClick={() => void runSetup("linux-install", false)}
                        >
                          {setupRunning ? <Spinner /> : null}
                          {t("sandboxSetup.install")}
                        </Button>
                      ) : null}
                      {setupRunning ? (
                        <span className={`${NOTE_CLASS} text-muted-foreground`}>
                          {t("sandboxSetup.running")}
                        </span>
                      ) : null}
                      {setupResult === "succeeded" ? (
                        <span className={`${NOTE_CLASS} text-muted-foreground`}>
                          {t("settings.sandbox.setupSucceeded")}
                        </span>
                      ) : null}
                      {setupResult === "declined" ? (
                        <span className={`${NOTE_CLASS} text-destructive`}>
                          {t("sandboxSetup.declined")}
                        </span>
                      ) : null}
                      {setupResult === "failed" ? (
                        <span className={`${NOTE_CLASS} text-destructive`}>
                          {t("sandboxSetup.failed")}
                        </span>
                      ) : null}
                      {setupNote ? (
                        <span className={`${NOTE_CLASS} text-destructive`}>
                          {setupNote}
                        </span>
                      ) : null}
                      {setupOutput.length > 0 ? (
                        <pre className="max-w-[calc(360px*var(--ui-space-scale,1))] whitespace-pre-wrap break-words text-right font-mono text-ui-11 text-muted-foreground">
                          {setupOutput.join("\n")}
                        </pre>
                      ) : null}
                      {setupRow.command ? (
                        <>
                          <span
                            className={`${NOTE_CLASS} text-muted-foreground`}
                          >
                            {t("settings.sandbox.setupCommandHint")}
                          </span>
                          <pre className="max-w-[calc(360px*var(--ui-space-scale,1))] whitespace-pre-wrap break-all rounded-lg bg-muted px-2 py-1.5 text-left font-mono text-ui-11">
                            {setupRow.command}
                          </pre>
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={() => void copyCommand(setupRow.command)}
                          >
                            {t("sandboxSetup.copyCommand")}
                          </Button>
                        </>
                      ) : null}
                      {setupError ? (
                        <span className={`${NOTE_CLASS} text-destructive`}>
                          {setupError}
                        </span>
                      ) : null}
                    </div>
                  </SettingsRow>
                ) : null}
                {status.memory ? (
                  <MemoryLimitRow
                    // A saved or reloaded value resets the draft.
                    key={`${status.memory.savedGb}:${status.memory.limitGb}:${status.memory.auto}`}
                    memory={status.memory}
                    saving={saving}
                    error={lastSaveWasFileSize ? null : actionError}
                    onSave={(memoryLimitGb) => {
                      setLastSaveWasFileSize(false);
                      void save({ memoryLimitGb });
                    }}
                    onAuto={() => {
                      setLastSaveWasFileSize(false);
                      void save({ memoryLimitAuto: true });
                    }}
                  />
                ) : null}
                {status.fileSize ? (
                  <FileSizeLimitRow
                    key={`${status.fileSize.savedMb}:${status.fileSize.limitMb}`}
                    fileSize={status.fileSize}
                    saving={saving}
                    error={lastSaveWasFileSize ? actionError : null}
                    onSave={(fileSizeLimitMb) => {
                      setLastSaveWasFileSize(true);
                      void save({ fileSizeLimitMb });
                    }}
                  />
                ) : null}
              </>
            ) : null}
            {error ? (
              <p className="pb-2 text-xs text-destructive">{error}</p>
            ) : null}
          </SettingsSection>

          {windows && view ? (
            <SettingsSection
              title={t("settings.sandbox.windowsSection")}
              description={t("settings.sandbox.windowsDescription")}
            >
              {view.unsupported ? (
                <p className="py-3 text-sm text-muted-foreground">
                  {view.unsupported === "arch"
                    ? t("settings.sandbox.unsupportedArch")
                    : t("settings.sandbox.unsupportedBuild")}
                </p>
              ) : view.runtimeMissing ? (
                <div className="flex flex-col gap-2 py-3">
                  <SettingsRow
                    label={t("settings.sandbox.runtimeLabel")}
                    description={t("settings.sandbox.runtimeMissing")}
                  >
                    {view.showInstallRuntime || runtimeRunning ? (
                      <Button
                        size="sm"
                        variant="outline"
                        disabled={setupRunning}
                        onClick={() => void runSetup("windows-runtime", false)}
                      >
                        {runtimeRunning ? <Spinner /> : null}
                        {runtimeRunning
                          ? t("settings.sandbox.installingRuntime")
                          : t("settings.sandbox.installRuntime")}
                      </Button>
                    ) : null}
                  </SettingsRow>
                  {runtimeFailed ? (
                    <p className="text-xs text-destructive">
                      {runtimeJob?.note ||
                        t("settings.sandbox.installRuntimeFailed")}
                    </p>
                  ) : null}
                  {runtimeOutput.length > 0 ? (
                    <pre className="whitespace-pre-wrap break-words font-mono text-ui-11 text-muted-foreground">
                      {runtimeOutput.join("\n")}
                    </pre>
                  ) : null}
                  {setupError ? (
                    <p className="text-xs text-destructive">{setupError}</p>
                  ) : null}
                </div>
              ) : (
                <>
                  {view.builtinInUse ? (
                    <SettingsRow
                      label={t("settings.sandbox.builtinLabel")}
                      description={t("settings.sandbox.builtinDescription")}
                    >
                      <SandboxStatus>
                        <HugeiconsIcon icon={ShieldIcon} strokeWidth={1.75} />
                        {t("settings.sandbox.builtinInUse")}
                      </SandboxStatus>
                    </SettingsRow>
                  ) : null}
                  {view.builtinUpdate ? (
                    <p className="py-2 text-xs text-muted-foreground leading-relaxed">
                      {t("settings.sandbox.builtinNeedsUpdate", view.builtinUpdate)}
                    </p>
                  ) : null}
                  <SettingsRow
                    label={t("settings.sandbox.optInLabel")}
                    description={
                      view.builtinInUse
                        ? t("settings.sandbox.optInNotNeeded")
                        : t("settings.sandbox.optInDescription")
                    }
                  >
                    <div className="flex flex-col items-end gap-1">
                      <Switch
                        aria-label={t("settings.sandbox.optInLabel")}
                        checked={view.optInChecked}
                        disabled={view.optInDisabled}
                        onCheckedChange={(allowDaclFallback) =>
                          void save({ allowDaclFallback })
                        }
                      />
                      {view.optInLocked ? (
                        <span className={`${NOTE_CLASS} text-muted-foreground`}>
                          {t("settings.sandbox.lockedDacl")}
                        </span>
                      ) : null}
                    </div>
                  </SettingsRow>
                  <p className="pb-2 text-xs text-muted-foreground leading-relaxed">
                    {t("settings.sandbox.disclosure")}
                  </p>
                  {restored ? (
                    <p className="pb-2 text-xs text-muted-foreground">
                      {t("settings.sandbox.restored", { count: restored })}
                    </p>
                  ) : null}
                  {view.showGrantsRow ? (
                    <SettingsRow
                      label={t("settings.sandbox.grantsLabel")}
                      description={t("settings.sandbox.grantsDescription")}
                    >
                      <div className="flex flex-col items-end gap-1">
                        <Switch
                          aria-label={t("settings.sandbox.grantsLabel")}
                          checked={view.grantsChecked}
                          disabled={view.grantsDisabled}
                          onCheckedChange={(persistentReadGrants) =>
                            void save({ persistentReadGrants })
                          }
                        />
                        {view.grantsLocked ? (
                          <span
                            className={`${NOTE_CLASS} text-muted-foreground`}
                          >
                            {t("settings.sandbox.lockedGrants")}
                          </span>
                        ) : null}
                      </div>
                    </SettingsRow>
                  ) : null}
                  {prepKey ? (
                    <SettingsRow
                      label={t("settings.sandbox.hostPrepLabel")}
                      description={t(prepKey)}
                    >
                      <div className="flex flex-col items-end gap-1">
                        {view.showPrepareButton ? (
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={view.prepareDisabled}
                            onClick={() => void prepare()}
                          >
                            {job?.state === "running" ? <Spinner /> : null}
                            {t("settings.sandbox.prepareButton")}
                          </Button>
                        ) : null}
                        {job?.state === "running" ? (
                          <span
                            className={`${NOTE_CLASS} text-muted-foreground`}
                          >
                            {t("settings.sandbox.preparing")}
                          </span>
                        ) : null}
                        {result === "succeeded" ? (
                          <span
                            className={`${NOTE_CLASS} text-muted-foreground`}
                          >
                            {t("settings.sandbox.prepSucceeded")}
                          </span>
                        ) : null}
                        {result === "declined" ? (
                          <span className={`${NOTE_CLASS} text-destructive`}>
                            {t("settings.sandbox.prepDeclined")}
                          </span>
                        ) : null}
                        {result === "failed" ? (
                          <span className={`${NOTE_CLASS} text-destructive`}>
                            {t("settings.sandbox.prepFailed")}
                          </span>
                        ) : null}
                        {outputLines.length > 0 ? (
                          <pre className="max-w-[calc(360px*var(--ui-space-scale,1))] whitespace-pre-wrap break-words text-right font-mono text-ui-11 text-muted-foreground">
                            {outputLines.join("\n")}
                          </pre>
                        ) : null}
                      </div>
                    </SettingsRow>
                  ) : null}
                  {actionError ? (
                    <p className="pb-2 text-xs text-destructive">
                      {actionError}
                    </p>
                  ) : null}
                </>
              )}
            </SettingsSection>
          ) : null}
        </>
      )}
    </>
  );
}

function TrustedFoldersSection() {
  const t = useT();
  const [saved, setSaved] = useState<string[] | null>(null);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [browserOpen, setBrowserOpen] = useState(false);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    let live = true;
    loadTrustedToolFolders(t("settings.sandbox.trustedFoldersLoadError"))
      .then((folders) => {
        if (!live) return;
        setSaved(folders);
        setDraft(folders.join("\n"));
        setError(null);
      })
      .catch((loadError) => {
        if (!live || isSettingsRouteAbsent(loadError)) return;
        setError(loadError instanceof Error ? loadError.message : String(loadError));
      });
    return () => {
      live = false;
    };
  }, [t]);

  if (saved === null && error === null) return null;
  // Not loaded means not known: saving then would replace the stored list with the empty draft.
  const unsaveable =
    saved === null || parseTrustedFolders(draft).join("\n") === saved.join("\n");
  const save = () => {
    if (saving || unsaveable) return;
    setSaving(true);
    updateTrustedToolFolders(
      parseTrustedFolders(draft),
      t("settings.sandbox.trustedFoldersSaveError"),
    )
      .then((folders) => {
        if (!mounted.current) return;
        setSaved(folders);
        setDraft(folders.join("\n"));
        setError(null);
      })
      .catch((saveError) => {
        if (!mounted.current) return;
        setError(saveError instanceof Error ? saveError.message : String(saveError));
      })
      .finally(() => {
        if (mounted.current) setSaving(false);
      });
  };

  const addFolder = (folder: string) => {
    if (saving || saved === null) return;
    const result = appendTrustedFolder(draft, folder);
    if (result.rejected) {
      setError(t("settings.sandbox.trustedFoldersInvalidPathError"));
      return;
    }
    if (!result.added) return;
    setDraft(result.draft);
    if (error) setError(null);
  };

  return (
    <SettingsSection title={t("settings.sandbox.trustedFoldersTitle")}>
      <SettingsRow
        label={t("settings.sandbox.trustedFoldersLabel")}
        description={t("settings.sandbox.trustedFoldersDescription")}
        className="pb-2"
      />
      <div className="flex flex-col gap-2 pb-3">
        <Textarea
          value={draft}
          disabled={saving || saved === null}
          fieldSizing="fixed"
          rows={3}
          autoComplete="off"
          autoCapitalize="none"
          spellCheck={false}
          aria-label={t("settings.sandbox.trustedFoldersLabel")}
          placeholder={t("settings.sandbox.trustedFoldersPlaceholder")}
          onChange={(event) => {
            setDraft(event.target.value);
            if (error) setError(null);
          }}
          className="scroll-rounded max-h-[calc(240px*var(--ui-space-scale,1))] resize-y font-mono text-xs md:text-xs"
          data-testid="trusted-folders-input"
        />
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={saving || saved === null}
            onClick={() => setBrowserOpen(true)}
            data-testid="trusted-folders-browse"
          >
            <HugeiconsIcon
              icon={FolderAddIcon}
              strokeWidth={1.75}
              data-icon="inline-start"
              className="size-3.5"
            />
            {t("settings.sandbox.trustedFoldersAdd")}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={saving || unsaveable}
            onClick={save}
            data-testid="trusted-folders-save"
          >
            {saving ? t("common.saving") : t("common.save")}
          </Button>
        </div>
        {error ? (
          <p
            role="alert"
            className="break-words text-xs text-destructive"
            data-testid="trusted-folders-error"
          >
            {error}
          </p>
        ) : null}
      </div>
      <FolderBrowser
        open={browserOpen}
        onOpenChange={setBrowserOpen}
        onSelect={addFolder}
        title={t("settings.sandbox.trustedFoldersChooseTitle")}
        confirmLabel={t("settings.sandbox.trustedFoldersAdd")}
        showModelHints={false}
        acceptUnbrowsable={true}
      />
    </SettingsSection>
  );
}
