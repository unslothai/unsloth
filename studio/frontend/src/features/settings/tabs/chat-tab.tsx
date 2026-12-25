// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { SegmentedPill } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import { ArrowRightIcon } from "lucide-react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import {
  DEFAULT_THINKING_VISIBILITY,
  DEFAULT_TOOL_VISIBILITY,
  type PlusMenuItemId,
  normaliseDisplayVisibility,
  playApprovalChime,
  requestReplyFinishedPermission,
  useChatPreferencesStore,
  useChatRuntimeStore,
  usePlusMenuPrefsStore,
} from "@/features/chat";
import { PASTED_TEXT_THRESHOLD_CHOICES } from "@/features/chat/utils/pasted-text";
import { plusMenuAtDefaults } from "@/features/chat/stores/plus-menu-prefs-store";
import { refreshContextUsage } from "@/features/chat/utils/refresh-context-usage";
import { formatBindingLabel, isMacPlatform } from "../lib/keyboard-shortcuts";
import { useIsAccountOwner } from "@/features/auth";
import { type TranslationKey, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  Brain03Icon,
  Cursor02Icon,
  Download01Icon,
  ImageIcon,
  LayoutTwoColumnIcon,
  LibrariesIcon,
  MagicWand01Icon,
  MaskTheater02Icon,
  McpServerIcon,
  Scroll01Icon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { AssistantIcon, BookmarkIcon, FileSearchIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";
import { CursorInWindowIcon } from "@/lib/browser-use-icon";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useId, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  type CurrentDatePromptSettings,
  loadCurrentDatePrompt,
  updateCurrentDatePrompt,
} from "../api/current-date-prompt";
import {
  type ToolResultLimitSettings,
  loadToolResultLimit,
  toolResultLimitChoices,
  updateToolResultLimit,
} from "../api/tool-result-limit";
import { SentAttachmentsSelect } from "../components/appearance-custom-controls";
import { ChatMenuOrderList, PlusMenuLookRows } from "../components/chat-menu-order-list";
import { FirstTokenTimeoutRow } from "../components/first-token-timeout-row";
import { GenerationStatsUpdatesRow } from "../components/generation-stats-updates-row";
import { IgpuCarveoutTipRow } from "../components/igpu-carveout-tip-row";
import { SettingsResetButton } from "../components/settings-reset-button";
import { SettingsRow } from "../components/settings-row";
import { AutoCompactControl } from "@/features/chat/components/auto-compact-control";
import { effectiveAutoCompactPercent } from "@/features/chat/utils/auto-compaction";
import {
  ComposerFormatRows,
  RichTextPasteRow,
  ShareDraftRow,
  ComposerSettings,
  ContextWindowUsageRow,
} from "../components/composer-settings";
import { SettingsSection } from "../components/settings-section";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";

// Off the startup bundle: the settings chunk loads eagerly, this section only when the Chat tab opens.

// Adjustable "+" menu items shown in settings; the list shows them in the user's order. Icons mirror
// the ones used in the composer + menu itself.
const PLUS_MENU_ICON_CLASS = "size-[calc(18px*var(--ui-space-scale,1))]";
const PLUS_MENU_SETTINGS: {
  id: PlusMenuItemId;
  labelKey: TranslationKey;
  icon: ReactNode;
}[] = [

  {
    id: "createImage",
    labelKey: "settings.chat.menu.createImage",
    icon: (
      <HugeiconsIcon
        icon={ImageIcon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "deepResearch",
    labelKey: "settings.chat.menu.deepResearch",
    icon: (
      <HugeiconsIcon
        icon={Telescope02Icon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "browserUse",
    labelKey: "settings.chat.menu.browserUse",
    icon: (
      <HugeiconsIcon
        icon={CursorInWindowIcon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "computerUse",
    labelKey: "settings.chat.menu.computerUse",
    icon: (
      <HugeiconsIcon
        icon={Cursor02Icon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "chatWithFiles",
    labelKey: "settings.chat.menu.chatWithFiles",
    icon: (
      <HugeiconsIcon
        icon={FileSearchIcon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "mcp",
    labelKey: "settings.chat.menu.mcp",
    icon: (
      <HugeiconsIcon
        icon={McpServerIcon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "skills",
    labelKey: "settings.chat.menu.skills",
    icon: (
      <HugeiconsIcon
        icon={Scroll01Icon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "memory",
    labelKey: "settings.chat.menu.memory",
    icon: (
      <HugeiconsIcon
        icon={Brain03Icon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "enhancePrompt",
    labelKey: "settings.chat.menu.enhancePrompt",
    icon: (
      <HugeiconsIcon
        icon={MagicWand01Icon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "savedPrompts",
    labelKey: "settings.chat.menu.savedPrompts",
    icon: (
      <HugeiconsIcon
        icon={BookmarkIcon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "compareChat",
    labelKey: "settings.chat.menu.compareChat",
    icon: <HugeiconsIcon icon={LayoutTwoColumnIcon} strokeWidth={2} className={PLUS_MENU_ICON_CLASS} />,
  },
  {
    id: "exportChat",
    labelKey: "settings.chat.menu.exportChat",
    icon: (
      <HugeiconsIcon
        icon={Download01Icon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "connectedApps",
    labelKey: "settings.chat.menu.connectedApps",
    icon: null,
  },
  {
    id: "skillList",
    labelKey: "settings.chat.menu.skillList",
    icon: null,
  },
  {
    id: "projects",
    labelKey: "shell.navigation.projects",
    icon: (
      <HugeiconsIcon
        icon={ProjectIcon}
        strokeWidth={2}
        className={PLUS_MENU_ICON_CLASS}
      />
    ),
  },
  {
    id: "characters",
    labelKey: "characters.plusMenu",
    icon: <HugeiconsIcon icon={MaskTheater02Icon} strokeWidth={2} className={PLUS_MENU_ICON_CLASS} />,
  },
  {
    id: "assistants",
    labelKey: "characters.plusMenuAssistant",
    icon: <HugeiconsIcon icon={AssistantIcon} strokeWidth={2} className={PLUS_MENU_ICON_CLASS} />,
  },
];

// Install-wide, so owner-only: how much of one tool result the model reads.
function ToolResultLimitRow() {
  const t = useT();
  const [settings, setSettings] = useState<ToolResultLimitSettings | null>(
    null,
  );
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void loadToolResultLimit(t("settings.chat.toolResultLimitLoadError"))
      .then((loaded) => {
        if (cancelled) return;
        setSettings(loaded);
        setError(null);
      })
      .catch((loadError) => {
        if (cancelled) return;
        setError(
          loadError instanceof Error
            ? loadError.message
            : t("settings.chat.toolResultLimitLoadError"),
        );
      });
    return () => {
      cancelled = true;
    };
  }, [t]);

  const save = async (maxChars: number) => {
    setSaving(true);
    setError(null);
    try {
      setSettings(
        await updateToolResultLimit(
          maxChars,
          t("settings.chat.toolResultLimitSaveError"),
        ),
      );
    } catch (saveError) {
      setError(
        saveError instanceof Error
          ? saveError.message
          : t("settings.chat.toolResultLimitSaveError"),
      );
    } finally {
      setSaving(false);
    }
  };

  const note = settings?.lockedByEnvironment
    ? t("settings.chat.toolResultLimitLocked")
    : error;
  return (
    <SettingsRow
      label={t("settings.chat.toolResultLimit")}
      description={t("settings.chat.toolResultLimitDescription", {
        count: (
          settings?.defaultChars ?? 16000
        ).toLocaleString(),
      })}
      hint={t("settings.chat.toolResultLimitHint")}
      below={
        note ? (
          <span
            role={settings?.lockedByEnvironment ? undefined : "alert"}
            className={cn(
              "max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs",
              settings?.lockedByEnvironment
                ? "text-muted-foreground"
                : "text-destructive",
            )}
          >
            {note}
          </span>
        ) : null
      }
    >
      <Select
        value={settings ? String(settings.maxChars) : undefined}
        disabled={!settings || saving || settings.lockedByEnvironment}
        onValueChange={(value) => {
          const next = Number(value);
          if (settings && next !== settings.maxChars) void save(next);
        }}
      >
        <SelectTrigger
          className="w-44"
          aria-label={t("settings.chat.toolResultLimit")}
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {settings
            ? toolResultLimitChoices(settings).map((choice) => (
                <SelectItem key={choice} value={String(choice)}>
                  {choice === settings.defaultChars
                    ? t("settings.chat.toolResultLimitDefault", {
                        count: choice.toLocaleString(),
                      })
                    : choice.toLocaleString()}
                </SelectItem>
              ))
            : null}
        </SelectContent>
      </Select>
    </SettingsRow>
  );
}

export function ChatTab() {
  const isOwner = useIsAccountOwner();
  const t = useT();
  const pillId = useId();
  const navigate = useNavigate();
  const resetPlusMenu = usePlusMenuPrefsStore((state) => state.resetMenu);
  const plusMenuPristine = usePlusMenuPrefsStore((state) =>
    plusMenuAtDefaults(state.pins, state.order, state),
  );
  const chatMenuRef = useRef<HTMLElement | null>(null);
  const scrollTarget = useSettingsDialogStore((s) => s.scrollTarget);
  const consumeScrollTarget = useSettingsDialogStore((s) => s.consumeScrollTarget);
  useEffect(() => {
    if (scrollTarget !== "chat-menu") return;
    const frame = window.requestAnimationFrame(() => {
      chatMenuRef.current?.scrollIntoView({ block: "start", behavior: "smooth" });
      consumeScrollTarget("chat-menu");
    });
    return () => window.cancelAnimationFrame(frame);
  }, [consumeScrollTarget, scrollTarget]);
  const temporaryChatByDefault = useChatPreferencesStore(
    (state) => state.temporaryChatByDefault,
  );
  const setTemporaryChatByDefault = useChatPreferencesStore(
    (state) => state.setTemporaryChatByDefault,
  );
  const autoTitle = useChatRuntimeStore((state) => state.autoTitle);
  const setAutoTitle = useChatRuntimeStore((state) => state.setAutoTitle);
  const projectAttachmentTarget = useChatRuntimeStore(
    (state) => state.projectAttachmentTarget,
  );
  const setProjectAttachmentTarget = useChatRuntimeStore(
    (state) => state.setProjectAttachmentTarget,
  );
  const rememberParamsPerModel = useChatRuntimeStore(
    (state) => state.rememberParamsPerModel,
  );
  const setRememberParamsPerModel = useChatRuntimeStore(
    (state) => state.setRememberParamsPerModel,
  );
  const autoCompactEnabled = useChatRuntimeStore(
    (state) => state.autoCompactEnabled,
  );
  const autoCompactPercent = useChatRuntimeStore(
    (state) => state.autoCompactPercent,
  );
  const setAutoCompactPercent = useChatRuntimeStore(
    (state) => state.setAutoCompactPercent,
  );
  const setAutoCompactEnabled = useChatRuntimeStore(
    (state) => state.setAutoCompactEnabled,
  );
  const keepRunningWhenTabClosed = useChatRuntimeStore(
    (state) => state.keepRunningWhenTabClosed,
  );
  const setKeepRunningWhenTabClosed = useChatRuntimeStore(
    (state) => state.setKeepRunningWhenTabClosed,
  );
  const showTurnNavigation = useChatPreferencesStore(
    (s) => s.showTurnNavigation,
  );
  const setShowTurnNavigation = useChatPreferencesStore(
    (s) => s.setShowTurnNavigation,
  );
  const searchImages = useChatRuntimeStore((state) => state.searchImages);
  const setSearchImages = useChatRuntimeStore((state) => state.setSearchImages);
  const hydratePersistedSettings = useChatRuntimeStore(
    (state) => state.hydratePersistedSettings,
  );
  const expandQuantizations = useChatRuntimeStore(
    (state) => state.expandQuantizations,
  );
  const setExpandQuantizations = useChatRuntimeStore(
    (state) => state.setExpandQuantizations,
  );
  const showAllQuantizations = useChatRuntimeStore(
    (state) => state.showAllQuantizations,
  );
  const setShowAllQuantizations = useChatRuntimeStore(
    (state) => state.setShowAllQuantizations,
  );
  const showMemoryBar = useChatRuntimeStore((state) => state.showMemoryBar);
  const setShowMemoryBar = useChatRuntimeStore(
    (state) => state.setShowMemoryBar,
  );
  const pickerExpandLoaded = useChatRuntimeStore(
    (state) => state.pickerExpandLoaded,
  );
  const setPickerExpandLoaded = useChatRuntimeStore(
    (state) => state.setPickerExpandLoaded,
  );
  const fitOnDeviceOnly = useChatRuntimeStore((state) => state.fitOnDeviceOnly);
  const setFitOnDeviceOnly = useChatRuntimeStore(
    (state) => state.setFitOnDeviceOnly,
  );
  const showResponseModel = useChatPreferencesStore(
    (state) => state.showResponseModel,
  );
  const showInlineEditResponse = useChatPreferencesStore(
    (state) => state.showInlineEditResponse,
  );
  const setShowInlineEditResponse = useChatPreferencesStore(
    (state) => state.setShowInlineEditResponse,
  );
  const setShowResponseModel = useChatPreferencesStore(
    (state) => state.setShowResponseModel,
  );
  const showLinkPreviews = useChatPreferencesStore(
    (state) => state.showLinkPreviews,
  );
  const setShowLinkPreviews = useChatPreferencesStore(
    (state) => state.setShowLinkPreviews,
  );
  const showReplyTimes = useChatPreferencesStore(
    (state) => state.showReplyTimes,
  );
  const setShowReplyTimes = useChatPreferencesStore(
    (state) => state.setShowReplyTimes,
  );
  const showGenerationDetails = useChatPreferencesStore(
    (state) => state.showGenerationDetails,
  );
  const setShowGenerationDetails = useChatPreferencesStore(
    (state) => state.setShowGenerationDetails,
  );
  const autoScrollWhileGenerating = useChatPreferencesStore(
    (state) => state.autoScrollWhileGenerating,
  );
  const setAutoScrollWhileGenerating = useChatPreferencesStore(
    (state) => state.setAutoScrollWhileGenerating,
  );
  const notifyWhenReplyFinishes = useChatPreferencesStore(
    (state) => state.notifyWhenReplyFinishes,
  );
  const setNotifyWhenReplyFinishes = useChatPreferencesStore(
    (state) => state.setNotifyWhenReplyFinishes,
  );
  const notifyWhenApprovalNeeded = useChatPreferencesStore(
    (state) => state.notifyWhenApprovalNeeded,
  );
  const setNotifyWhenApprovalNeeded = useChatPreferencesStore(
    (state) => state.setNotifyWhenApprovalNeeded,
  );
  const chimeWhenApprovalNeeded = useChatPreferencesStore(
    (state) => state.chimeWhenApprovalNeeded,
  );
  const setChimeWhenApprovalNeeded = useChatPreferencesStore(
    (state) => state.setChimeWhenApprovalNeeded,
  );
  const thinkingVisibility = useChatPreferencesStore(
    (state) => state.thinkingVisibility,
  );
  const setThinkingVisibility = useChatPreferencesStore(
    (state) => state.setThinkingVisibility,
  );
  const [currentDatePrompt, setCurrentDatePrompt] =
    useState<CurrentDatePromptSettings | null>(null);
  const [currentDatePromptError, setCurrentDatePromptError] = useState<
    string | null
  >(null);
  const [isSavingCurrentDatePrompt, setIsSavingCurrentDatePrompt] =
    useState(false);
  const toolVisibility = useChatPreferencesStore(
    (state) => state.toolVisibility,
  );
  const setToolVisibility = useChatPreferencesStore(
    (state) => state.setToolVisibility,
  );
  const foldToolActivityIntoThinking = useChatPreferencesStore(
    (state) => state.foldToolActivityIntoThinking,
  );
  const setFoldToolActivityIntoThinking = useChatPreferencesStore(
    (state) => state.setFoldToolActivityIntoThinking,
  );
  const followUpQuestions = useChatPreferencesStore(
    (state) => state.followUpQuestions,
  );
  const setFollowUpQuestions = useChatPreferencesStore(
    (state) => state.setFollowUpQuestions,
  );
  // Fold cannot coexist with always expanded; the stored fold preference is kept so it comes back.
  const foldBlockedByAlwaysExpanded = toolVisibility === "expanded";
  const pastedTextMinChars = useChatPreferencesStore(
    (state) => state.pastedTextMinChars,
  );
  const setPastedTextMinChars = useChatPreferencesStore(
    (state) => state.setPastedTextMinChars,
  );
  // The composer always pastes this chord as plain text; macOS binds it on Option.
  const macPlatform = isMacPlatform();
  const plainPasteLabel = formatBindingLabel(
    { code: "KeyV", mod: true, ctrl: false, shift: true, alt: macPlatform },
    macPlatform,
  );

  useEffect(() => {
    void hydratePersistedSettings();
  }, [hydratePersistedSettings]);

  useEffect(() => {
    let cancelled = false;
    void loadCurrentDatePrompt(t("settings.chat.currentDate.loadError"))
      .then((settings) => {
        if (cancelled) return;
        setCurrentDatePrompt(settings);
        setCurrentDatePromptError(null);
      })
      .catch((error) => {
        if (cancelled) return;
        setCurrentDatePromptError(
          error instanceof Error
            ? error.message
            : t("settings.chat.currentDate.loadError"),
        );
      });
    return () => {
      cancelled = true;
    };
  }, [t]);

  const saveCurrentDatePrompt = async (enabled: boolean) => {
    setIsSavingCurrentDatePrompt(true);
    setCurrentDatePromptError(null);
    try {
      const settings = await updateCurrentDatePrompt(
        enabled,
        t("settings.chat.currentDate.saveError"),
      );
      setCurrentDatePrompt(settings);
      void refreshContextUsage({ invalidate: true });
    } catch (error) {
      setCurrentDatePromptError(
        error instanceof Error
          ? error.message
          : t("settings.chat.currentDate.saveError"),
      );
    } finally {
      setIsSavingCurrentDatePrompt(false);
    }
  };

  return (
    <div className="settings-page">
      <header className="flex flex-col gap-1">
        <h1 className="text-xl font-semibold font-heading">
          {t("settings.chat.title")}
        </h1>
      </header>

      <SettingsSection title={t("settings.chat.library.label")} hideHeading>
        <SettingsRow
          label={t("settings.chat.library.label")}
          description={t("settings.chat.library.description")}
        >
          <Button
            variant="outline"
            onClick={() => {
              useSettingsDialogStore.getState().closeDialog();
              void navigate({ to: "/library", search: { show: "chats" } });
            }}
          >
            <HugeiconsIcon icon={LibrariesIcon} strokeWidth={1.75} className="size-4" />
            {t("settings.chat.library.action")}
            <ArrowRightIcon data-icon="inline-end" strokeWidth={1.75} />
          </Button>
        </SettingsRow>
      </SettingsSection>

      {/* Chat owns composer preferences; the in-composer popovers are shortcuts. */}
      <SettingsSection title={t("composerSettings.title")}>
        <ComposerSettings embedded={true} />
        <SettingsRow
          label={t("settings.chat.autoScroll")}
          description={t("settings.chat.autoScrollDescription")}
        >
          <div
            className="hub-tab-toggle inline-flex h-8 items-center rounded-full"
            role="group"
            aria-label={t("settings.chat.autoScroll")}
          >
            {([true, false] as const).map((follow) => (
              <button
                key={String(follow)}
                type="button"
                aria-pressed={autoScrollWhileGenerating === follow}
                onClick={() => setAutoScrollWhileGenerating(follow)}
                className={cn(
                  "relative inline-flex h-8 cursor-pointer items-center rounded-full px-3.5 text-ui-12 font-medium transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                  autoScrollWhileGenerating === follow
                    ? "text-foreground"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                {autoScrollWhileGenerating === follow && (
                  <SegmentedPill group={`${pillId}-auto-scroll`} />
                )}
                {t(
                  follow
                    ? "settings.chat.autoScrollAuto"
                    : "settings.chat.autoScrollManual",
                )}
              </button>
            ))}
          </div>
        </SettingsRow>
        <GenerationStatsUpdatesRow />
      </SettingsSection>

      <SettingsSection title={t("settings.general.chatDefaults")}>
        <SettingsRow
          label={t("settings.chat.pastedTextThreshold")}
          description={
            pastedTextMinChars > 0
              ? t("settings.chat.pastedTextShortDescription", {
                  count: pastedTextMinChars.toLocaleString(),
                })
              : t("settings.chat.pastedTextOffDescription")
          }
          hint={t("settings.chat.pastedTextThresholdDescription", {
            shortcut: plainPasteLabel,
          })}
        >
          <Select
            value={String(pastedTextMinChars)}
            onValueChange={(value) => setPastedTextMinChars(Number(value))}
          >
            <SelectTrigger
              className="w-36"
              aria-label={t("settings.chat.pastedTextThreshold")}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {PASTED_TEXT_THRESHOLD_CHOICES.map((choice) => (
                <SelectItem key={choice} value={String(choice)}>
                  {choice === 0
                    ? t("settings.chat.pastedTextThresholdOff")
                    : choice.toLocaleString()}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </SettingsRow>
        <ContextWindowUsageRow />
        <SettingsRow
          label={t("settings.appearance.custom.sentAttachments.label")}
          description={t(
            "settings.appearance.custom.sentAttachments.description",
          )}
        >
          <SentAttachmentsSelect />
        </SettingsRow>
        <RichTextPasteRow />
        <ShareDraftRow />
        <ComposerFormatRows />
      </SettingsSection>

      <SettingsSection title={t("settings.chat.groups.conversations.title")}>
        <SettingsRow
          label={t("settings.chat.rememberParamsPerModel")}
          description={t("settings.chat.rememberParamsPerModelDescription")}
          hint={t("settings.chat.rememberParamsPerModelHint")}
        >
          <Switch
            aria-label={t("settings.chat.rememberParamsPerModel")}
            checked={rememberParamsPerModel}
            onCheckedChange={setRememberParamsPerModel}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.currentDate.label")}
          description={t("settings.chat.currentDate.description")}
          below={
            currentDatePromptError ? (
              <span
                role="alert"
                className="max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs text-destructive"
              >
                {currentDatePromptError}
              </span>
            ) : null
          }
        >
          <Switch
            aria-label={t("settings.chat.currentDate.label")}
            checked={currentDatePrompt?.enabled ?? false}
            disabled={!currentDatePrompt || isSavingCurrentDatePrompt}
            onCheckedChange={(enabled) => void saveCurrentDatePrompt(enabled)}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.projectAttachments")}
          description={t("settings.chat.projectAttachmentsDescription")}
          hint={t("settings.chat.projectAttachmentsHint")}
        >
          <Switch
            aria-label={t("settings.chat.projectAttachments")}
            checked={projectAttachmentTarget === "project"}
            onCheckedChange={(checked) =>
              setProjectAttachmentTarget(checked ? "project" : "thread")
            }
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.temporaryByDefault")}
          description={t("settings.chat.temporaryByDefaultDescription")}
          hint={t("settings.chat.temporaryByDefaultHint")}
        >
          <Switch
            aria-label={t("settings.chat.temporaryByDefault")}
            checked={temporaryChatByDefault}
            onCheckedChange={setTemporaryChatByDefault}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.general.autoTitleNewChats")}
          description={t("settings.general.autoTitleNewChatsDescription")}
        >
          <Switch
            aria-label={t("settings.general.autoTitleNewChats")}
            checked={autoTitle}
            onCheckedChange={setAutoTitle}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.autoCompact")}
          description={t("settings.chat.autoCompactDescription")}
          hint={t("settings.chat.autoCompactHint")}
        >
          <Switch
            aria-label={t("settings.chat.autoCompact")}
            checked={autoCompactEnabled}
            onCheckedChange={setAutoCompactEnabled}
          />
        </SettingsRow>
        {autoCompactEnabled ? (
          <SettingsRow
            label={t("settings.chat.autoCompactAt")}
            description={t("settings.chat.autoCompactAtDescription")}
          >
            <AutoCompactControl
              id="settings-auto-compact-at"
              className="w-64"
              showLabel={false}
              value={effectiveAutoCompactPercent(autoCompactPercent)}
              inherited={undefined}
              inheritedLabel={t("context.autoCompact.auto")}
              onChange={(percent, final) => {
                if (final) setAutoCompactPercent(percent ?? 0);
              }}
            />
          </SettingsRow>
        ) : null}
      </SettingsSection>

      <SettingsSection title={t("settings.chat.groups.replies.title")}>
        <SettingsRow
          label={t("settings.chat.keepRunningWhenTabClosed")}
          description={t("settings.chat.keepRunningWhenTabClosedDescription")}
          hint={t("settings.chat.keepRunningWhenTabClosedHint")}
        >
          <Switch
            aria-label={t("settings.chat.keepRunningWhenTabClosed")}
            checked={keepRunningWhenTabClosed}
            onCheckedChange={setKeepRunningWhenTabClosed}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.replyNotification")}
          description={t("settings.chat.replyNotificationDescription")}
        >
          <Switch
            aria-label={t("settings.chat.replyNotification")}
            checked={notifyWhenReplyFinishes}
            onCheckedChange={(checked) => {
              setNotifyWhenReplyFinishes(checked);
              if (!checked) return;
              void requestReplyFinishedPermission().then((granted) => {
                if (granted) return;
                setNotifyWhenReplyFinishes(false);
                toast.error(t("settings.chat.replyNotificationBlocked"));
              });
            }}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.approvalNotification")}
          description={t("settings.chat.approvalNotificationDescription")}
        >
          <Switch
            aria-label={t("settings.chat.approvalNotification")}
            checked={notifyWhenApprovalNeeded}
            onCheckedChange={(checked) => {
              setNotifyWhenApprovalNeeded(checked);
              if (!checked) return;
              // The same browser or system permission the reply notification asks for.
              void requestReplyFinishedPermission().then((granted) => {
                if (granted) return;
                setNotifyWhenApprovalNeeded(false);
                toast.error(t("settings.chat.replyNotificationBlocked"));
              });
            }}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.approvalChime")}
          description={t("settings.chat.approvalChimeDescription")}
        >
          <Switch
            aria-label={t("settings.chat.approvalChime")}
            checked={chimeWhenApprovalNeeded}
            onCheckedChange={(checked) => {
              setChimeWhenApprovalNeeded(checked);
              // A preview, played inside the click so the webview lets audio start.
              if (checked) playApprovalChime();
            }}
          />
        </SettingsRow>
        {isOwner ? <ToolResultLimitRow /> : null}
        {isOwner ? <FirstTokenTimeoutRow /> : null}
      </SettingsSection>

      <SettingsSection title={t("settings.chat.groups.thinkingTools.title")}>
        <SettingsRow
          label={t("settings.chat.thinking.visibility")}
          description={t("settings.chat.thinking.visibilityDescription")}
        >
          <Select
            value={thinkingVisibility}
            onValueChange={(value) =>
              setThinkingVisibility(
                normaliseDisplayVisibility(value, DEFAULT_THINKING_VISIBILITY),
              )
            }
          >
            <SelectTrigger
              className="w-64"
              aria-label={t("settings.chat.thinking.visibility")}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="collapsed">
                {t("settings.chat.visibility.collapsed")}
              </SelectItem>
              <SelectItem value="auto">
                {t("settings.chat.visibility.auto")}
              </SelectItem>
              <SelectItem value="expanded">
                {t("settings.chat.visibility.expanded")}
              </SelectItem>
            </SelectContent>
          </Select>
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.tools.visibility")}
          description={t("settings.chat.tools.visibilityDescription")}
        >
          <Select
            value={toolVisibility}
            onValueChange={(value) =>
              setToolVisibility(
                normaliseDisplayVisibility(value, DEFAULT_TOOL_VISIBILITY),
              )
            }
          >
            <SelectTrigger
              className="w-64"
              aria-label={t("settings.chat.tools.visibility")}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="collapsed">
                {t("settings.chat.visibility.collapsed")}
              </SelectItem>
              <SelectItem value="auto">
                {t("settings.chat.visibility.auto")}
              </SelectItem>
              <SelectItem value="expanded">
                {t("settings.chat.visibility.expanded")}
              </SelectItem>
            </SelectContent>
          </Select>
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.tools.foldIntoThinking")}
          description={t(
            foldBlockedByAlwaysExpanded
              ? "settings.chat.tools.foldIntoThinkingBlocked"
              : "settings.chat.tools.foldIntoThinkingDescription",
          )}
        >
          <Switch
            aria-label={t("settings.chat.tools.foldIntoThinking")}
            checked={foldToolActivityIntoThinking && !foldBlockedByAlwaysExpanded}
            disabled={foldBlockedByAlwaysExpanded}
            onCheckedChange={setFoldToolActivityIntoThinking}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.tools.followUpQuestions")}
          description={t("settings.chat.tools.followUpQuestionsDescription")}
        >
          <Switch
            aria-label={t("settings.chat.tools.followUpQuestions")}
            checked={followUpQuestions}
            onCheckedChange={setFollowUpQuestions}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.webSearch.images")}
          description={t("settings.chat.webSearch.imagesDescription")}
        >
          <Switch checked={searchImages} onCheckedChange={setSearchImages} />
        </SettingsRow>
      </SettingsSection>

      <SettingsSection title={t("settings.chat.groups.display.title")}>
        <SettingsRow
          label={t("settings.chat.showLinkPreviews")}
          description={t("settings.chat.showLinkPreviewsDescription")}
        >
          <Switch
            aria-label={t("settings.chat.showLinkPreviews")}
            checked={showLinkPreviews}
            onCheckedChange={setShowLinkPreviews}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.showResponseModel")}
          description={t("settings.chat.showResponseModelDescription")}
        >
          <Switch
            aria-label={t("settings.chat.showResponseModel")}
            checked={showResponseModel}
            onCheckedChange={setShowResponseModel}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.showReplyTimes")}
          description={t("settings.chat.showReplyTimesDescription")}
        >
          <Switch
            aria-label={t("settings.chat.showReplyTimes")}
            checked={showReplyTimes}
            onCheckedChange={setShowReplyTimes}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.showGenerationDetails")}
          description={t("settings.chat.showGenerationDetailsDescription")}
        >
          <Switch
            aria-label={t("settings.chat.showGenerationDetails")}
            checked={showGenerationDetails}
            onCheckedChange={setShowGenerationDetails}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.inlineEditResponse")}
          description={t("settings.chat.inlineEditResponseDescription")}
        >
          <Switch
            aria-label={t("settings.chat.inlineEditResponse")}
            checked={showInlineEditResponse}
            onCheckedChange={setShowInlineEditResponse}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.turnNavigation")}
          description={t("settings.chat.turnNavigationDescription")}
        >
          <Switch
            aria-label={t("settings.chat.turnNavigation")}
            checked={showTurnNavigation}
            onCheckedChange={setShowTurnNavigation}
          />
        </SettingsRow>
      </SettingsSection>

      <SettingsSection title={t("settings.chat.modelSelection.title")}>
        {!isOwner ? <IgpuCarveoutTipRow /> : null}
        <SettingsRow
          label={t("settings.chat.modelSelection.showMemoryBar")}
          description={t(
            "settings.chat.modelSelection.showMemoryBarDescription",
          )}
        >
          <Switch checked={showMemoryBar} onCheckedChange={setShowMemoryBar} />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.modelSelection.expandQuantizations")}
          description={t(
            "settings.chat.modelSelection.expandQuantizationsDescription",
          )}
        >
          <Switch
            checked={expandQuantizations}
            onCheckedChange={setExpandQuantizations}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.modelSelection.showAllQuantizations")}
          description={t(
            "settings.chat.modelSelection.showAllQuantizationsDescription",
          )}
        >
          <Switch
            checked={showAllQuantizations}
            onCheckedChange={setShowAllQuantizations}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.modelSelection.fitOnDeviceOnly")}
          description={t(
            "settings.chat.modelSelection.fitOnDeviceOnlyDescription",
          )}
        >
          <Switch
            aria-label={t("settings.chat.modelSelection.fitOnDeviceOnly")}
            checked={fitOnDeviceOnly}
            onCheckedChange={setFitOnDeviceOnly}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.chat.modelSelection.pickerExpandLoaded")}
          description={t(
            "settings.chat.modelSelection.pickerExpandLoadedDescription",
          )}
        >
          <Switch
            aria-label={t("settings.chat.modelSelection.pickerExpandLoaded")}
            checked={pickerExpandLoaded}
            onCheckedChange={setPickerExpandLoaded}
          />
        </SettingsRow>
      </SettingsSection>


      <SettingsSection
        ref={chatMenuRef}
        title={t("settings.chat.groups.menu.title")}
        description={t("settings.chat.menu.description")}
        actionAlign="center"
        action={
          <SettingsResetButton
            size="sm"
            pristine={plusMenuPristine}
            label={t("settings.chat.menu.reset")}
            onReset={resetPlusMenu}
          />
        }
      >
        <PlusMenuLookRows />
        <div className="pt-3">
          <ChatMenuOrderList
          items={Object.fromEntries(
            PLUS_MENU_SETTINGS.map((item) => [
              item.id,
              { label: t(item.labelKey), icon: item.icon },
            ]),
          ) as Partial<Record<PlusMenuItemId, { label: string; icon: ReactNode }>>}
          />
        </div>
      </SettingsSection>
    </div>
  );
}
