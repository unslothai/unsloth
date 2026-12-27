// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { adoptCurrentDraft } from "../utils/composer-draft.ts";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../../lib/sync-across-windows.ts";
import { forcePending, readPending } from "../../settings/lib/client-prefs-pending.ts";
import { isTauri } from "../../../lib/api-base.ts";
import {
  type ComposerSendShortcut,
  type ComposerFollowUpBehavior,
  normalizeComposerPreferences,
} from "../utils/composer-preferences.ts";
import {
  PASTED_TEXT_DEFAULT_MIN_CHARS,
  PASTED_TEXT_THRESHOLD_CHOICES,
} from "../utils/pasted-text.ts";
import {
  DEFAULT_THINKING_VISIBILITY,
  DEFAULT_TOOL_VISIBILITY,
  type DisplayVisibility,
  migrateVisibility,
  THINKING_DEFAULT_VERSION,
} from "../utils/display-visibility.ts";
import {
  DEFAULT_GENERATION_STATS_UPDATES,
  type GenerationStatsUpdates,
  normaliseGenerationStatsUpdates,
} from "../lib/live-generation-stats.ts";

export interface ChatPreferencesState {
  shareComposerDraft: boolean;
  setShareComposerDraft: (value: boolean) => void;
  plainTextComposer: boolean;
  setPlainTextComposer: (value: boolean) => void;
  showContextWindowUsage: boolean;
  setShowContextWindowUsage: (value: boolean) => void;
  sendShortcut: ComposerSendShortcut;
  setSendShortcut: (value: ComposerSendShortcut) => void;
  followUpBehavior: ComposerFollowUpBehavior;
  setFollowUpBehavior: (value: ComposerFollowUpBehavior) => void;
  confirmDeleteChats: boolean;
  setConfirmDeleteChats: (value: boolean) => void;
  confirmDeleteMessages: boolean;
  setConfirmDeleteMessages: (value: boolean) => void;
  alwaysDeleteChatFiles: boolean;
  setAlwaysDeleteChatFiles: (value: boolean) => void;
  showResponseModel: boolean;
  setShowResponseModel: (value: boolean) => void;
  showLinkPreviews: boolean;
  setShowLinkPreviews: (value: boolean) => void;
  showReplyTimes: boolean;
  setShowReplyTimes: (value: boolean) => void;
  showGenerationDetails: boolean;
  setShowGenerationDetails: (value: boolean) => void;
  generationStatsUpdates: GenerationStatsUpdates;
  setGenerationStatsUpdates: (value: GenerationStatsUpdates) => void;
  showInlineEditResponse: boolean;
  setShowInlineEditResponse: (value: boolean) => void;
  thinkingVisibility: DisplayVisibility;
  setThinkingVisibility: (value: DisplayVisibility) => void;
  /** Synced with thinkingVisibility: which default it was saved under. */
  thinkingDefault: number;
  toolVisibility: DisplayVisibility;
  setToolVisibility: (value: DisplayVisibility) => void;
  foldToolActivityIntoThinking: boolean;
  setFoldToolActivityIntoThinking: (value: boolean) => void;
  followUpQuestions: boolean;
  setFollowUpQuestions: (value: boolean) => void;
  pastedTextMinChars: number;
  setPastedTextMinChars: (value: number) => void;
  autoScrollWhileGenerating: boolean;
  setAutoScrollWhileGenerating: (value: boolean) => void;
  notifyWhenReplyFinishes: boolean;
  setNotifyWhenReplyFinishes: (value: boolean) => void;
  filesPanelCollapsed: boolean;
  setFilesPanelCollapsed: (value: boolean) => void;
  /** New chat composer height, 0 (top) to 100 (bottom). */
  newChatComposerPosition: number;
  setNewChatComposerPosition: (value: number) => void;
  showTurnNavigation: boolean;
  setShowTurnNavigation: (value: boolean) => void;
  richTextPaste: boolean;
  setRichTextPaste: (value: boolean) => void;
  temporaryChatByDefault: boolean;
  setTemporaryChatByDefault: (value: boolean) => void;
}

// Above the middle so a downward picker fits; higher on web for browser chrome.
export const COMPOSER_POSITION_DEFAULT = isTauri ? 45 : 40;
/** Both platform defaults: settings sync, and old web records hold 45. */
export function isDefaultComposerPosition(value: number): boolean {
  return value === 45 || value === 40;
}
export const COMPOSER_POSITION_BOTTOM = 100;
// Records from the old on/off setting carry only newChatComposerAtBottom.
export function normaliseComposerPosition(value: unknown, legacyBottom = false): number {
  if (typeof value === "number" && Number.isFinite(value))
    return Math.max(0, Math.min(COMPOSER_POSITION_BOTTOM, Math.round(value)));
  return legacyBottom ? COMPOSER_POSITION_BOTTOM : COMPOSER_POSITION_DEFAULT;
}

// A stale stored value would leave the dropdown blank and unfixable.
function normalisePastedTextMinChars(value: unknown): number {
  return PASTED_TEXT_THRESHOLD_CHOICES.includes(
    value as (typeof PASTED_TEXT_THRESHOLD_CHOICES)[number],
  )
    ? (value as number)
    : PASTED_TEXT_DEFAULT_MIN_CHARS;
}

export const useChatPreferencesStore = create<ChatPreferencesState>()(
  persist(
    (set) => ({
      ...normalizeComposerPreferences(null),
      shareComposerDraft: false,
      setShareComposerDraft: (shareComposerDraft) => set({ shareComposerDraft }),
      setPlainTextComposer: (plainTextComposer) => set({ plainTextComposer }),
      setShowContextWindowUsage: (showContextWindowUsage) =>
        set({ showContextWindowUsage }),
      setSendShortcut: (sendShortcut) => set({ sendShortcut }),
      setFollowUpBehavior: (followUpBehavior) => set({ followUpBehavior }),
      confirmDeleteChats: true,
      setConfirmDeleteChats: (confirmDeleteChats) =>
        set({ confirmDeleteChats }),
      confirmDeleteMessages: true,
      setConfirmDeleteMessages: (confirmDeleteMessages) =>
        set({ confirmDeleteMessages }),
      alwaysDeleteChatFiles: false,
      setAlwaysDeleteChatFiles: (alwaysDeleteChatFiles) =>
        set({ alwaysDeleteChatFiles }),
      showResponseModel: false,
      setShowResponseModel: (showResponseModel) => set({ showResponseModel }),
      showLinkPreviews: true,
      setShowLinkPreviews: (showLinkPreviews) => set({ showLinkPreviews }),
      showReplyTimes: false,
      setShowReplyTimes: (showReplyTimes) => set({ showReplyTimes }),
      showGenerationDetails: false,
      setShowGenerationDetails: (showGenerationDetails) =>
        set({ showGenerationDetails }),
      generationStatsUpdates: DEFAULT_GENERATION_STATS_UPDATES,
      setGenerationStatsUpdates: (value) =>
        set({ generationStatsUpdates: normaliseGenerationStatsUpdates(value) }),
      showInlineEditResponse: true,
      setShowInlineEditResponse: (showInlineEditResponse) =>
        set({ showInlineEditResponse }),
      thinkingVisibility: DEFAULT_THINKING_VISIBILITY,
      setThinkingVisibility: (thinkingVisibility) =>
        set({ thinkingVisibility }),
      thinkingDefault: THINKING_DEFAULT_VERSION,
      toolVisibility: DEFAULT_TOOL_VISIBILITY,
      setToolVisibility: (toolVisibility) => set({ toolVisibility }),
      foldToolActivityIntoThinking: false,
      setFoldToolActivityIntoThinking: (foldToolActivityIntoThinking) =>
        set({ foldToolActivityIntoThinking }),
      followUpQuestions: false,
      setFollowUpQuestions: (followUpQuestions) => set({ followUpQuestions }),
      pastedTextMinChars: PASTED_TEXT_DEFAULT_MIN_CHARS,
      setPastedTextMinChars: (pastedTextMinChars) =>
        set({ pastedTextMinChars }),
      autoScrollWhileGenerating: true,
      setAutoScrollWhileGenerating: (autoScrollWhileGenerating) =>
        set({ autoScrollWhileGenerating }),
      notifyWhenReplyFinishes: false,
      setNotifyWhenReplyFinishes: (notifyWhenReplyFinishes) =>
        set({ notifyWhenReplyFinishes }),
      filesPanelCollapsed: false,
      setFilesPanelCollapsed: (filesPanelCollapsed) =>
        set({ filesPanelCollapsed }),
      newChatComposerPosition: COMPOSER_POSITION_DEFAULT,
      setNewChatComposerPosition: (value) =>
        set({ newChatComposerPosition: normaliseComposerPosition(value) }),
      showTurnNavigation: true,
      setShowTurnNavigation: (showTurnNavigation) => set({ showTurnNavigation }),
      richTextPaste: true,
      setRichTextPaste: (richTextPaste) => set({ richTextPaste }),
      temporaryChatByDefault: false,
      setTemporaryChatByDefault: (temporaryChatByDefault) =>
        set({ temporaryChatByDefault }),
    }),
    {
      name: "unsloth_chat_preferences",
      // Each record stores every default, so an old default cannot be told from a choice.
      version: 2,
      migrate: (persisted, version) => {
        if (!persisted || typeof persisted !== "object") return persisted;
        const next: Record<string, unknown> = { ...persisted };
        if (version < 1) next.showInlineEditResponse = true;
        // v1 opened thinking while it streamed by default.
        if (version < 2) {
          if (next.thinkingVisibility === "auto") delete next.thinkingVisibility;
          if (next.collapseThinkingByDefault === false) {
            delete next.collapseThinkingByDefault;
          }
        }
        return next;
      },
      merge: (persisted, current) => {
        const saved = persisted as Partial<ChatPreferencesState> | undefined;
        const legacy = persisted as
          | {
              collapseThinkingByDefault?: unknown;
              collapseToolActivityByDefault?: unknown;
            }
          | undefined;
        return {
          ...current,
          ...normalizeComposerPreferences(saved),
          shareComposerDraft: saved?.shareComposerDraft === true,
          confirmDeleteChats: saved?.confirmDeleteChats ?? true,
          confirmDeleteMessages: saved?.confirmDeleteMessages ?? true,
          alwaysDeleteChatFiles: saved?.alwaysDeleteChatFiles ?? false,
          showResponseModel: saved?.showResponseModel ?? false,
          showLinkPreviews: saved?.showLinkPreviews !== false,
          showReplyTimes: saved?.showReplyTimes === true,
          showGenerationDetails: saved?.showGenerationDetails === true,
          generationStatsUpdates: normaliseGenerationStatsUpdates(
            saved?.generationStatsUpdates,
          ),
          showInlineEditResponse: saved?.showInlineEditResponse ?? true,
          thinkingVisibility: migrateVisibility(
            saved?.thinkingVisibility,
            legacy?.collapseThinkingByDefault,
            DEFAULT_THINKING_VISIBILITY,
          ),
          thinkingDefault: THINKING_DEFAULT_VERSION,
          toolVisibility: migrateVisibility(
            saved?.toolVisibility,
            legacy?.collapseToolActivityByDefault,
            DEFAULT_TOOL_VISIBILITY,
          ),
          foldToolActivityIntoThinking:
            saved?.foldToolActivityIntoThinking ?? false,
          followUpQuestions: saved?.followUpQuestions === true,
          pastedTextMinChars: normalisePastedTextMinChars(
            saved?.pastedTextMinChars,
          ),
          autoScrollWhileGenerating: saved?.autoScrollWhileGenerating ?? true,
          notifyWhenReplyFinishes: saved?.notifyWhenReplyFinishes === true,
          filesPanelCollapsed: saved?.filesPanelCollapsed === true,
          showTurnNavigation: saved?.showTurnNavigation !== false,
          richTextPaste: saved?.richTextPaste !== false,
          temporaryChatByDefault: saved?.temporaryChatByDefault === true,
          newChatComposerPosition: normaliseComposerPosition(
            saved?.newChatComposerPosition,
            (persisted as { newChatComposerAtBottom?: unknown } | undefined)
              ?.newChatComposerAtBottom === true,
          ),
        };
      },
    },
  ),
);

/** After an account record loads: "auto" saved while it was the default takes the new one. */
export function upgradeSyncedThinking(remote: unknown): void {
  const saved = remote as { thinkingVisibility?: unknown; thinkingDefault?: unknown };
  const pending = readPending().chat;
  if (
    saved.thinkingVisibility !== "auto" ||
    typeof saved.thinkingDefault === "number" ||
    pending === true ||
    (pending && pending.includes("thinkingVisibility"))
  )
    return;
  forcePending("chat", ["thinkingVisibility", "thinkingDefault"], () =>
    useChatPreferencesStore.setState({ thinkingVisibility: DEFAULT_THINKING_VISIBILITY }),
  );
}

syncAcrossWindows(useChatPreferencesStore);
// Not in the setter: another window's switch rehydrates, which skips setters.
useChatPreferencesStore.subscribe((state, prev) => {
  if (state.shareComposerDraft && !prev.shareComposerDraft) adoptCurrentDraft();
});
