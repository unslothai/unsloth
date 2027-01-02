// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { adoptCurrentDraft } from "../utils/composer-draft.ts";
import { persist } from "zustand/middleware";
import { accountTransitionPending } from "../../../lib/account-transition.ts";
import { syncAcrossWindows } from "../../../lib/sync-across-windows.ts";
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
  /** Chime when a reply finishes, in view or not. */
  chimeWhenReplyFinishes: boolean;
  setChimeWhenReplyFinishes: (value: boolean) => void;
  /** System notification when a tool or the browser agent waits on Allow / Deny in the background. */
  notifyWhenApprovalNeeded: boolean;
  setNotifyWhenApprovalNeeded: (value: boolean) => void;
  /** Chime when a tool or the browser agent waits on Allow / Deny, in view or not. */
  chimeWhenApprovalNeeded: boolean;
  setChimeWhenApprovalNeeded: (value: boolean) => void;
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

/** A tab from before these settings saves without them: missing is not off. */
function savedAlert(
  key: "chimeWhenReplyFinishes" | "notifyWhenApprovalNeeded" | "chimeWhenApprovalNeeded",
  saved: Partial<ChatPreferencesState> | undefined,
  current: ChatPreferencesState,
): boolean {
  return saved && !(key in saved) ? current[key] : saved?.[key] === true;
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
      chimeWhenReplyFinishes: false,
      setChimeWhenReplyFinishes: (chimeWhenReplyFinishes) =>
        set({ chimeWhenReplyFinishes }),
      notifyWhenApprovalNeeded: false,
      setNotifyWhenApprovalNeeded: (notifyWhenApprovalNeeded) =>
        set({ notifyWhenApprovalNeeded }),
      chimeWhenApprovalNeeded: false,
      setChimeWhenApprovalNeeded: (chimeWhenApprovalNeeded) =>
        set({ chimeWhenApprovalNeeded }),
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
      // v0 stored the old off default for everyone, so it cannot tell a choice from the default.
      version: 1,
      migrate: (persisted, version) =>
        version < 1 && persisted && typeof persisted === "object"
          ? { ...persisted, showInlineEditResponse: true }
          : persisted,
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
          chimeWhenReplyFinishes: savedAlert("chimeWhenReplyFinishes", saved, current),
          notifyWhenApprovalNeeded: savedAlert("notifyWhenApprovalNeeded", saved, current),
          chimeWhenApprovalNeeded: savedAlert("chimeWhenApprovalNeeded", saved, current),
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

syncAcrossWindows(useChatPreferencesStore);
// Put back what such a tab left out, or a reload forgets it. Not during an account switch: that is another user's.
// Without browser storage there is no `persist`.
useChatPreferencesStore.persist?.onFinishHydration((state) => {
  if (!(state.chimeWhenReplyFinishes || state.notifyWhenApprovalNeeded || state.chimeWhenApprovalNeeded)) return;
  const { name = "", storage } = useChatPreferencesStore.persist.getOptions();
  const stored = storage?.getItem(name) as { state?: object } | null | undefined;
  // The newest of these settings, so any tab that left one out is missing it.
  if (stored?.state && !("chimeWhenReplyFinishes" in stored.state) && !accountTransitionPending()) {
    useChatPreferencesStore.setState({});
  }
});
// Not in the setter: another window's switch rehydrates, which skips setters.
useChatPreferencesStore.subscribe((state, prev) => {
  if (state.shareComposerDraft && !prev.shareComposerDraft) adoptCurrentDraft();
});
