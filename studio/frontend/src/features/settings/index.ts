// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export { SettingsSection } from "./components/settings-section";
export { SettingsDialogMount } from "./settings-dialog-mount";
export { FullInstallDialog } from "./components/full-install-dialog";
export {
  type JobResult,
  jobOutputLines,
  jobResult,
} from "./tabs/sandbox-tab-state";
export {
  type DownloadTransportMode,
  type DownloadTransportSettings,
  loadDownloadTransportSettings,
  subscribeDownloadTransportSettings,
  updateDownloadTransportSettings,
} from "./api/download-transport";
export { loadEmbeddingModelSettings } from "./api/embedding-model";
export { notifyRendererReady } from "./api/gpu-rendering";
export { updateHubSource } from "./api/hub-settings";
export { loadLanAccess, publishLanUrls } from "./api/lan-access";
export { lanApiUrls } from "./api/lan-access-state";
export { loadMultiModelEnabled } from "./api/multi-model";
export { useKeylessExampleAccess } from "./hooks/use-keyless-example-access";
export { loadOpenAIAutoSwitchSettings } from "./api/openai-auto-switch";
export { listOpenAIModels } from "./api/openai-models";
export {
  loadSystemOneSettings,
  subscribeSystemOneSettings,
  tryFineTuneInDecisionApi,
  updateSystemOneSettings,
} from "./api/systemone";
export { DECISION_MODEL_LABELS } from "./lib/decision-model-labels";
export {
  loadHuggingFaceCacheSettings,
  updateHuggingFaceCacheSettings,
} from "./api/hugging-face-cache";
export type { HuggingFaceCacheSettings } from "./api/hugging-face-cache";
export {
  formatUploadSize,
  getCachedUploadLimitBytes,
  getCachedUploadLimitLabel,
  loadUploadLimitSettings,
  subscribeUploadLimitSettings,
} from "./api/upload-limit";
export {
  loadPersonalization,
  savePersonalization,
} from "./api/personalization";
export {
  isPalette,
  setPalette,
  setTheme,
  usePalette,
  useTheme,
} from "./stores/theme-store";
export {
  DEFAULT_CUSTOMIZATION,
  applyCustomizationToDocument,
  isDefaultCustomization,
  migrateAppearanceMenuDefault,
  migrateShippedSidebarNavDefault,
  prefersReducedMotion,
  sanitizeCustomization,
  sidebarNavAutoAfterChoice,
  sidebarNavRowPinned,
  useAppearanceCustomStore,
} from "./stores/appearance-custom-store";
export type {
  AppearanceCustomization,
  CustomModeColors,
  ReduceMotionSetting,
  SidebarNavItemId,
  SidebarNavItemPref,
} from "./stores/appearance-custom-store";
export { useMonitorOverlayStore } from "./stores/monitor-overlay-store";
export { useEmbeddingModelStore } from "./stores/embedding-model-store";
export { useEmbeddingPinsStore } from "./stores/embedding-pins-store";
export {
  type EmbeddingSwitchResult,
  ejectEmbeddingModel,
  MULTILINGUAL_EMBEDDING_MODEL,
  embeddingModelName,
  embeddingModelOwner,
  switchEmbeddingModel,
} from "./lib/switch-embedding-model";
export {
  applyInterfaceScale,
  stepInterfaceScale,
  useInterfaceScaleStore,
} from "./stores/interface-scale-store";
// The runtime module, not the store, so outside consumers do not pull in zustand.
export {
  NATIVE_MAC_TITLEBAR_HEIGHT_VAR,
  NATIVE_MAC_TRAFFIC_LIGHT_INSET_VAR,
  getAppliedInterfaceZoom,
  subscribeAppliedInterfaceZoom,
} from "./lib/interface-scale-runtime";
export {
  type MonitorFrame,
  useMonitorFrameStore,
} from "./stores/monitor-frame-store";
export type {
  Personalization,
  PersonalizationAppearance,
  PersonalizationProfile,
} from "./api/personalization";
export {
  COMPOSER_INPUT_SELECTOR,
  isImeComposing,
  isSurfaceBackgrounded,
  isSurfaceInForeground,
  triggerShortcut,
  useShortcut,
  useShortcutLabel,
  useShortcutLabels,
  useShortcutAvailable,
} from "./hooks/use-shortcut";
export { useHubSourceNotice } from "./hooks/use-hub-source-notice";
export { Shortcut } from "./components/shortcut";
export {
  currentBinding,
  shortcutMatchingEvent,
  useKeyboardShortcutsStore,
  resolveBindings,
} from "./stores/keyboard-shortcuts-store";
export type { ShortcutId } from "./lib/keyboard-shortcuts";
export { SETTINGS_TABS, useSettingsDialogStore } from "./stores/settings-dialog-store";
export { trainingApiRequestFromPayload } from "./components/training-api-snippets";
export { settingsTabVisible } from "./settings-tab-visibility";
export { DIALOG_SETTINGS_SEARCH_INDEX } from "./dialog-search-index";
export type { SettingsTab } from "./stores/settings-dialog-store";
export { requestSttDownload } from "./stores/stt-download-prompt-store";
export {
  applyDictationDictionary,
  recordRecentDictation,
  resolveModelDictationLanguage,
  sttModelName,
  sttModelVariant,
  useVoiceSettingsStore,
  voiceTtsOptionsKey,
  withSttVariant,
} from "./stores/voice-settings-store";
export type { VoiceTtsOptionValue, VoiceTtsOptionValues } from "./stores/voice-settings-store";
export type { Palette, ResolvedTheme, Theme } from "./stores/theme-store";

export {
  isMacPlatform,
  isModEnter,
  modEnterLabel,
} from "./lib/keyboard-shortcuts";
export {
  type DeveloperModeSettings,
  loadDeveloperModeSettings,
  updateDeveloperModeSettings,
} from "./api/developer-mode";
export { useCopyButton } from "./components/agent-command-block";
