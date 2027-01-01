// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export * from "./api";
export { assetLabel, formatDownloadBytes, sharedFilesNote } from "./required-assets";
export { DownloadManagerPanel } from "./download-manager-panel";
export {
  finishExternalJob,
  startExternalJob,
  updateExternalJob,
} from "./external-jobs";
export {
  DownloadProgressBar,
  type DownloadProgress,
} from "./download-progress-bar";
export {
  DEFAULT_TRANSPORT_MODE,
  DOWNLOAD_KIND,
  DOWNLOAD_KINDS,
  TRANSPORT,
  TRANSPORT_MODES,
  isDownloadKind,
  isTransportMode,
  type DownloadKind,
  type TransportMode,
} from "./constants";
export {
  __resetDownloadManagerForTests,
  clearCompletedInventoryHint,
  downloadManager,
  hydrateDownloadManager,
  jobKeyOf,
  repoKeyOf,
  selectActiveJob,
  subscribeJobListeners,
  useDownloadManagerStore,
  type DownloadManagerController,
  type DownloadPresentation,
  type DownloadRequest,
  type JobListeners,
  type ManagedDownload,
} from "./download-manager-controller";
export {
  useRepoDownload,
  type DownloadJob,
  type DownloadJobProgress,
  type RepoDownloadConfig,
} from "./use-repo-download";
export {
  useStagedDownload,
  type StagedDownloadEntry,
  type StagedDownloadProgress,
} from "./use-staged-download";
export {
  downloadInventoryHintKind,
  scopedVariant,
} from "./download-manager-types";
export {
  pendingDrafterPresentation,
  presentedProgress,
} from "./download-presentation";
export {
  dismissStartToast,
  dismissStartToasts,
  dismissStartToastsForModelSelection,
} from "./start-toast";
export {
  TRANSPORT_MODE_STORAGE_KEY,
  getTransportMode,
  resolveTransportMode,
  useDownloadTransportCapabilities,
  useHttpPartialsResumable,
  useTransportMode,
} from "./transport-preference";
export {
  DOWNLOAD_DIR_STORAGE_KEY,
  setDownloadDir,
  useDownloadDir,
} from "./download-location";
export type { TransportConflictInfo } from "./types";
