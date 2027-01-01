// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export { KnowledgeBaseComposerButton } from "./components/knowledge-base-composer-button";
export {
  KnowledgeBaseDialog,
  KnowledgeBaseManager,
} from "./components/knowledge-base-dialog";
export { LinkedFoldersManager } from "./components/linked-folders-manager";
export { RetrievalSettingsSection } from "./components/retrieval-settings-section";
export { ThreadDocumentsBar } from "./components/thread-documents-bar";
export type { RagDocumentScope } from "./components/use-rag-documents";
export {
  deleteDocument,
  getDocumentFileUrl,
  listAllDocuments,
  listKnowledgeBases,
} from "./api/rag-api";
export {
  failedIngestions,
  filesOutsideProject,
  saveMarkdownAsProjectSource,
} from "./api/save-markdown-source";
export {
  staleDescription,
  toastEmbeddingModelSaved,
  useReembedStore,
} from "./components/reembed-store";
export { useRagAvailabilityStore } from "./api/rag-availability";
export { isLinkedFolderManaged } from "./types/rag";
export type { KnowledgeBase, RagDocument, UploadedDocument } from "./types/rag";
export {
  linkStagedFolders,
  type StagedFolder,
} from "./components/link-staged-folders";
export { ProjectFolderPicker } from "./components/project-folder-picker";
export { RagDocumentTrigger } from "./components/rag-document-trigger";
