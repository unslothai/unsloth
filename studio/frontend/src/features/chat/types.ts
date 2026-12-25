// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ModelType = "base" | "lora" | "model1" | "model2";

export type ChatView =
  | {
      mode: "project";
      projectId: string;
    }
  | {
      mode: "single";
      threadId?: string;
      newThreadNonce?: string;
      projectId?: string | null;
    }
  | { mode: "compare"; pairId: string; projectId?: string | null };

export type ProjectMemoryMode = "default" | "project_only" | "off";

export interface ProjectRecord {
  id: string;
  name: string;
  instructions?: string;
  mcpServerIds?: string[] | null;
  /** name -> on. A skill that is not listed follows its global switch. */
  skillChoices?: Record<string, boolean>;
  folderSkills?: boolean;
  rootPath?: string | null;
  sandboxPath?: string | null;
  workingFolder?: string | null;
  workingFolderStatus?: "ok" | "missing" | "replaced" | null;
  workingFolderDisplay?: string | null;
  workingFolderBranch?: string | null;
  sandboxWorkingFolder?: boolean;
  memoryMode?: ProjectMemoryMode;
  archived: boolean;
  createdAt: number;
  updatedAt: number;
  lastActivityAt?: number | null;
}

/** A skill's null puts it back to its switch in Settings; the names left out stay as they are. */
export type ProjectPatch = Omit<Partial<ProjectRecord>, "skillChoices"> & {
  skillChoices?: Record<string, boolean | null>;
  /** The folder a `folderSkills` yes was given for. */
  folderSkillsFor?: string | null;
};

export interface MovedFiles {
  kept: string[];
  renamed: Record<string, string>;
  ownFolder: boolean;
}

export interface ThreadRecord {
  id: string;
  title: string;
  modelType: ModelType;
  modelId?: string;
  modelGgufVariant?: string | null;
  pairId?: string;
  projectId?: string | null;
  archived: boolean;
  createdAt: number;
  updatedAt?: number;
  /** OpenAI shell container from a prior response; cleared on `container_invalidated`. */
  openaiCodeExecContainerId?: string | null;
  /** Anthropic code_execution container from a prior response; cleared on `container_invalidated`. */
  anthropicCodeExecContainerId?: string | null;
  forkedFromThreadId?: string | null;
  forkedFromMessageId?: string | null;
  /** Null on forks made before the column existed, which show no divider. */
  forkBoundaryMessageId?: string | null;
  forkTitleBase?: string | null;
  modifiedAt?: number | null;
  /** The scheduled task whose run made this chat (server-set). */
  scheduledTaskId?: string | null;
  sleepUntil?: number | null;
  sleepEvent?: "run" | null;
  /** Sent only when creating the chat, so memory is off before its first reply; never returned. */
  memoryOff?: boolean;
  /** this chat's own settings, applied when it is opened; absent means the global ones. */
  settings?:
    | import("./utils/thread-scoped-settings").ThreadScopedSettings
    | null;
}

export interface MessageRecord {
  id: string;
  threadId: string;
  parentId?: string | null;
  role: import("@assistant-ui/react").ThreadMessage["role"];
  content: import("@assistant-ui/react").ThreadMessage["content"];
  attachments?: import("@assistant-ui/react").ThreadMessage["attachments"];
  metadata?: Record<string, unknown>;
  createdAt: number;
}

export interface ParsedConversation {
  title: string;
  threadId: string;
  messages: MessageRecord[];
  branchHeadId?: string;
  archived?: boolean;
  createdAt?: number;
  importId?: string;
  sourceIds?: Map<string, string>;
  project?: { id: string; name: string };
  thread?: Partial<Omit<ThreadRecord, "id" | "title" | "archived">>;
}
