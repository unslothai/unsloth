// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAui } from "@assistant-ui/react";
import { useCallback, useEffect, useRef } from "react";
import { draftFiles, keepDraftFiles, sameFile } from "../utils/draft-files";
import { pastedTextOf } from "../utils/pasted-text";

/**
 * Keeps an unsent message's files with its text: through a reload, and when another chat is opened over it.
 * Pasted text has a draft of its own. `key` is null for a chat that keeps none.
 */
export function useDraftFiles(key: string | null, scope: string, attachmentIds: string): void {
  const aui = useAui();
  const latestScope = useRef(scope);
  latestScope.current = scope;
  // Only what this scope has been given back may be saved over: until then the box looks emptier than the draft.
  const restored = useRef<string | null>(null);
  const restoring = useRef<string | null>(null);
  const shown = useCallback(
    () =>
      aui
        .composer()
        .getState()
        .attachments.flatMap((attachment) => {
          const { file } = attachment as { file?: File };
          return file && pastedTextOf(file) === undefined ? [file] : [];
        }),
    [aui],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: the ids say when the attachments changed
  useEffect(() => {
    const composer = aui.composer();
    if (key === null) {
      restored.current = null;
      return;
    }
    if (!composer.getState().isEditing) return;
    if (restored.current === scope) {
      void keepDraftFiles(key, shown());
      return;
    }
    if (restoring.current === scope) return;
    restoring.current = scope;
    void draftFiles(key)
      .then((files) => {
        if (latestScope.current !== scope) return;
        const here = shown();
        const missing = files.filter((file) => !here.some((other) => sameFile(other, file)));
        // The adapter says itself why a file no longer fits the model.
        return Promise.all(missing.map((file) => composer.addAttachment(file).catch(() => undefined)));
      })
      .finally(() => {
        restoring.current = null;
        if (latestScope.current !== scope) return;
        restored.current = scope;
        void keepDraftFiles(key, shown());
      });
  }, [key, scope, attachmentIds, aui, shown]);
}
