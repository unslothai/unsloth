// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAui } from "@assistant-ui/react";
import { useCallback, useEffect, useRef } from "react";
import { draftFiles, keepDraftFiles, sameFile, unsentFiles } from "../utils/draft-files";
import { pastedTextOf } from "../utils/pasted-text";

export function useDraftFiles(key: string | null, scope: string, attachmentIds: string): void {
  const aui = useAui();
  const latestScope = useRef(scope);
  latestScope.current = scope;
  // Until this scope's files are back, the box looks emptier than the draft.
  const restored = useRef<string | null>(null);
  const restoring = useRef<string | null>(null);
  // Turned away for now, as a .zip is before a model with tools loads: kept until the draft is sent.
  const refused = useRef<File[]>([]);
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
  const save = useCallback(
    (key: string) => void keepDraftFiles(key, unsentFiles(key, shown(), refused.current)),
    [shown],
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
      save(key);
      return;
    }
    if (restoring.current === scope) return;
    restoring.current = scope;
    refused.current = [];
    void draftFiles(key)
      .then((files) => {
        if (latestScope.current !== scope) return;
        const here = shown();
        const missing = files.filter((file) => !here.some((other) => sameFile(other, file)));
        return Promise.all(missing.map((file) => composer.addAttachment(file).catch(() => void (latestScope.current === scope && refused.current.push(file)))));
      })
      .finally(() => {
        restoring.current = null;
        if (latestScope.current !== scope) return;
        restored.current = scope;
        save(key);
      });
  }, [key, scope, attachmentIds, aui, shown, save]);
}
