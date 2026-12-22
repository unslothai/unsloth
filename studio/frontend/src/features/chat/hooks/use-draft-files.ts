// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAui } from "@assistant-ui/react";
import { useCallback, useEffect, useRef } from "react";
import { draftFiles, draftFilesRead, keepDraftFiles, sameFile, unsentFiles } from "../utils/draft-files";
import { pastedTextOf } from "../utils/pasted-text";

// Storage that never answers must not hold Send for good.
const MAX_WAIT_MS = 3000;

/** `onRestoring` is told while the draft's files are on their way back, for Send to wait. */
export function useDraftFiles(key: string | null, scope: string, attachmentIds: string, onRestoring: (restoring: boolean) => void): void {
  const aui = useAui();
  const latestScope = useRef(scope);
  latestScope.current = scope;
  // Until this scope's files are back, the box looks emptier than the draft.
  const restored = useRef<string | null>(null);
  const restoring = useRef<{ scope: string } | null>(null);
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
      restoring.current = null;
      onRestoring(false);
      return;
    }
    if (!composer.getState().isEditing) return;
    if (restored.current === scope) {
      save(key);
      return;
    }
    if (restoring.current?.scope === scope) return;
    const run = { scope };
    restoring.current = run;
    const current = () => restoring.current === run && latestScope.current === scope;
    onRestoring(!draftFilesRead(key));
    const timer = window.setTimeout(() => current() && onRestoring(false), MAX_WAIT_MS);
    refused.current = [];
    void draftFiles(key)
      .then((files) => {
        if (!current()) return;
        const here = shown();
        const missing = files.filter((file) => !here.some((other) => sameFile(other, file)));
        return Promise.all(missing.map((file) => composer.addAttachment(file).catch(() => void (current() && refused.current.push(file)))));
      })
      .finally(() => {
        window.clearTimeout(timer);
        if (!current()) return;
        restoring.current = null;
        onRestoring(false);
        restored.current = scope;
        save(key);
      });
  }, [key, scope, attachmentIds, aui, shown, save, onRestoring]);
}
