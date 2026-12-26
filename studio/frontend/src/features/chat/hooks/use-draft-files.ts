// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAui } from "@assistant-ui/react";
import { useCallback, useEffect, useRef } from "react";
import { draftFiles, draftFilesRead, keepDraftFiles, sameFile, unsentFiles } from "../utils/draft-files";
import { draftPasteOf } from "../utils/pasted-text";

const MAX_WAIT_MS = 3000;

export function useDraftFiles(key: string | null, scope: string, attachmentIds: string, onRestoring: (restoring: boolean) => void): (files: readonly File[]) => void {
  const aui = useAui();
  const latestScope = useRef(scope);
  latestScope.current = scope;
  const latestKey = useRef(key);
  const restored = useRef<string | null>(null);
  const restoring = useRef<{ scope: string; adding: File[] } | null>(null);
  const refused = useRef<File[]>([]);
  const shown = useCallback(
    () =>
      aui
        .composer()
        .getState()
        .attachments.flatMap((attachment) => {
          const { file } = attachment as { file?: File };
          return file && draftPasteOf(file) === undefined ? [file] : [];
        }),
    [aui],
  );
  useEffect(
    () => () => {
      restoring.current = null;
    },
    [],
  );
  const save = useCallback(
    (key: string) => void keepDraftFiles(key, unsentFiles(key, shown(), refused.current)),
    [shown],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: the ids say when the attachments changed
  useEffect(() => {
    latestKey.current = key;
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
    const waitFor = (run: { adding: File[] }, adding: File[]) => {
      run.adding = adding;
      onRestoring(adding.length > 0);
    };
    if (restoring.current?.scope === scope) {
      const { adding } = restoring.current;
      const here = shown();
      if (adding.length > 0) waitFor(restoring.current, adding.filter((file) => !here.some((other) => sameFile(other, file))));
      return;
    }
    const run = { scope, adding: [] as File[] };
    restoring.current = run;
    const current = () => restoring.current === run && latestScope.current === scope;
    onRestoring(!draftFilesRead(key));
    const timer = window.setTimeout(() => current() && onRestoring(false), MAX_WAIT_MS);
    refused.current = [];
    void draftFiles(key)
      .then((files) => {
        window.clearTimeout(timer);
        if (!current()) return;
        const here = shown();
        const missing = files.filter((file) => !here.some((other) => sameFile(other, file)));
        waitFor(run, missing);
        return Promise.all(
          missing.map((file) =>
            composer
              .addAttachment(file)
              .catch(() => void (current() && refused.current.push(file)))
              .then(() => current() && waitFor(run, run.adding.filter((other) => other !== file))),
          ),
        );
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
  // Puts files back in the composer; one it refuses stays in the draft for the next visit.
  return useCallback(
    (files) => {
      const key = latestKey.current;
      const unsent = files.filter((file) => draftPasteOf(file) === undefined);
      refused.current.push(...unsent);
      if (key !== null) void draftFiles(key).then((saved) => keepDraftFiles(key, [...new Set([...saved, ...unsent])]));
      for (const file of files) {
        void aui.composer().addAttachment(file).then(
          () => void (refused.current = refused.current.filter((other) => other !== file)),
          () => undefined,
        );
      }
    },
    [aui],
  );
}
