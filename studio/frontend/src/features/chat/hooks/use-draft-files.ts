// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAui } from "@assistant-ui/react";
import { useCallback, useEffect, useRef } from "react";
import { catchUpPhoto } from "../photo-edit";
import { draftFileNow, draftFiles, draftFilesRead, sameFile, unsentFiles } from "../utils/draft-files";
import { refuseSharedFile, rememberSharedAttachment, saveDraftFiles, SHARED_DRAFT_KEY, wasSharedAttachment } from "../utils/composer-draft";
import { draftPasteOf } from "../utils/pasted-text";

const MAX_WAIT_MS = 3000;

export function useDraftFiles(key: string | null, scope: string, attachmentIds: string, onRestoring: (restoring: boolean) => void, onRefused: () => void, queryChat = false): (files: readonly File[]) => void {
  const aui = useAui();
  const latestScope = useRef(scope);
  latestScope.current = scope;
  const latestKey = useRef(key);
  const restored = useRef<string | null>(null);
  const restoring = useRef<{ scope: string } | null>(null);
  const reading = useRef(false);
  const adding = useRef<{ scope: string; files: File[] }>({ scope, files: [] });
  const refused = useRef<File[]>([]);
  const shown = useCallback(
    (savingShared = false) =>
      aui
        .composer()
        .getState()
        .attachments.flatMap((attachment) => {
          const { file } = attachment as { file?: File };
          if (!file || draftPasteOf(file, queryChat) !== undefined) return [];
          if (savingShared) rememberSharedAttachment(file, attachment.id);
          return [file];
        }),
    [aui, queryChat],
  );
  useEffect(
    () => () => {
      restoring.current = null;
    },
    [],
  );
  const save = useCallback(
    (key: string) => void saveDraftFiles(key, unsentFiles(key, shown(key === SHARED_DRAFT_KEY), refused.current)),
    [shown],
  );
  const waitFor = useCallback(
    (files: File[]) => {
      adding.current.files = files;
      onRestoring(reading.current || files.length > 0);
    },
    [onRestoring],
  );
  const add = useCallback(
    (files: readonly File[]) => {
      const scope = latestScope.current;
      refused.current.push(...files.filter((file) => draftPasteOf(file) === undefined));
      waitFor([...adding.current.files, ...files]);
      return Promise.all(
        files.map(async (file) => {
          const added = await aui.composer().addAttachment(file).then(() => true, () => false);
          if (latestScope.current !== scope) return;
          if (added) refused.current = refused.current.filter((other) => other !== file);
          else {
            if (latestKey.current === SHARED_DRAFT_KEY) refuseSharedFile(file);
            onRefused();
          }
          waitFor(adding.current.files.filter((other) => other !== file));
        }),
      );
    },
    [aui, onRefused, waitFor],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: the ids say when the attachments changed
  useEffect(() => {
    latestKey.current = key;
    if (adding.current.scope !== scope) adding.current = { scope, files: [] };
    if (restoring.current?.scope !== scope || key === null) reading.current = false;
    const here = shown();
    waitFor(adding.current.files.filter((file) => !here.some((other) => sameFile(other, file))));
    if (key === null) {
      restored.current = null;
      restoring.current = null;
      return;
    }
    const composer = aui.composer();
    if (!composer.getState().isEditing) return;
    const once = new Set<File>();
    for (const { id, file } of composer.getState().attachments as readonly { id: string; file?: File }[]) {
      if (file && once.has(file)) void composer.attachment({ id }).remove().catch(() => undefined);
      else if (file) once.add(file);
    }
    if (restored.current === scope) {
      save(key);
      return;
    }
    if (restoring.current?.scope === scope) return;
    const run = { scope };
    restoring.current = run;
    restored.current = null;
    const current = () => restoring.current === run && latestScope.current === scope;
    // Only the tab's own cached draft establishes that a retained chip is
    // obsolete. A failed initial read must never be treated as a deletion.
    const cached = draftFilesRead(key);
    const reconcile = key === SHARED_DRAFT_KEY && cached && here.length > 0;
    reading.current = !cached || reconcile;
    waitFor(adding.current.files);
    const timer = window.setTimeout(() => {
      if (!current()) return;
      reading.current = false;
      waitFor(adding.current.files);
    }, MAX_WAIT_MS);
    refused.current = [];
    void draftFiles(key)
      .then(async (files) => {
        window.clearTimeout(timer);
        if (!current()) return;
        if (reconcile) {
          // A replacement may have the same name, size and timestamp. Use
          // identity here, following edits made while this thread was hidden.
          const stale = composer.getState().attachments.filter(({ id, file }) =>
            file && wasSharedAttachment(file, id) && draftPasteOf(file) === undefined &&
            !files.includes(draftFileNow(file) ?? file),
          );
          if (stale.length) {
            await Promise.all(stale.map(({ id }) => composer.attachment({ id }).remove().catch(onRefused)));
            if (!current()) return;
          }
        }
        const here = shown().map((file) => draftFileNow(file) ?? file);
        reading.current = false;
        for (const photo of composer.getState().attachments) void catchUpPhoto(() => aui.composer(), photo).catch(() => undefined);
        return add(files.filter((file) => !here.some((other) => sameFile(other, file))));
      })
      .finally(() => {
        window.clearTimeout(timer);
        if (!current()) return;
        restoring.current = null;
        restored.current = scope;
        save(key);
      });
  }, [key, scope, attachmentIds, aui, shown, save, add, waitFor, onRefused]);
  return useCallback(
    (files) => {
      const key = latestKey.current;
      if (key !== null) void saveDraftFiles(key, files.filter((file) => draftPasteOf(file) === undefined), true);
      void add(files);
    },
    [add],
  );
}
