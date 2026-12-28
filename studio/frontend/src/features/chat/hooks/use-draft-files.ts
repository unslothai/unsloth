// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAui } from "@assistant-ui/react";
import { useCallback, useEffect, useRef } from "react";
import { draftFiles, draftFilesRead, hasDraftFiles, removedDraftFile, sameFile, unsentFiles } from "../utils/draft-files";
import { saveDraftFiles } from "../utils/composer-draft";
import { draftPasteOf } from "../utils/pasted-text";

const MAX_WAIT_MS = 3000;
const draftOwners = new WeakMap<File, string>();

export function useDraftFiles(key: string | null, scope: string, attachmentIds: string, onRestoring: (restoring: boolean) => void, onRefused: () => void, queryChat = false, paused = false, shared = false): (files: readonly File[]) => void {
  const aui = useAui();
  const latestScope = useRef(scope);
  latestScope.current = scope;
  const latestKey = useRef(key);
  const restored = useRef<string | null>(null);
  const restoring = useRef<{ scope: string; adding: boolean; stale: boolean } | null>(null);
  const reading = useRef(false);
  const refreshShared = useRef(false);
  const adding = useRef<{ scope: string; files: File[] }>({ scope, files: [] });
  const refused = useRef<File[]>([]);
  const shown = useCallback(
    () =>
      aui
        .composer()
        .getState()
        .attachments.flatMap((attachment) => {
          const { file } = attachment as { file?: File };
          return file && draftPasteOf(file, queryChat) === undefined ? [file] : [];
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
    (key: string) => {
      const files = unsentFiles(key, shown(), refused.current);
      for (const file of files) draftOwners.set(file, key);
      void saveDraftFiles(key, files);
    },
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
          else onRefused();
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
    if (refreshShared.current && !paused) restored.current = null;
    refreshShared.current = paused && shared;
    if (paused && key && restored.current !== scope && !restoring.current?.adding) reading.current = true;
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
      else if (paused && restored.current !== scope && file && draftOwners.get(file) === key && removedDraftFile(key, file)) {
        void composer.attachment({ id }).remove().catch(() => undefined);
      } else if (file) once.add(file);
    }
    if (restored.current === scope) {
      if (!refreshShared.current) save(key);
      return;
    }
    if (paused) {
      if (!restoring.current?.adding) restoring.current = null;
      else if (shared) restoring.current.stale = true;
      return;
    }
    if (restoring.current?.scope === scope) return;
    const run = { scope, adding: false, stale: false };
    restoring.current = run;
    restored.current = null;
    const current = () => restoring.current === run && latestScope.current === scope;
    const cached = () => composer.getState().attachments.filter(({ file }) =>
      file && draftOwners.get(file) === key,
    );
    reading.current = cached().length > 0 || !draftFilesRead(key) || hasDraftFiles(key);
    waitFor(adding.current.files);
    const timer = window.setTimeout(() => {
      if (!current()) return;
      reading.current = false;
      waitFor(adding.current.files);
    }, MAX_WAIT_MS);
    refused.current = [];
    const restore = () => draftFiles(key)
      .then(async (files) => {
        window.clearTimeout(timer);
        if (!current()) return;
        for (const { id, file } of cached()) {
          if (file && !files.some((other) => sameFile(other, file))) {
            await composer.attachment({ id }).remove().catch(() => undefined);
            if (!current()) return;
          }
        }
        const here = shown();
        reading.current = false;
        run.adding = true;
        for (const file of files) draftOwners.set(file, key);
        return add(files.filter((file) => !here.some((other) => sameFile(other, file))));
      })
      .finally(() => {
        window.clearTimeout(timer);
        if (!current()) return;
        if (run.stale && !refreshShared.current) {
          run.stale = false;
          void restore();
          return;
        }
        restoring.current = null;
        restored.current = scope;
        if (!refreshShared.current) save(key);
      });
    void restore();
  }, [key, scope, paused, shared, attachmentIds, aui, shown, save, add, waitFor]);
  return useCallback(
    (files) => {
      const key = latestKey.current;
      if (key !== null) void saveDraftFiles(key, files.filter((file) => draftPasteOf(file) === undefined), true);
      void add(files);
    },
    [add],
  );
}
