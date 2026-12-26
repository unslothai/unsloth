// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import Dexie, { type EntityTable } from "dexie";
import { DRAFT_FILES_DATABASE } from "../../../lib/account-transition.ts";
import { createPastedTextFile, pastedTextOf } from "./pasted-text.ts";
import { type DocumentAnnotations, annotationsOfFile, createAnnotationsFile } from "./document-annotations.ts";
import { type ProjectPlace, projectPlaceOf, withProjectPlace } from "./project-files.ts";

type SavedFiles = { key: string; savedAt: number; files: SavedFile[] };
type SavedFile = { pasted?: string; file?: File; bytes?: ArrayBuffer; name: string; type: string; lastModified: number; annotations?: DocumentAnnotations; projectPlace?: ProjectPlace };

const MAX_BYTES = 200 * 1024 * 1024;
const MAX_DRAFTS = 20;
/** Keys of queued prompts, which the draft limit neither counts nor removes. */
export const QUEUED_FILES_PREFIX = "queued:";

type Database = Dexie & { drafts: EntityTable<SavedFiles, "key"> };
let database: Database | undefined;

function drafts(): Database["drafts"] {
  if (!database) {
    database = new Dexie(DRAFT_FILES_DATABASE) as Database;
    database.version(1).stores({ drafts: "key, savedAt" });
  }
  return database.drafts;
}

const kept = new Map<string, readonly File[]>();
let writes: Promise<unknown> = Promise.resolve();

export function draftFilesRead(key: string): boolean {
  return kept.has(key);
}

export async function savedDraftFiles(key: string, orThrow = false): Promise<File[]> {
  try {
    const saved = await drafts().get(key);
    return (saved?.files ?? []).map(({ pasted, file, bytes, name, type, lastModified, annotations, projectPlace }) => {
      if (pasted !== undefined) return createPastedTextFile(pasted, lastModified);
      if (annotations) return createAnnotationsFile(annotations);
      return withProjectPlace(file ?? new File([bytes ?? ""], name, { type, lastModified }), projectPlace);
    });
  } catch (error) {
    if (orThrow) throw error;
    return [];
  }
}

export async function draftFiles(key: string): Promise<readonly File[]> {
  const mine = kept.get(key);
  if (mine) return mine;
  const files = await savedDraftFiles(key);
  if (!kept.has(key)) kept.set(key, files);
  return kept.get(key)!;
}

/** Whether every saved file is one this tab has: another tab may have saved others since. */
export async function savedFilesAreOurs(key: string): Promise<boolean> {
  await draftFiles(key);
  await writes;
  try {
    const saved = await savedDraftFiles(key, true);
    return saved.every((file) => kept.get(key)?.some((ours) => sameFile(ours, file)));
  } catch {
    // Without a store no tab can have saved any.
    return typeof indexedDB === "undefined";
  }
}

export function unsentFiles(key: string, shown: readonly File[], refused: readonly File[]): File[] {
  const saved = kept.get(key) ?? [];
  return [...shown, ...refused.filter((file) => saved.includes(file) && !shown.some((other) => sameFile(other, file)))];
}

export function keepDraftFiles(key: string, files: readonly File[]): Promise<void> {
  const before = kept.get(key);
  if (before?.length === files.length && files.every((file, index) => sameFile(file, before[index]!))) return writes as Promise<void>;
  kept.set(key, files);
  let bytes = 0;
  // A queued message needs all its files and the trailing attachment metadata to reload.
  const fitting = key.startsWith(QUEUED_FILES_PREFIX) ? files : files.filter((file) => (bytes += file.size) <= MAX_BYTES);
  const write = writes.then(async () => {
    if (kept.get(key) !== files) return;
    const table = drafts();
    if (fitting.length === 0) return table.delete(key);
    const put = async (body: (file: File) => Promise<Pick<SavedFile, "file" | "bytes">>) =>
      table.put({
        key,
        savedAt: Date.now(),
        files: await Promise.all(
          fitting.map(async (file) => {
            const { name, type, lastModified } = file;
            const pasted = pastedTextOf(file);
            if (pasted !== undefined) return { name, type, lastModified, pasted };
            return { name, type, lastModified, annotations: annotationsOfFile(file), projectPlace: projectPlaceOf(file), ...(await body(file)) };
          }),
        ),
      });
    await put(async (file) => ({ file })).catch(() => put(async (file) => ({ bytes: await file.arrayBuffer() })));
    const keys = await table.orderBy("savedAt").reverse().primaryKeys();
    const old = keys.filter((saved) => !saved.startsWith(QUEUED_FILES_PREFIX)).slice(MAX_DRAFTS);
    if (old.length > 0) await table.bulkDelete(old);
  });
  writes = write.catch(() => undefined);
  return writes as Promise<void>;
}

export async function addDraftFiles(key: string, files: readonly File[]): Promise<void> {
  await draftFiles(key);
  await keepDraftFiles(key, [...new Set([...kept.get(key)!, ...files])]);
}

export function moveDraftFiles(files: readonly File[], from: string, to: string): void {
  const moved = files.filter((file) => projectPlaceOf(file)?.sessionId === from);
  for (const file of moved) withProjectPlace(file, { ...projectPlaceOf(file)!, sessionId: to });
  for (const [key, saved] of [...kept]) {
    if (!saved.some((file) => moved.includes(file))) continue;
    kept.delete(key);
    void keepDraftFiles(key, saved);
  }
}

export async function dropUnusedQueuedFiles(savedBefore: number, usedKeys: () => ReadonlySet<string>): Promise<void> {
  try {
    const keys = await drafts().where("savedAt").below(savedBefore).primaryKeys();
    const used = usedKeys();
    await drafts().bulkDelete(keys.filter((key) => key.startsWith(QUEUED_FILES_PREFIX) && !used.has(key)));
  } catch {
    // The next start tries again.
  }
}

export function sameFile(a: File, b: File): boolean {
  if (a === b) return true;
  const marks = annotationsOfFile(a);
  if (marks || annotationsOfFile(b)) return JSON.stringify(marks) === JSON.stringify(annotationsOfFile(b));
  return a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;
}
