// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, getAuthSessionEpoch, getAuthToken } from "@/features/auth";
import type { WallExample } from "@/features/create/example-viewer";
import { type TranslationKey, translate } from "@/i18n";
import { apiUrl } from "@/lib/api-base";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { readLimitedBlob } from "@/lib/read-limited-blob";
import { itemVersion, libraryFileName, libraryFileType } from "./file-name";
import { type DecodedNote, type NoteEncoding, decodeNote } from "./note-text";

export type LibrarySource = "uploaded" | "generated";

export interface LibraryItem {
  id: string;
  versions?: string[];
  name: string;
  fileName?: string;
  source: LibrarySource;
  contentType: string;
  sizeBytes: number | null;
  storageBytes?: number;
  sandboxBytes?: number;
  fingerprint?: string;
  createdAt: number;
  updatedAt: number;
  fileUrl: string;
  threadId: string | null;
  threadTitle: string | null;
  pairId?: string | null;
  projectId?: string | null;
  runId?: string | null;
  textOnly: boolean;
  favorite: boolean;
  folderId: string | null;
  openedAt: number | null;
  model: LibraryModel | null;
  audio?: LibraryAudio | null;
  media?: LibraryMedia | null;
  archived?: boolean;
  unfinished?: boolean;
}

export interface LibraryMedia {
  width: number | null;
  height: number | null;
  durationS: number | null;
  prompt: string;
  promptCut?: boolean;
  promptKey?: string;
  draft?: boolean;
  orderAt?: number | null;
  edited?: boolean;
  hasOriginal?: boolean;
  workflow?: string | null;
  sourceId?: string | null;
  continuedFrom?: string | null;
  joined?: boolean;
  model?: string | null;
  quant?: string | null;
}

export interface LibraryAudio {
  workflow: string;
  /** A stem id for Separate; "output", "variation" or "edit" otherwise. */
  role: string | null;
  groupId: string | null;
  durationS: number | null;
  model: string;
  mode: string | null;
  variation: number | null;
  voiceName?: string | null;
  style?: string | null;
  sourceClipId?: string | null;
}

export interface LibraryModel {
  path: string;
  origin: "training" | "exported";
  exportType: "lora" | "merged" | "gguf";
  baseModel: string | null;
}

export interface LibraryFolder {
  id: string;
  name: string;
  parentId: string | null;
  createdAt: number;
  updatedAt: number;
}

export interface LibraryDisk {
  totalBytes: number;
  freeBytes: number;
  sources?: string[];
}

export interface LibrarySnapshot {
  items: LibraryItem[];
  folders: LibraryFolder[];
  disk?: LibraryDisk | null;
  /** Bytes no item lists, by source (audio: voices, recordings, transcripts). */
  unlistedBytes?: Record<string, number>;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function ensureOk(response: Response): Promise<Response> {
  if (!response.ok) throw new Error(await readFastApiError(response));
  return response;
}

function jsonInit(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

let kept: { epoch: number; etag: string; library: LibrarySnapshot } | null = null;

/** An unchanged list is not sent again. Its `disk` may then be old: `whole` reads it all. */
export async function getLibrary({ whole = false } = {}): Promise<LibrarySnapshot> {
  const epoch = getAuthSessionEpoch();
  if (kept?.epoch !== epoch) kept = null;
  const last = whole ? null : kept;
  const response = await authFetch("/api/library", last ? { headers: { "If-None-Match": last.etag } } : undefined);
  if (last && response.status === 304) return last.library;
  await ensureOk(response);
  const library: LibrarySnapshot = await response.json();
  const etag = response.headers.get("ETag");
  if (getAuthSessionEpoch() === epoch) kept = etag ? { epoch, etag, library } : null;
  return library;
}

export async function getLibraryFavorites(): Promise<string[]> {
  const response = await ensureOk(await authFetch("/api/library/favorites"));
  return ((await response.json()) as { ids: string[] }).ids;
}

const writeQueues = new Map<string, Promise<void>>();

function sameSession(epoch: number, message: TranslationKey): () => void {
  return () => {
    if (getAuthSessionEpoch() !== epoch) throw new Error(translate(message));
  };
}

/** A retry never goes out under a different account than the original. */
function sendWrite(input: string, init: RequestInit): Promise<Response> {
  return authFetch(input, init, {
    beforeRetry: sameSession(getAuthSessionEpoch(), "library.toast.signedOutBeforeSave"),
  });
}

/** Serializes writes per target and per session, so a quick second change never lands first. */
function inOrder(target: string, send: (check: () => void) => Promise<Response>): Promise<void> {
  const epoch = getAuthSessionEpoch();
  const key = `${epoch}:${target}`;
  const request = (writeQueues.get(key) ?? Promise.resolve())
    .catch(() => {})
    .then(async () => {
      const check = sameSession(epoch, "library.toast.signedOutBeforeSave");
      check();
      await ensureOk(await send(check));
    });
  writeQueues.set(key, request);
  const settle = () => {
    if (writeQueues.get(key) === request) writeQueues.delete(key);
  };
  request.then(settle, settle);
  return request;
}

export function updateLibraryItem(
  id: string,
  patch: { name?: string; favorite?: boolean; folderId?: string | null },
): Promise<void> {
  return inOrder(`item:${id}`, (check) =>
    authFetch("/api/library/items", jsonInit("PATCH", { id, ...patch }), { beforeRetry: check }),
  );
}

export async function fullPrompt({ id, media }: LibraryItem): Promise<string> {
  if (!media?.promptCut) return media?.prompt.trim() ?? "";
  const response = await ensureOk(
    await authFetch(`/api/library/items/prompt?${new URLSearchParams({ id })}`),
  );
  return ((await response.json()) as { prompt: string }).prompt;
}

export async function markLibraryItemOpened(id: string): Promise<void> {
  await ensureOk(await sendWrite("/api/library/items/opened", jsonInit("POST", { id })));
}

export async function addLibraryItemToProject(
  id: string,
  projectId: string,
): Promise<{ already: boolean }> {
  const response = await ensureOk(
    await sendWrite("/api/library/items/project", jsonInit("POST", { id, projectId })),
  );
  return response.json();
}

export async function revealLibraryItem(id: string): Promise<void> {
  await ensureOk(await sendWrite("/api/library/items/reveal", jsonInit("POST", { id })));
}

export interface LibraryLocation {
  key: "uploads" | "images" | "videos" | "audio" | "fineTunes" | "exports";
  path: string;
  movable?: boolean;
  custom?: boolean;
  available?: boolean;
  disk?: LibraryDisk | null;
  device?: string | null;
}

export async function getLibraryLocations(): Promise<LibraryLocation[]> {
  const response = await ensureOk(await authFetch("/api/library/locations"));
  return (await response.json()).locations;
}

export async function revealLibraryLocation(key: LibraryLocation["key"]): Promise<void> {
  await ensureOk(await sendWrite("/api/library/locations/reveal", jsonInit("POST", { key })));
}

export async function moveLibraryLocation(
  key: LibraryLocation["key"],
  path: string | null,
): Promise<{ locations: LibraryLocation[]; leftBehind: string | null }> {
  const response = await ensureOk(
    await sendWrite("/api/library/locations/move", jsonInit("POST", { key, path })),
  );
  const body = await response.json();
  return { locations: body.locations, leftBehind: body.leftBehind ?? null };
}

export async function deleteLibraryItem(id: string, fingerprint?: string): Promise<string[]> {
  const response = await ensureOk(
    await sendWrite("/api/library/items/delete", jsonInit("POST", { id, fingerprint })),
  );
  // A desktop app can be newer than the backend it opens.
  return ((await response.json()) as { versions?: string[] }).versions ?? [id];
}

export interface LibraryUploadBatch {
  files?: File[];
  nativePathLeases?: string[];
  sessionEpoch?: number;
}

export const MAX_LIBRARY_UPLOAD_BYTES = 512 * 1024 * 1024;
// Starlette's form parser caps files per request (Request.form max_files).
const MAX_LIBRARY_UPLOAD_FILES = 1000;
// And caps other fields (max_fields): the leases, with room for folderId.
const MAX_LEASES_PER_REQUEST = 999;

function uploadGroups(files: File[]): File[][] {
  const groups: File[][] = [];
  let bytes = Infinity;
  for (const file of files) {
    if (
      bytes + file.size > MAX_LIBRARY_UPLOAD_BYTES ||
      (groups.at(-1)?.length ?? 0) >= MAX_LIBRARY_UPLOAD_FILES
    ) {
      groups.push([]);
      bytes = 0;
    }
    groups[groups.length - 1]!.push(file);
    bytes += file.size;
  }
  return groups;
}

export async function uploadLibraryFiles(
  batch: LibraryUploadBatch,
  folderId: string | null,
): Promise<string[]> {
  const files = batch.files ?? [];
  const tooLarge = files.find((file) => file.size > MAX_LIBRARY_UPLOAD_BYTES);
  if (tooLarge) throw new Error(translate("library.toast.uploadTooLarge", { name: tooLarge.name }));
  const leases = batch.nativePathLeases ?? [];
  const requests: FormData[] = uploadGroups(files).map((group) => {
    const form = new FormData();
    for (const file of group) form.append("files", file, file.name);
    return form;
  });
  for (let start = 0; start < leases.length; start += MAX_LEASES_PER_REQUEST) {
    const form = new FormData();
    for (const lease of leases.slice(start, start + MAX_LEASES_PER_REQUEST)) {
      form.append("nativePathLeases", lease);
    }
    requests.push(form);
  }
  if (requests.length === 0) requests.push(new FormData());
  const check = sameSession(
    batch.sessionEpoch ?? getAuthSessionEpoch(),
    "library.toast.signedOutBeforeUpload",
  );
  const ids: string[] = [];
  for (const form of requests) {
    check();
    if (folderId) form.append("folderId", folderId);
    const response = await ensureOk(
      await authFetch("/api/library/uploads", { method: "POST", body: form }, { beforeRetry: check }),
    );
    ids.push(...((await response.json()) as { ids: string[] }).ids);
  }
  return ids;
}

export async function writeLibraryText(
  itemId: string,
  text: string,
  encoding: NoteEncoding,
): Promise<void> {
  const uploadId = itemId.replace(/^upload:/, "");
  await ensureOk(
    await sendWrite(
      `/api/library/uploads/${encodeURIComponent(uploadId)}/text`,
      jsonInit("PUT", { text, encoding }),
    ),
  );
}

export async function createLibraryFolder(
  name: string,
  parentId: string | null,
): Promise<LibraryFolder> {
  const response = await ensureOk(
    await sendWrite("/api/library/folders", jsonInit("POST", { name, parentId })),
  );
  return response.json();
}

export function updateLibraryFolder(
  id: string,
  patch: { name?: string; parentId?: string | null },
): Promise<void> {
  return inOrder(`folder:${id}`, (check) =>
    authFetch(`/api/library/folders/${encodeURIComponent(id)}`, jsonInit("PATCH", patch), {
      beforeRetry: check,
    }),
  );
}

export function deleteLibraryFolder(id: string): Promise<void> {
  return inOrder(`folder:${id}`, (check) =>
    authFetch(`/api/library/folders/${encodeURIComponent(id)}`, { method: "DELETE" }, {
      beforeRetry: check,
    }),
  );
}

export class LibraryFileTooLarge extends Error {}

export type LibraryExample = Pick<WallExample, "id" | "name" | "src" | "bytes">;

export async function libraryExampleFile(example: LibraryExample, budget: number): Promise<File> {
  const response = await fetch(example.src);
  if (!response.ok) throw new Error(translate("library.toast.downloadFailed", { name: example.name }));
  const blob = await readLimitedBlob(response, budget);
  if (!blob) throw new LibraryFileTooLarge(example.name);
  return new File([blob], `${example.id}.webp`, { type: "image/webp" });
}

export async function fetchLibraryBlob(
  item: LibraryItem,
  type: string,
  maxBytes = Infinity,
  signal?: AbortSignal,
): Promise<Blob> {
  const response = await ensureOk(await authFetch(item.fileUrl, { signal }));
  const blob = await readLimitedBlob(response, maxBytes);
  if (!blob) {
    throw new LibraryFileTooLarge(item.name);
  }
  return blob.type === type ? blob : new Blob([blob], { type });
}

export async function fetchLibraryStreamUrl(item: LibraryItem): Promise<string> {
  const params = new URLSearchParams({ id: item.id });
  const response = await ensureOk(await authFetch(`/api/library/items/stream-url?${params}`));
  const { url } = (await response.json()) as { url?: string };
  if (!url) throw new Error(translate("library.toast.noMediaLink"));
  return apiUrl(url);
}

export async function fetchLibraryPeaks(
  item: LibraryItem,
): Promise<{ peaks: number[]; seconds: number }> {
  const params = new URLSearchParams({ id: item.id });
  const response = await ensureOk(await authFetch(`/api/library/items/peaks?${params}`));
  return response.json();
}

export async function fetchLibraryThumbnail(
  item: LibraryItem,
  signal?: AbortSignal,
): Promise<Blob> {
  const params = new URLSearchParams({ id: item.id, v: itemVersion(item) });
  const response = await ensureOk(await authFetch(`/api/library/items/thumbnail?${params}`, { signal }));
  return response.blob();
}

export async function fetchLibraryText(
  item: LibraryItem,
  maxBytes: number,
): Promise<DecodedNote & { truncated: boolean }> {
  const response = await ensureOk(await authFetch(item.fileUrl));
  const reader = response.body?.getReader();
  if (!reader) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    const truncated = bytes.length > maxBytes;
    return { ...decodeNote(bytes.subarray(0, maxBytes), truncated), truncated };
  }
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let read = 0;
  let truncated = false;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (read + value.length > maxBytes) {
      chunks.push(value.subarray(0, maxBytes - read));
      truncated = true;
      void reader.cancel();
      break;
    }
    chunks.push(value);
    read += value.length;
  }
  const bytes = new Uint8Array(await new Blob(chunks).arrayBuffer());
  return { ...decodeNote(bytes, truncated), truncated };
}

export async function libraryDownloadUrl(item: LibraryItem): Promise<string> {
  const path = `/api/library/items/download?${new URLSearchParams({ id: item.id })}`;
  await ensureOk(await authFetch(path, { method: "HEAD" }));
  const token = getAuthToken();
  return apiUrl(token ? `${path}&token=${encodeURIComponent(token)}` : path);
}

export async function libraryItemFile(item: LibraryItem, maxBytes = Infinity): Promise<File> {
  const name = libraryFileName(item);
  const type = libraryFileType(name, item.textOnly ? "text/plain" : item.contentType);
  return new File([await fetchLibraryBlob(item, type, maxBytes)], name, { type });
}
