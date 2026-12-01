// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { TEXT_ATTACHMENT_EXTENSIONS } from "../../chat/text-attachment-accept.ts";
import { RAG_DOCUMENT_UPLOAD_ACCEPT, RAG_UPLOAD_ACCEPT } from "../types/rag.ts";

// Everything the backend indexes (config.UPLOAD_EXTS), for every scope: chat, project and knowledge base.
export const RAG_SOURCE_UPLOAD_ACCEPT = [
  ...new Set([
    ...RAG_UPLOAD_ACCEPT.split(","),
    ...RAG_DOCUMENT_UPLOAD_ACCEPT.split(","),
    ...TEXT_ATTACHMENT_EXTENSIONS,
  ]),
].join(",");

export const SUPPORTED_SOURCES_HINT =
  "Supported: documents, spreadsheets, slides, e-books, email, text and code files.";

// config.MEDIA_SOURCE_EXTS; chat keeps images and videos as attachments.
export const RAG_MEDIA_SOURCE_EXTENSIONS = [
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".mp4",
  ".mov",
  ".webm",
  ".mkv",
  ".m4v",
] as const;

export const RAG_LIBRARY_UPLOAD_ACCEPT = [
  RAG_SOURCE_UPLOAD_ACCEPT,
  ...RAG_MEDIA_SOURCE_EXTENSIONS,
].join(",");

export const SUPPORTED_LIBRARY_SOURCES_HINT =
  "Supported: documents, spreadsheets, slides, e-books, email, text and code files, images and videos.";

function hasAcceptedExt(name: string, accepted: Set<string>): boolean {
  const dot = name.lastIndexOf(".");
  if (dot <= 0) return false;
  return accepted.has(name.slice(dot).toLowerCase());
}

const ACCEPTED_UPLOAD_EXTS = new Set(RAG_SOURCE_UPLOAD_ACCEPT.split(","));
const ACCEPTED_LIBRARY_EXTS = new Set(RAG_LIBRARY_UPLOAD_ACCEPT.split(","));

// `accept` only filters the picker; a drop can carry anything.
export function isSupportedSourceName(name: string): boolean {
  return hasAcceptedExt(name, ACCEPTED_UPLOAD_EXTS);
}

export function isSupportedLibrarySourceName(name: string): boolean {
  return hasAcceptedExt(name, ACCEPTED_LIBRARY_EXTS);
}

function partitionBy<T>(
  entries: T[],
  nameOf: (entry: T) => string,
  isSupported: (name: string) => boolean,
): { supported: T[]; unsupported: string[] } {
  const supported: T[] = [];
  const unsupported: string[] = [];
  for (const entry of entries) {
    const name = nameOf(entry);
    if (isSupported(name)) supported.push(entry);
    else unsupported.push(name);
  }
  return { supported, unsupported };
}

export function partitionSupported<T>(
  entries: T[],
  nameOf: (entry: T) => string,
): { supported: T[]; unsupported: string[] } {
  return partitionBy(entries, nameOf, isSupportedSourceName);
}

export function partitionLibrarySupported<T>(
  entries: T[],
  nameOf: (entry: T) => string,
): { supported: T[]; unsupported: string[] } {
  return partitionBy(entries, nameOf, isSupportedLibrarySourceName);
}
