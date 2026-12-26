// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const MAX_OPEN_DOCUMENT_ARCHIVE_BYTES = 50 * 1024 * 1024;
export const MAX_OPEN_DOCUMENT_XML_BYTES = 10 * 1024 * 1024;

export const OPEN_DOCUMENT_ATTACHMENT_EXTENSIONS = ".ods,.odt";

export function isOpenDocumentAttachmentName(filename: string): boolean {
  const lower = filename.toLowerCase();
  return OPEN_DOCUMENT_ATTACHMENT_EXTENSIONS.split(",").some((extension) =>
    lower.endsWith(extension),
  );
}

export const RTF_ATTACHMENT_EXTENSIONS = ".rtf";

export function isRtfAttachmentName(filename: string): boolean {
  return filename.toLowerCase().endsWith(RTF_ATTACHMENT_EXTENSIONS);
}

// RAG_DOCUMENT_UPLOAD_ACCEPT minus browser-read types and the lists above; spelled out so this module stays a chat-barrel leaf.
export const SERVER_DOCUMENT_ATTACHMENT_EXTENSIONS = [
  ".doc,.docm,.dotx,.dotm,.xls,.xlt,.xltx,.xltm,.ppt,.pps,.pptm,.potx,.potm,.ppsx,.ppsm",
  ".odp,.ott,.ots,.otp,.msg,.eml,.mht,.mhtml,.epub,.xhtml,.xht",
].join(",");
// RAG's MAX_UPLOAD_BYTES.
export const MAX_SERVER_DOCUMENT_BYTES = 200 * 1024 * 1024;

export function isServerDocumentAttachmentName(name: string): boolean {
  const lower = name.toLowerCase();
  return SERVER_DOCUMENT_ATTACHMENT_EXTENSIONS.split(",").some((ext) =>
    lower.endsWith(ext),
  );
}

/** Types the backend parser reads: a sent one holds the extracted text, not the file. */
export function isServerReadAttachmentName(name: string): boolean {
  return (
    isServerDocumentAttachmentName(name) || isOpenDocumentAttachmentName(name) || isRtfAttachmentName(name)
  );
}

// Matched by extension only: their MIME types are missing or shared with unrelated files.
// Keep in sync with TOOL_ONLY_ATTACHMENT_EXTS in native_path_policy.rs.
export const TOOL_ONLY_ATTACHMENT_EXTENSIONS = [
  ".parquet,.feather,.arrow,.orc,.dta,.sas7bdat,.xpt,.mat,.npy,.npz,.safetensors",
  ".sqlite,.sqlite3,.db,.gpkg,.mbtiles,.duckdb",
  ".zip,.jar,.whl,.apk,.tar,.gz,.tgz,.bz2,.tbz2,.tbz,.xz,.txz,.lzma",
  ".epub,.mobi,.fb2,.cbz,.xps,.oxps,.docm,.dotx,.dotm,.potx,.potm,.ppsm,.odp,.odg,.vsdx",
  ".stl,.3mf,.ply,.glb,.kmz,.ttf,.otf,.ttc,.woff",
  ".psd,.ico,.icns,.cur,.tga,.dds,.pcx,.ppm,.pgm,.pbm,.pnm,.qoi,.jp2,.j2k,.xbm,.xpm,.sgi,.fits",
].join(",");

const toolOnlyFiles = new WeakSet<File>();

/** Only the python tool can open this file, from a copy on the server that a temporary chat never makes. */
export function markToolOnlyFile(file: File): void {
  toolOnlyFiles.add(file);
}

export function isToolOnlyFile(file: File): boolean {
  return toolOnlyFiles.has(file);
}

export function temporaryChatRefusal(name: string): string {
  return `Temporary chats save no files, so the python tool cannot open ${name}.`;
}

export function isToolOnlyAttachmentName(name: string): boolean {
  const lower = name.toLowerCase();
  return TOOL_ONLY_ATTACHMENT_EXTENSIONS.split(",").some((ext) =>
    lower.endsWith(ext),
  );
}
