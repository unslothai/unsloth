// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";
import { type IndexJob, terminalJobStatus, type UploadedDocument } from "../types/rag";
import {
  announceProjectSourcesUpdated,
  getJob,
  invalidateProjectSources,
  isRagClientError,
  listAllDocuments,
  uploadProjectDocument,
} from "./rag-api";

// Windows reserves these device names with any extension; ¹²³ count as digits.
const RESERVED_DEVICE_NAME =
  /^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])$/i;
// Filesystems cap names in bytes, not characters.
const MAX_STEM_BYTES = 180;

function clampToBytes(text: string, maxBytes: number): string {
  const encoder = new TextEncoder();
  if (encoder.encode(text).length <= maxBytes) return text;
  let used = 0;
  let out = "";
  for (const char of text) {
    const size = encoder.encode(char).length;
    if (used + size > maxBytes) break;
    used += size;
    out += char;
  }
  return out;
}

export function projectSourceFileName(title: string): string {
  const stem = clampToBytes(
    Array.from(title, (char) => {
      const code = char.codePointAt(0) ?? 0;
      if (code < 0x20 || code === 0x7f) return " ";
      if (code >= 0xd800 && code <= 0xdfff) return "";
      return "\\/:*?\"<>|".includes(char) ? "_" : char;
    })
      .join("")
      .replace(/\s+/g, " ")
      .trim(),
    MAX_STEM_BYTES,
  )
    .replace(/[\s.]+$/, "");
  if (!/[A-Za-z0-9]/.test(stem)) return "chat.md";
  // Windows matches device names before the first dot.
  const dot = stem.indexOf(".");
  const head = dot === -1 ? stem : stem.slice(0, dot);
  return RESERVED_DEVICE_NAME.test(head)
    ? `${head}_${stem.slice(head.length)}.md`
    : `${stem}.md`;
}

const INGEST_POLL_MS = 2_000;
const INGEST_POLL_ATTEMPTS = 150;

export async function watchIngestion(
  projectId: string,
  jobId: string,
  filename: string,
): Promise<void> {
  for (let attempt = 0; attempt < INGEST_POLL_ATTEMPTS; attempt++) {
    await new Promise((resolve) => setTimeout(resolve, INGEST_POLL_MS));
    let job: IndexJob;
    try {
      job = await getJob(jobId);
    } catch {
      return;
    }
    const terminal = terminalJobStatus(job.status);
    if (!terminal) continue;
    if (terminal === "failed") {
      toast.error(`Couldn't index ${filename}`, {
        description: job.error ?? "Indexing failed",
      });
    }
    announceProjectSourcesUpdated(projectId);
    return;
  }
}

async function finishedJob(jobId: string): Promise<IndexJob | null> {
  for (;;) {
    try {
      const job = await getJob(jobId);
      if (terminalJobStatus(job.status)) return job;
    } catch (error) {
      if (isRagClientError(error)) return null;
    }
    await new Promise((resolve) => setTimeout(resolve, INGEST_POLL_MS));
  }
}

export async function failedIngestions(
  filenames: Record<string, string>,
): Promise<string[]> {
  const failed: string[] = [];
  for (const [jobId, filename] of Object.entries(filenames)) {
    const job = await finishedJob(jobId);
    if (job?.status === "failed") failed.push(`${filename}: ${job.error}`);
  }
  return failed;
}

export async function filesOutsideProject(
  projectId: string,
  messages: readonly { content: unknown }[],
): Promise<Set<string>> {
  const searched = messages.some(({ content }) =>
    Array.isArray(content) && content.some(
      (part) => part?.type === "tool-call" && part.toolName === "search_knowledge_base",
    ),
  );
  if (!searched) return new Set();

  // A missing file may have belonged to the project.
  const documents = await listAllDocuments().catch(() => []);
  const identity = (file: UploadedDocument) => file.sha256 ?? file.id;
  const held = new Set(
    documents.filter((file) => file.projectId === projectId).map(identity),
  );
  return new Set(
    documents
      .filter((file) => file.projectId !== projectId && !held.has(identity(file)))
      .map((file) => file.id),
  );
}

export async function saveMarkdownAsProjectSource(
  projectId: string,
  markdown: string,
  title: string,
  options: { quiet?: boolean } = {},
): Promise<boolean> {
  const filename = projectSourceFileName(title);
  const file = new File([markdown], filename, { type: "text/markdown" });
  invalidateProjectSources(projectId);
  try {
    const result = await uploadProjectDocument(projectId, file);
    if (!options.quiet) toast.success("Saved to project sources.");
    void watchIngestion(projectId, result.jobId, result.filename || filename);
    return true;
  } catch (error) {
    toast.error("Failed to save to project sources.", {
      description: error instanceof Error ? error.message : undefined,
    });
    return false;
  } finally {
    announceProjectSourcesUpdated(projectId);
  }
}
