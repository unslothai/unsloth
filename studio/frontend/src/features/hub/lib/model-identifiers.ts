// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const GGUF_REPO_SUFFIX_PATTERN = /-GGUF$/i;

function normalizedLeaf(value: string): string {
  const normalized = value.trim().replace(/[\\/]+$/, "");
  return normalized.split(/[\\/]/).pop() ?? normalized;
}

export function hasGgufRepoSuffix(value: string | undefined | null): boolean {
  if (!value) return false;
  const leaf = normalizedLeaf(value);
  return leaf.length > 0 && GGUF_REPO_SUFFIX_PATTERN.test(leaf);
}

export function isGgufFilename(value: string | undefined | null): boolean {
  if (!value) return false;
  return normalizedLeaf(value).toLowerCase().endsWith(".gguf");
}

export function isGgufLike(value: string | undefined | null): boolean {
  return isGgufFilename(value) || hasGgufRepoSuffix(value);
}

export function hubRepoIsGguf(repo: {
  name: string;
  gguf?: unknown;
  tags?: readonly string[] | null;
  library_name?: string | null;
}): boolean {
  if (isGgufLike(repo.name) || Boolean(repo.gguf)) return true;
  const tags = (repo.tags ?? []).map((tag) => tag.toLowerCase());
  // A "gguf"-tagged diffusers pipeline ships no .gguf files.
  const isDiffusersPipeline =
    repo.library_name?.toLowerCase() === "diffusers" ||
    tags.some((tag) => tag.startsWith("diffusers:"));
  return tags.includes("gguf") && !isDiffusersPipeline;
}
